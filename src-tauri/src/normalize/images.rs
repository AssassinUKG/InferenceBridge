use base64::Engine as _;
use futures_util::StreamExt;
use std::net::{IpAddr, SocketAddr};

const MAX_REMOTE_IMAGE_BYTES: usize = 15 * 1024 * 1024;
const MAX_REMOTE_IMAGE_REDIRECTS: usize = 3;

fn normalize_base64_bytes(value: &str) -> Result<String, String> {
    let compact = value
        .chars()
        .filter(|ch| !ch.is_whitespace())
        .collect::<String>();
    if compact.is_empty() {
        return Err("Image payload must not be empty.".to_string());
    }

    base64::engine::general_purpose::STANDARD
        .decode(compact.as_bytes())
        .map_err(|_| "Image payload is not valid base64.".to_string())?;

    Ok(compact)
}

pub fn normalize_inline_image_payload(value: &str) -> Result<String, String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err("Image payload must not be empty.".to_string());
    }

    if trimmed.starts_with("blob:") {
        return Err(
            "Clipboard image is still a browser blob URL. Re-paste the image so it is embedded as image data."
                .to_string(),
        );
    }

    if trimmed.starts_with("file:") {
        return Err(
            "File URLs are not supported here. Paste or upload the image instead.".to_string(),
        );
    }

    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return Err(
            "Remote image URLs are only supported through the public API. Paste or upload the image in the desktop UI instead."
                .to_string(),
        );
    }

    if trimmed.starts_with("data:") {
        let (_, payload) = trimmed.split_once(',').ok_or_else(|| {
            "Image data URLs must include a base64 payload after the comma.".to_string()
        })?;
        return normalize_base64_bytes(payload);
    }

    normalize_base64_bytes(trimmed)
}

async fn fetch_remote_image_as_base64(url: &str) -> Result<String, String> {
    let mut parsed = reqwest::Url::parse(url).map_err(|_| format!("Invalid image URL: {url}"))?;

    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(format!(
            "Unsupported image URL scheme '{}'. Only http/https URLs are supported.",
            parsed.scheme()
        ));
    }

    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err("Remote image URLs must not contain credentials.".to_string());
    }

    let response = {
        let mut final_response = None;
        for redirect_count in 0..=MAX_REMOTE_IMAGE_REDIRECTS {
            let (host, resolved) = resolve_public_remote_target(&parsed).await?;
            let mut client_builder = reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(30))
                .redirect(reqwest::redirect::Policy::none())
                .user_agent("InferenceBridge/1.0");
            if host.parse::<IpAddr>().is_err() {
                client_builder = client_builder.resolve(&host, resolved);
            }
            let client = client_builder
                .build()
                .map_err(|e| format!("Could not initialize remote image fetch client: {e}"))?;
            let response = client
                .get(parsed.clone())
                .header(
                    reqwest::header::ACCEPT,
                    "image/*,application/octet-stream;q=0.9,*/*;q=0.1",
                )
                .send()
                .await
                .map_err(|e| format!("Could not fetch remote image URL '{parsed}': {e}"))?;
            if response.status().is_redirection() {
                if redirect_count == MAX_REMOTE_IMAGE_REDIRECTS {
                    return Err(format!(
                        "Remote image URL exceeded {MAX_REMOTE_IMAGE_REDIRECTS} redirects."
                    ));
                }
                let location = response
                    .headers()
                    .get(reqwest::header::LOCATION)
                    .and_then(|value| value.to_str().ok())
                    .ok_or_else(|| {
                        "Remote image redirect did not include a valid Location header.".to_string()
                    })?;
                parsed = parsed
                    .join(location)
                    .map_err(|_| "Remote image redirect URL is invalid.".to_string())?;
                if !matches!(parsed.scheme(), "http" | "https")
                    || !parsed.username().is_empty()
                    || parsed.password().is_some()
                {
                    return Err("Remote image redirect target is not permitted.".to_string());
                }
                continue;
            }
            final_response = Some(response);
            break;
        }
        final_response.ok_or_else(|| "Remote image request did not complete.".to_string())?
    };

    if !response.status().is_success() {
        return Err(format!(
            "Remote image URL '{url}' returned HTTP {}.",
            response.status()
        ));
    }

    let content_type = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    if !content_type.is_empty()
        && !content_type.starts_with("image/")
        && !content_type.starts_with("application/octet-stream")
    {
        return Err(format!(
            "Remote image URL '{url}' returned unsupported content type '{content_type}'."
        ));
    }

    if let Some(content_length) = response.content_length() {
        if content_length as usize > MAX_REMOTE_IMAGE_BYTES {
            return Err(format!(
                "Remote image URL '{url}' is too large ({content_length} bytes). Max allowed is {MAX_REMOTE_IMAGE_BYTES} bytes."
            ));
        }
    }

    let mut stream = response.bytes_stream();
    let mut bytes = Vec::new();
    while let Some(chunk) = stream.next().await {
        let chunk =
            chunk.map_err(|e| format!("Failed while downloading remote image URL '{url}': {e}"))?;
        if bytes.len().saturating_add(chunk.len()) > MAX_REMOTE_IMAGE_BYTES {
            return Err(format!(
                "Remote image URL '{url}' exceeded the max allowed size of {MAX_REMOTE_IMAGE_BYTES} bytes."
            ));
        }
        bytes.extend_from_slice(&chunk);
    }

    if bytes.is_empty() {
        return Err(format!("Remote image URL '{url}' returned an empty body."));
    }

    Ok(base64::engine::general_purpose::STANDARD.encode(bytes))
}

async fn resolve_public_remote_target(url: &reqwest::Url) -> Result<(String, SocketAddr), String> {
    let raw_host = url
        .host_str()
        .ok_or_else(|| "Remote image URL is missing a host.".to_string())?;
    let host = raw_host.trim_end_matches('.').to_ascii_lowercase();
    if host == "localhost" || host.ends_with(".localhost") {
        return Err("Remote image URLs cannot target localhost.".to_string());
    }
    let port = url
        .port_or_known_default()
        .ok_or_else(|| "Remote image URL has no usable port.".to_string())?;
    let addresses = tokio::net::lookup_host((host.as_str(), port))
        .await
        .map_err(|error| format!("Could not resolve remote image host '{host}': {error}"))?
        .collect::<Vec<_>>();
    if addresses.is_empty() {
        return Err(format!("Remote image host '{host}' did not resolve."));
    }
    if addresses.iter().any(|address| !is_public_ip(address.ip())) {
        return Err(format!(
            "Remote image host '{host}' resolves to a private or reserved address."
        ));
    }
    Ok((raw_host.to_string(), addresses[0]))
}

fn is_public_ip(address: IpAddr) -> bool {
    match address {
        IpAddr::V4(address) => {
            let octets = address.octets();
            !(octets[0] == 0
                || octets[0] == 10
                || octets[0] == 127
                || (octets[0] == 100 && (64..=127).contains(&octets[1]))
                || (octets[0] == 169 && octets[1] == 254)
                || (octets[0] == 172 && (16..=31).contains(&octets[1]))
                || (octets[0] == 192 && octets[1] == 0 && octets[2] == 0)
                || (octets[0] == 192 && octets[1] == 0 && octets[2] == 2)
                || (octets[0] == 192 && octets[1] == 168)
                || (octets[0] == 198 && (18..=19).contains(&octets[1]))
                || (octets[0] == 198 && octets[1] == 51 && octets[2] == 100)
                || (octets[0] == 203 && octets[1] == 0 && octets[2] == 113)
                || octets[0] >= 224)
        }
        IpAddr::V6(address) => {
            if let Some(mapped) = address.to_ipv4_mapped() {
                return is_public_ip(IpAddr::V4(mapped));
            }
            let segments = address.segments();
            (0x2000..=0x3fff).contains(&segments[0])
                && !(segments[0] == 0x2001 && segments[1] == 0x0db8)
        }
    }
}

pub async fn normalize_image_payload(value: &str) -> Result<String, String> {
    let trimmed = value.trim();
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return fetch_remote_image_as_base64(trimmed).await;
    }

    normalize_inline_image_payload(trimmed)
}

#[cfg(test)]
mod tests {
    use super::{is_public_ip, normalize_inline_image_payload};
    use std::net::IpAddr;

    #[test]
    fn strips_data_url_prefix() {
        let payload = normalize_inline_image_payload("data:image/png;base64,QUFBQQ==")
            .expect("data URL should normalize");
        assert_eq!(payload, "QUFBQQ==");
    }

    #[test]
    fn rejects_blob_urls() {
        let error = normalize_inline_image_payload("blob:http://localhost/image")
            .expect_err("blob URLs should be rejected");
        assert!(error.contains("blob URL"));
    }

    #[test]
    fn rejects_invalid_base64() {
        let error = normalize_inline_image_payload("not base64 !!!")
            .expect_err("invalid base64 should be rejected");
        assert!(error.contains("base64"));
    }

    #[test]
    fn remote_reference_guard_rejects_private_and_reserved_addresses() {
        for address in [
            "127.0.0.1",
            "10.0.0.4",
            "172.16.0.1",
            "192.168.1.2",
            "169.254.169.254",
            "::1",
            "fc00::1",
            "2001:db8::1",
        ] {
            assert!(!is_public_ip(address.parse::<IpAddr>().unwrap()));
        }
        assert!(is_public_ip("1.1.1.1".parse::<IpAddr>().unwrap()));
        assert!(is_public_ip(
            "2606:4700:4700::1111".parse::<IpAddr>().unwrap()
        ));
    }
}
