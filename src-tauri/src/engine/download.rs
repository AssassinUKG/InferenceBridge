//! Auto-download and update llama-server from GitHub releases.
//!
//! Downloads pre-built binaries from the official ggml-org/llama.cpp releases.
//! Stores them in `%LOCALAPPDATA%/InferenceBridge/bin/`.

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};
use tauri::Emitter;

use super::process::LlamaProcess;

const GITHUB_RELEASES_API: &str = "https://api.github.com/repos/ggml-org/llama.cpp/releases";
const RELEASE_CHECK_CACHE_TTL: Duration = Duration::from_secs(60 * 60);
const RELEASE_CHECK_ERROR_TTL: Duration = Duration::from_secs(5 * 60);

#[derive(Default)]
struct GithubReleaseCache {
    releases: Option<Arc<Vec<GithubRelease>>>,
    checked_at: Option<Instant>,
    last_attempt_at: Option<Instant>,
    last_error: Option<String>,
}

static GITHUB_RELEASE_CACHE: OnceLock<tokio::sync::Mutex<GithubReleaseCache>> = OnceLock::new();

fn github_release_cache() -> &'static tokio::sync::Mutex<GithubReleaseCache> {
    GITHUB_RELEASE_CACHE.get_or_init(|| tokio::sync::Mutex::new(GithubReleaseCache::default()))
}

/// Share one GitHub release lookup across the status badge, Settings, model
/// controls, and the automatic updater. The mutex deliberately remains held
/// during a refresh so simultaneous startup callers cannot stampede GitHub.
async fn github_releases() -> anyhow::Result<Arc<Vec<GithubRelease>>> {
    let now = Instant::now();
    let mut cache = github_release_cache().lock().await;

    if let (Some(releases), Some(checked_at)) = (&cache.releases, cache.checked_at) {
        if now.duration_since(checked_at) < RELEASE_CHECK_CACHE_TTL {
            return Ok(Arc::clone(releases));
        }
    }

    if let (Some(last_attempt_at), Some(last_error)) = (cache.last_attempt_at, &cache.last_error) {
        if now.duration_since(last_attempt_at) < RELEASE_CHECK_ERROR_TTL {
            if let Some(releases) = &cache.releases {
                return Ok(Arc::clone(releases));
            }
            return Err(anyhow::anyhow!(last_error.clone()));
        }
    }

    cache.last_attempt_at = Some(now);
    let client = reqwest::Client::builder()
        .user_agent("InferenceBridge/0.1")
        .timeout(Duration::from_secs(15))
        .build()?;

    match resolve_stable_release(&client).await {
        Ok(release) => {
            tracing::info!(tag=%release.tag_name, "Resolved stable llama.cpp build");
            let releases = Arc::new(vec![release]);
            cache.releases = Some(Arc::clone(&releases));
            cache.checked_at = Some(now);
            cache.last_error = None;
            Ok(releases)
        }
        Err(error) => cache_release_error(&mut cache, error),
    }
}

fn stable_marker(release: &GithubRelease) -> anyhow::Result<Option<&GithubAsset>> {
    anyhow::ensure!(
        !release.draft && !release.prerelease,
        "Expected a published stable llama.cpp release"
    );
    if llama_build_number(&release.tag_name).is_some() {
        return Ok(None);
    }
    let asset = release
        .assets
        .iter()
        .find(|a| a.name == "nightly-tag.txt")
        .ok_or_else(|| {
            anyhow::anyhow!("Stable release {} has no pinned build", release.tag_name)
        })?;
    anyhow::ensure!(asset.size <= 128, "Unexpected stable build marker size");
    Ok(Some(asset))
}

fn pinned_build(marker: &str) -> anyhow::Result<&str> {
    let tag = marker.trim();
    anyhow::ensure!(
        tag.starts_with('b') && llama_build_number(tag).is_some(),
        "Invalid stable build marker"
    );
    Ok(tag)
}

fn validate_pinned_release(tag: &str, release: &GithubRelease) -> anyhow::Result<()> {
    anyhow::ensure!(
        !release.draft && release.tag_name == tag,
        "Pinned llama.cpp build {tag} unavailable"
    );
    Ok(())
}

async fn resolve_stable_release(client: &reqwest::Client) -> anyhow::Result<GithubRelease> {
    let stable = client
        .get(format!("{GITHUB_RELEASES_API}/latest"))
        .send()
        .await?
        .error_for_status()?
        .json::<GithubRelease>()
        .await?;
    let Some(asset) = stable_marker(&stable)? else {
        return Ok(stable);
    };
    // Only the nightly explicitly promoted by Stable is eligible.
    let marker = client
        .get(&asset.browser_download_url)
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    let tag = pinned_build(&marker)?;
    let release = client
        .get(format!("{GITHUB_RELEASES_API}/tags/{tag}"))
        .send()
        .await?
        .error_for_status()?
        .json::<GithubRelease>()
        .await?;
    validate_pinned_release(tag, &release)?;
    Ok(release)
}

type Package = (String, String, u64);

/// Separate opt-in lookup for the isolated candidate slot. Resolve both
/// packages together without populating the stable channel cache.
pub async fn candidate_packages(
    pattern: &str,
    nightly: bool,
) -> anyhow::Result<(Package, Option<Package>)> {
    let releases = if nightly {
        let mut recent = reqwest::Client::builder()
            .user_agent("InferenceBridge/0.1")
            .timeout(Duration::from_secs(15))
            .build()?
            .get(format!("{GITHUB_RELEASES_API}?per_page=10"))
            .send()
            .await?
            .error_for_status()?
            .json::<Vec<GithubRelease>>()
            .await?;
        recent.retain(|r| r.prerelease && !r.draft && llama_build_number(&r.tag_name).is_some());
        Arc::new(recent)
    } else {
        github_releases().await?
    };
    let patterns: Vec<_> = pattern.split('|').map(str::trim).collect();
    let (release, server) = find_preferred_release_asset(&releases, &patterns)
        .ok_or_else(|| anyhow::anyhow!("No compatible candidate for the selected channel"))?;
    let package = |a: &GithubAsset| {
        (
            release.tag_name.clone(),
            a.browser_download_url.clone(),
            a.size,
        )
    };
    Ok((
        package(server),
        matching_cuda_runtime_asset(&release.assets, &server.browser_download_url).map(package),
    ))
}

fn cache_release_error(
    cache: &mut GithubReleaseCache,
    error: anyhow::Error,
) -> anyhow::Result<Arc<Vec<GithubRelease>>> {
    let message = error.to_string();
    cache.last_error = Some(message.clone());
    if let Some(releases) = &cache.releases {
        tracing::warn!(
            error = %message,
            retry_after_minutes = RELEASE_CHECK_ERROR_TTL.as_secs() / 60,
            "Could not refresh llama.cpp packages; using the previous result"
        );
        return Ok(Arc::clone(releases));
    }
    Err(anyhow::anyhow!(message))
}

/// Version file stored alongside the binary.
const VERSION_FILE: &str = "llama-server.version";
const INSTALL_METADATA_FILE: &str = "llama-server.install.json";
const PREVIOUS_RUNTIME_DIR: &str = "bin-previous";
const CANDIDATE_RUNTIME_DIR: &str = "bin-candidate";
const ROLLBACK_SWAP_DIR: &str = "bin-rollback-swap";

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ManagedRuntimeInstall {
    pub tag: String,
    pub server_asset: String,
    pub runtime_asset: Option<String>,
    pub backend_flavor: String,
    pub server_sha256: String,
    pub runtime_sha256: Option<String>,
    pub installed_at: String,
    pub feature_probe: Option<super::process::LlamaFlagSupport>,
}

const WINDOWS_CUDA: &[&str] = &[
    "llama-b*-bin-win-cuda-12.4-x64",
    "llama-b*-bin-win-cuda-13.3-x64",
    "llama-b*-bin-win-cuda",
];
const WINDOWS_CPU: &[&str] = &["llama-b*-bin-win-cpu-x64", "llama-b*-bin-win-avx2-x64"];

fn windows_x64_patterns() -> Vec<&'static str> {
    WINDOWS_CUDA
        .iter()
        .chain(WINDOWS_CPU.iter())
        .copied()
        .collect()
}

/// Patterns that match llama-server binary archives (contain llama-server.exe).
/// `cudart-*` packages are excluded — they only contain CUDA runtime DLLs.
fn server_binary_patterns() -> Vec<&'static str> {
    if cfg!(target_os = "windows") {
        if cfg!(target_arch = "x86_64") {
            windows_x64_patterns()
        } else {
            vec!["llama-b*-bin-win-arm64"]
        }
    } else if cfg!(target_os = "macos") {
        vec!["llama-b*-bin-macos-arm64"]
    } else {
        vec!["llama-b*-bin-ubuntu-x64"]
    }
}

/// Get the asset patterns for a specific backend preference.
/// Pipe-separated patterns are ordered by preference.
pub fn asset_pattern_for(backend: &str) -> String {
    match backend {
        "cuda" => {
            if cfg!(target_os = "windows") && cfg!(target_arch = "x86_64") {
                WINDOWS_CUDA.join("|")
            } else {
                server_binary_patterns().first().unwrap_or(&"").to_string()
            }
        }
        "cpu" | "avx2" => {
            if cfg!(target_os = "windows") {
                WINDOWS_CPU.join("|")
            } else {
                "llama-b*-bin-ubuntu-x64".to_string()
            }
        }
        _ => server_binary_patterns().first().unwrap_or(&"").to_string(),
    }
}

/// Find a release asset containing llama-server for the given pattern.
/// Only the build selected by the stable channel is eligible.
/// Pattern can be pipe-separated to try multiple patterns in order.
/// Returns (tag, download_url, size).
pub async fn find_release_asset(pattern: &str) -> anyhow::Result<(String, String, u64)> {
    let releases = github_releases().await?;

    let patterns: Vec<&str> = pattern.split('|').map(|p| p.trim()).collect();

    if let Some((release, asset)) = find_preferred_release_asset(&releases, &patterns) {
        tracing::debug!(
            version = %release.tag_name,
            asset = %asset.name,
            "Found matching server binary"
        );
        return Ok((
            release.tag_name.clone(),
            asset.browser_download_url.clone(),
            asset.size,
        ));
    }

    // Collect all asset names from the first release for the error message
    let names: Vec<&str> = releases
        .first()
        .map(|r| r.assets.iter().map(|a| a.name.as_str()).collect())
        .unwrap_or_default();
    let releases_checked: Vec<&str> = releases.iter().map(|r| r.tag_name.as_str()).collect();
    Err(anyhow::anyhow!(
        "No asset matching pattern '{pattern}' found in {len} releases ({releases_checked:?}).\n\
         Latest assets: {names:?}",
        len = releases.len()
    ))
}

fn cuda_package_flavor(name_or_url: &str) -> Option<&str> {
    let lower = name_or_url.to_ascii_lowercase();
    let marker = lower.find("cuda-")?;
    let flavor_start = marker + "cuda-".len();
    let flavor_end = lower[flavor_start..].find("-x64")? + flavor_start;
    let flavor = &name_or_url[flavor_start..flavor_end];
    if flavor.is_empty()
        || !flavor
            .bytes()
            .all(|byte| byte.is_ascii_digit() || byte == b'.')
    {
        return None;
    }
    Some(flavor)
}

fn matching_cuda_runtime_asset<'a>(
    assets: &'a [GithubAsset],
    server_url: &str,
) -> Option<&'a GithubAsset> {
    let server_flavor = cuda_package_flavor(server_url)?;
    assets.iter().find(|asset| {
        asset.name.to_ascii_lowercase().starts_with("cudart-")
            && cuda_package_flavor(&asset.name) == Some(server_flavor)
    })
}

/// Find the CUDA runtime DLL package that exactly matches the selected server
/// release and CUDA flavor. This prevents a CUDA 12 server from being paired
/// with CUDA 13 DLLs if upstream changes release-asset ordering.
/// Returns (tag, download_url, size) or None.
pub async fn find_cuda_runtime_asset(
    server_tag: &str,
    server_url: &str,
) -> anyhow::Result<Option<(String, String, u64)>> {
    let releases = github_releases().await?;

    for release in releases.iter() {
        if !release.tag_name.eq_ignore_ascii_case(server_tag) {
            continue;
        }
        if let Some(asset) = matching_cuda_runtime_asset(&release.assets, server_url) {
            return Ok(Some((
                release.tag_name.clone(),
                asset.browser_download_url.clone(),
                asset.size,
            )));
        }
        return Ok(None);
    }

    Ok(None)
}

/// Check if we have a managed binary and it's up-to-date.
pub fn current_version() -> Option<String> {
    let dir = LlamaProcess::managed_binary_dir();
    let version_path = dir.join(VERSION_FILE);
    std::fs::read_to_string(version_path)
        .ok()
        .map(|s| s.trim().to_string())
}

fn managed_runtime_sibling(name: &str) -> PathBuf {
    let current = LlamaProcess::managed_binary_dir();
    current
        .parent()
        .map(|parent| parent.join(name))
        .unwrap_or_else(|| current.with_file_name(name))
}

pub fn previous_runtime_dir() -> PathBuf {
    managed_runtime_sibling(PREVIOUS_RUNTIME_DIR)
}

pub fn candidate_runtime_dir() -> PathBuf {
    managed_runtime_sibling(CANDIDATE_RUNTIME_DIR)
}

fn rollback_swap_dir() -> PathBuf {
    managed_runtime_sibling(ROLLBACK_SWAP_DIR)
}

fn read_install_metadata_from(dir: &Path) -> Option<ManagedRuntimeInstall> {
    let bytes = std::fs::read(dir.join(INSTALL_METADATA_FILE)).ok()?;
    serde_json::from_slice(&bytes).ok()
}

fn write_install_metadata_to(dir: &Path, metadata: &ManagedRuntimeInstall) -> anyhow::Result<()> {
    let path = dir.join(INSTALL_METADATA_FILE);
    let temporary = dir.join(format!("{INSTALL_METADATA_FILE}.tmp"));
    std::fs::write(&temporary, serde_json::to_vec_pretty(metadata)?)?;
    if path.exists() {
        std::fs::remove_file(&path)?;
    }
    std::fs::rename(temporary, path)?;
    Ok(())
}

pub fn current_install_metadata() -> Option<ManagedRuntimeInstall> {
    read_install_metadata_from(&LlamaProcess::managed_binary_dir())
}

pub fn ensure_current_install_metadata() -> Option<ManagedRuntimeInstall> {
    if let Some(metadata) = current_install_metadata() {
        return Some(metadata);
    }
    let dir = LlamaProcess::managed_binary_dir();
    if !dir.join("llama-server.exe").is_file() {
        return None;
    }
    match synthesize_legacy_install_metadata(&dir) {
        Ok(metadata) => {
            if let Err(error) = write_install_metadata_to(&dir, &metadata) {
                tracing::warn!(%error, "Could not persist migrated llama.cpp install metadata");
            }
            Some(metadata)
        }
        Err(error) => {
            tracing::warn!(%error, "Could not inspect the managed llama.cpp install");
            None
        }
    }
}

pub fn previous_install_metadata() -> Option<ManagedRuntimeInstall> {
    read_install_metadata_from(&previous_runtime_dir())
}

pub fn candidate_install_metadata() -> Option<ManagedRuntimeInstall> {
    read_install_metadata_from(&candidate_runtime_dir())
}

pub fn candidate_available() -> bool {
    candidate_runtime_dir().join("llama-server.exe").is_file()
}

pub fn rollback_available() -> bool {
    previous_runtime_dir().join("llama-server.exe").is_file()
}

/// Atomically swap the managed runtime with the most recent preserved install.
/// The runtime being replaced becomes the next rollback target, so the user can
/// switch back if the older build does not solve their problem.
pub async fn rollback_managed_runtime(
    app: &tauri::AppHandle,
) -> anyhow::Result<ManagedRuntimeInstall> {
    let current = LlamaProcess::managed_binary_dir();
    let previous = previous_runtime_dir();
    let swap = rollback_swap_dir();

    if !previous.join("llama-server.exe").is_file() {
        return Err(anyhow::anyhow!(
            "No previous managed llama.cpp install is available"
        ));
    }

    wait_for_managed_binary_release(app, &current).await?;
    if swap.exists() {
        std::fs::remove_dir_all(&swap)?;
    }

    let had_current = current.exists();
    if had_current {
        std::fs::rename(&current, &swap)?;
    }

    if let Err(error) = std::fs::rename(&previous, &current) {
        if had_current {
            let _ = std::fs::rename(&swap, &current);
        }
        return Err(anyhow::anyhow!(
            "Could not restore the previous llama.cpp install: {error}"
        ));
    }

    if had_current {
        if let Err(error) = std::fs::rename(&swap, &previous) {
            // Best-effort reversal keeps the pre-rollback runtime active when
            // the complete two-way swap cannot be committed.
            let reverse_previous = std::fs::rename(&current, &previous);
            let reverse_current = std::fs::rename(&swap, &current);
            return Err(anyhow::anyhow!(
                "Could not finish the llama.cpp rollback: {error}. Reversal results: previous={reverse_previous:?}, current={reverse_current:?}"
            ));
        }
    }

    let server_path = current.join("llama-server.exe");
    let mut metadata = read_install_metadata_from(&current)
        .map(Ok)
        .unwrap_or_else(|| synthesize_legacy_install_metadata(&current))?;
    metadata.feature_probe = Some(super::process::detect_llama_flag_support(Some(
        &server_path,
    )));
    write_install_metadata_to(&current, &metadata)?;
    Ok(metadata)
}

fn sha256_file(path: &Path) -> anyhow::Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;

    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 1024 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn asset_name_from_url(url: &str) -> String {
    url.rsplit('/')
        .next()
        .filter(|value| !value.trim().is_empty())
        .unwrap_or("unknown")
        .to_string()
}

fn backend_flavor_from_asset(asset: &str) -> String {
    let lower = asset.to_ascii_lowercase();
    if let Some(flavor) = cuda_package_flavor(asset) {
        return format!("cuda-{flavor}");
    }
    if lower.contains("cpu") || lower.contains("avx") {
        return "cpu".to_string();
    }
    "unknown".to_string()
}

fn installed_at_for(path: &Path) -> String {
    let timestamp = std::fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
        .map(chrono::DateTime::<chrono::Utc>::from)
        .unwrap_or_else(chrono::Utc::now);
    timestamp.to_rfc3339()
}

fn synthesize_legacy_install_metadata(dir: &Path) -> anyhow::Result<ManagedRuntimeInstall> {
    let server_path = dir.join("llama-server.exe");
    let tag = std::fs::read_to_string(dir.join(VERSION_FILE))
        .unwrap_or_else(|_| "unknown".to_string())
        .trim()
        .to_string();
    let backend_flavor = if dir.join("cudart64_12.dll").exists() {
        "cuda-12.4"
    } else if dir.join("cudart64_13.dll").exists() {
        "cuda-13.3"
    } else {
        "cpu"
    }
    .to_string();
    Ok(ManagedRuntimeInstall {
        tag,
        server_asset: "legacy-managed-install".to_string(),
        runtime_asset: None,
        backend_flavor,
        server_sha256: sha256_file(&server_path)?,
        runtime_sha256: None,
        installed_at: installed_at_for(&server_path),
        feature_probe: Some(super::process::detect_llama_flag_support(Some(
            &server_path,
        ))),
    })
}

fn is_transient_runtime_entry(path: &Path) -> bool {
    let name = path
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    name.ends_with(".part")
        || name.ends_with(".download")
        || name.ends_with(".extracting")
        || name.ends_with(".tmp")
}

fn copy_runtime_snapshot(source: &Path, destination: &Path) -> anyhow::Result<()> {
    std::fs::create_dir_all(destination)?;
    for entry in std::fs::read_dir(source)? {
        let entry = entry?;
        let path = entry.path();
        if is_transient_runtime_entry(&path) {
            continue;
        }
        let target = destination.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir_all(&path, &target)?;
        } else {
            std::fs::copy(path, target)?;
        }
    }
    Ok(())
}

fn preserve_previous_runtime(current: &Path, incoming_tag: &str) -> anyhow::Result<()> {
    let server = current.join("llama-server.exe");
    if !server.is_file() {
        return Ok(());
    }

    if read_install_metadata_from(current).is_none() {
        write_install_metadata_to(current, &synthesize_legacy_install_metadata(current)?)?;
    }

    let previous = previous_runtime_dir();
    let staging = managed_runtime_sibling("bin-previous-staging");
    if staging.exists() {
        std::fs::remove_dir_all(&staging)?;
    }
    copy_runtime_snapshot(current, &staging)?;
    if previous.exists() {
        std::fs::remove_dir_all(&previous)?;
    }
    std::fs::rename(staging, previous)?;
    tracing::info!(
        incoming_tag,
        "Preserved managed llama.cpp rollback snapshot"
    );
    Ok(())
}

fn activate_staged_runtime(current: &Path, staged: &Path) -> anyhow::Result<()> {
    let displaced = managed_runtime_sibling("bin-install-displaced");
    if displaced.exists() {
        std::fs::remove_dir_all(&displaced)?;
    }

    let had_current = current.exists();
    if had_current {
        std::fs::rename(current, &displaced)?;
    }
    if let Err(error) = std::fs::rename(staged, current) {
        if had_current {
            let _ = std::fs::rename(&displaced, current);
        }
        return Err(anyhow::anyhow!(
            "Could not activate the staged llama.cpp runtime: {error}"
        ));
    }

    if displaced.exists() {
        if let Err(error) = std::fs::remove_dir_all(&displaced) {
            tracing::warn!(%error, path = %displaced.display(), "Could not remove displaced llama.cpp install");
        }
    }
    Ok(())
}

fn llama_build_number(version: &str) -> Option<u64> {
    let trimmed = version.trim();
    let digits = trimmed
        .strip_prefix('b')
        .or_else(|| trimmed.strip_prefix('B'))?;
    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

/// Returns true only when `candidate` is newer than the installed release.
/// llama.cpp stable tags are monotonic `bNNNN` build numbers. Unknown formats
/// retain the old unequal-version behavior so custom channels can still update.
pub fn release_is_newer(current: Option<&str>, candidate: &str) -> bool {
    let Some(current) = current else {
        return true;
    };
    if current.trim().eq_ignore_ascii_case(candidate.trim()) {
        return false;
    }
    match (llama_build_number(current), llama_build_number(candidate)) {
        (Some(current_build), Some(candidate_build)) => candidate_build > current_build,
        _ => true,
    }
}

/// Represent a release asset from GitHub.
#[derive(Debug, Clone, serde::Deserialize)]
struct GithubAsset {
    name: String,
    browser_download_url: String,
    size: u64,
}

#[derive(Debug, Clone, Default, serde::Deserialize)]
struct GithubRelease {
    tag_name: String,
    prerelease: bool,
    draft: bool,
    assets: Vec<GithubAsset>,
}

/// Check for a newer version of llama-server.
/// Resolve the stable build before selecting a compatible package.
/// Returns (tag, download_url, size) if an update is available, or None if up-to-date.
pub async fn check_for_update() -> anyhow::Result<Option<(String, String, u64)>> {
    let releases = github_releases().await?;

    let current = current_version();
    let patterns = server_binary_patterns();

    // Pattern priority must win across releases. A freshly published release
    // can temporarily contain only the CPU archive while its CUDA artifacts
    // are still uploading. Selecting release-first silently downgraded an
    // existing CUDA install to CPU in that window.
    if let Some((release, asset)) = find_preferred_release_asset(&releases, &patterns) {
        if !release_is_newer(current.as_deref(), &release.tag_name) {
            tracing::debug!(
                installed = ?current,
                available = %release.tag_name,
                asset = %asset.name,
                "llama-server is up-to-date or ahead of the preferred package channel"
            );
            return Ok(None);
        }

        tracing::debug!(
            version = %release.tag_name,
            asset = %asset.name,
            size_mb = asset.size / (1024 * 1024),
            "Update available for llama-server"
        );
        return Ok(Some((
            release.tag_name.clone(),
            asset.browser_download_url.clone(),
            asset.size,
        )));
    }

    let releases_checked: Vec<&str> = releases.iter().map(|r| r.tag_name.as_str()).collect();
    Err(anyhow::anyhow!(
        "No compatible llama-server binary found in {len} recent releases: {releases_checked:?}",
        len = releases.len()
    ))
}

fn find_preferred_release_asset<'a>(
    releases: &'a [GithubRelease],
    patterns: &[&str],
) -> Option<(&'a GithubRelease, &'a GithubAsset)> {
    patterns.iter().find_map(|pattern| {
        releases.iter().find_map(|release| {
            find_matching_asset(&release.assets, pattern).map(|asset| (release, asset))
        })
    })
}

fn find_matching_asset<'a>(assets: &'a [GithubAsset], pattern: &str) -> Option<&'a GithubAsset> {
    // The pattern uses glob-like wildcards, convert to simple matching
    let parts: Vec<&str> = pattern.split('*').collect();
    assets.iter().find(|a| {
        let name = a.name.to_lowercase();
        // Must contain .zip for Windows or .tar.gz for others
        let is_archive = name.ends_with(".zip") || name.ends_with(".tar.gz");
        if !is_archive || name.starts_with("cudart-") {
            return false;
        }
        // Check all fixed parts of the pattern appear in order
        let mut pos = 0usize;
        for part in &parts {
            let part_lower = part.to_lowercase();
            if let Some(found) = name[pos..].find(&part_lower) {
                pos += found + part_lower.len();
            } else {
                return false;
            }
        }
        true
    })
}

fn safe_download_name(url: &str, tag: &str) -> String {
    let tail = url
        .rsplit('/')
        .next()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("llama-server.zip");
    let mut name = format!("{tag}-{tail}")
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect::<String>();
    if name.len() > 180 {
        name.truncate(180);
    }
    name
}

fn copy_dir_all(src: &Path, dst: &Path) -> anyhow::Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let ty = entry.file_type()?;
        let target = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_all(&entry.path(), &target)?;
        } else if ty.is_file() {
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

/// Download and extract llama-server to our managed directory.
/// Emits `model-load-progress` events with stage "downloading".
pub async fn download_llama_server(
    app: &tauri::AppHandle,
    url: &str,
    tag: &str,
    total_size: u64,
) -> anyhow::Result<PathBuf> {
    download_llama_server_to(app, url, tag, total_size, RuntimeInstallTarget::Active).await
}

/// Download a runtime into an isolated candidate slot. The active and rollback
/// directories are never stopped, replaced, or renamed by this operation.
pub async fn stage_llama_server_candidate(
    app: &tauri::AppHandle,
    url: &str,
    tag: &str,
    total_size: u64,
) -> anyhow::Result<PathBuf> {
    download_llama_server_to(app, url, tag, total_size, RuntimeInstallTarget::Candidate).await
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RuntimeInstallTarget {
    Active,
    Candidate,
}

async fn download_llama_server_to(
    app: &tauri::AppHandle,
    url: &str,
    tag: &str,
    total_size: u64,
    target: RuntimeInstallTarget,
) -> anyhow::Result<PathBuf> {
    use futures_util::StreamExt;
    use reqwest::header::{CONTENT_LENGTH, RANGE};
    use std::io::{Seek, SeekFrom, Write};

    let dir = match target {
        RuntimeInstallTarget::Active => LlamaProcess::managed_binary_dir(),
        RuntimeInstallTarget::Candidate => candidate_runtime_dir(),
    };
    std::fs::create_dir_all(&dir)?;

    let download_name = safe_download_name(url, tag);
    let temp_file = dir.join(format!("{download_name}.part"));
    let complete_file = dir.join(format!("{download_name}.download"));
    let stage_dir = managed_runtime_sibling(match target {
        RuntimeInstallTarget::Active => "bin-install-staging",
        RuntimeInstallTarget::Candidate => "bin-candidate-staging",
    });
    let _ = std::fs::remove_file(&complete_file);

    let client = reqwest::Client::builder()
        .user_agent("InferenceBridge/0.1")
        .redirect(reqwest::redirect::Policy::limited(10))
        .connect_timeout(std::time::Duration::from_secs(20))
        .timeout(std::time::Duration::from_secs(1800))
        .build()?;

    // Emit progress during download
    let emit_download = |downloaded: u64, total: u64| {
        let pct = if total > 0 {
            (downloaded as f32 / total as f32).min(1.0)
        } else {
            0.0
        };
        let mb_done = downloaded / (1024 * 1024);
        let mb_total = total / (1024 * 1024);
        let _ = app.emit(
            "model-load-progress",
            crate::state::LoadProgress {
                stage: "downloading".to_string(),
                message: format!("Downloading llama-server ({tag})... {mb_done}/{mb_total} MB"),
                progress: pct * 0.8, // 0-80% for download, 20% for extraction
                done: false,
                error: None,
            },
        );
    };

    let mut last_error: Option<anyhow::Error> = None;
    let mut final_total = total_size;

    for attempt in 1..=5u32 {
        let existing = std::fs::metadata(&temp_file).map(|m| m.len()).unwrap_or(0);
        let mut request = client.get(url);
        if existing > 0 {
            request = request.header(RANGE, format!("bytes={existing}-"));
        }

        let response = match request.send().await {
            Ok(response) => response,
            Err(error) => {
                last_error = Some(error.into());
                tokio::time::sleep(std::time::Duration::from_millis(600 * attempt as u64)).await;
                continue;
            }
        };

        let status = response.status();
        if existing > 0 && status == reqwest::StatusCode::OK {
            tracing::warn!(
                existing,
                "Download server ignored Range resume; restarting partial download"
            );
            let _ = std::fs::remove_file(&temp_file);
        } else if !(status.is_success() || status == reqwest::StatusCode::PARTIAL_CONTENT) {
            last_error = Some(anyhow::anyhow!(
                "Download failed with status: {} (url: {})",
                status,
                url
            ));
            tokio::time::sleep(std::time::Duration::from_millis(600 * attempt as u64)).await;
            continue;
        }

        let existing = std::fs::metadata(&temp_file).map(|m| m.len()).unwrap_or(0);
        let response_len = response
            .headers()
            .get(CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0);
        final_total = if status == reqwest::StatusCode::PARTIAL_CONTENT {
            total_size.max(existing + response_len)
        } else {
            response.content_length().unwrap_or(total_size)
        };

        let final_url = response.url().to_string();
        let content_type = response
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("unknown")
            .to_string();
        tracing::info!(
            attempt,
            resume_from = existing,
            final_url = %final_url,
            content_type = %content_type,
            "Download started"
        );

        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            // Downloads resume from `existing`; preserving the partial file is intentional.
            .truncate(false)
            .open(&temp_file)?;
        file.seek(SeekFrom::Start(existing))?;
        let mut downloaded = existing;
        emit_download(downloaded, final_total);

        let mut stream = response.bytes_stream();
        let mut attempt_failed = false;
        while let Some(chunk) = stream.next().await {
            match chunk {
                Ok(chunk) => {
                    file.write_all(&chunk)?;
                    downloaded += chunk.len() as u64;

                    if downloaded % (2 * 1024 * 1024) < chunk.len() as u64 {
                        emit_download(downloaded, final_total);
                    }
                }
                Err(error) => {
                    last_error = Some(error.into());
                    attempt_failed = true;
                    break;
                }
            }
        }
        file.sync_all()?;
        drop(file);

        if attempt_failed {
            tokio::time::sleep(std::time::Duration::from_millis(600 * attempt as u64)).await;
            continue;
        }

        if final_total > 0 && downloaded < final_total {
            last_error = Some(anyhow::anyhow!(
                "Download incomplete: {} of {} bytes",
                downloaded,
                final_total
            ));
            tokio::time::sleep(std::time::Duration::from_millis(600 * attempt as u64)).await;
            continue;
        }

        std::fs::rename(&temp_file, &complete_file)?;
        break;
    }

    if !complete_file.exists() {
        return Err(last_error.unwrap_or_else(|| anyhow::anyhow!("Download failed")));
    }

    let archive_sha256 = sha256_file(&complete_file)?;

    emit_download(final_total, final_total);

    // Extract
    let _ = app.emit(
        "model-load-progress",
        crate::state::LoadProgress {
            stage: "downloading".to_string(),
            message: "Extracting llama-server...".to_string(),
            progress: 0.85,
            done: false,
            error: None,
        },
    );

    let is_cuda_runtime = url.to_lowercase().contains("cudart");
    let extract_dest = if is_cuda_runtime {
        wait_for_managed_binary_release(app, &dir).await?;
        dir.clone()
    } else {
        let _ = std::fs::remove_dir_all(&stage_dir);
        std::fs::create_dir_all(&stage_dir)?;
        stage_dir.clone()
    };

    let server_path = extract_archive(&complete_file, &extract_dest)?;

    if !is_cuda_runtime {
        wait_for_managed_binary_release(app, &dir).await?;
        if target == RuntimeInstallTarget::Active {
            preserve_previous_runtime(&dir, tag)?;
        }
        let version_path = stage_dir.join(VERSION_FILE);
        std::fs::write(version_path, tag)?;
        let server_asset = asset_name_from_url(url);
        write_install_metadata_to(
            &stage_dir,
            &ManagedRuntimeInstall {
                tag: tag.to_string(),
                backend_flavor: backend_flavor_from_asset(&server_asset),
                server_asset,
                runtime_asset: None,
                server_sha256: archive_sha256,
                runtime_sha256: None,
                installed_at: chrono::Utc::now().to_rfc3339(),
                feature_probe: Some(super::process::detect_llama_flag_support(Some(
                    &server_path,
                ))),
            },
        )?;
        activate_staged_runtime(&dir, &stage_dir)?;
    } else if let Some(mut metadata) = read_install_metadata_from(&dir) {
        metadata.runtime_asset = Some(asset_name_from_url(url));
        metadata.runtime_sha256 = Some(archive_sha256);
        write_install_metadata_to(&dir, &metadata)?;
    }

    // A server-package activation moves the old download directory out of the
    // way; a CUDA sidecar remains in place and needs its archive removed here.
    let _ = std::fs::remove_file(&complete_file);

    tracing::info!(
        path = %dir.join("llama-server.exe").display(),
        version = %tag,
        candidate = target == RuntimeInstallTarget::Candidate,
        "llama-server downloaded and prepared"
    );

    let _ = app.emit(
        "model-load-progress",
        crate::state::LoadProgress {
            stage: "downloading".to_string(),
            message: if target == RuntimeInstallTarget::Candidate {
                format!("Finalizing isolated llama-server {tag} candidate...")
            } else {
                format!("Finalizing llama-server {tag} install...")
            },
            progress: 0.95,
            done: false,
            error: None,
        },
    );

    if is_cuda_runtime {
        Ok(server_path)
    } else {
        Ok(dir.join("llama-server.exe"))
    }
}

async fn wait_for_managed_binary_release(app: &tauri::AppHandle, dir: &Path) -> anyhow::Result<()> {
    let server_path = dir.join("llama-server.exe");
    if !server_path.exists() {
        return Ok(());
    }

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    let mut emitted_wait = false;

    loop {
        match std::fs::OpenOptions::new().write(true).open(&server_path) {
            Ok(_) => return Ok(()),
            Err(error) if file_is_locked(&error) && std::time::Instant::now() < deadline => {
                if !emitted_wait {
                    emitted_wait = true;
                    tracing::warn!(
                        path = %server_path.display(),
                        "llama-server binary is still locked; waiting before install"
                    );
                    let _ = app.emit(
                        "model-load-progress",
                        crate::state::LoadProgress {
                            stage: "downloading".to_string(),
                            message:
                                "Waiting for running llama-server to stop before installing..."
                                    .to_string(),
                            progress: 0.9,
                            done: false,
                            error: None,
                        },
                    );
                }
                tokio::time::sleep(std::time::Duration::from_millis(250)).await;
            }
            Err(error) if file_is_locked(&error) => {
                return Err(anyhow::anyhow!(
                    "{} is still in use after waiting. Stop the loaded model and retry the download.",
                    server_path.display()
                ));
            }
            Err(error) => return Err(error.into()),
        }
    }
}

fn file_is_locked(error: &std::io::Error) -> bool {
    matches!(error.raw_os_error(), Some(32) | Some(33))
        || error.kind() == std::io::ErrorKind::PermissionDenied
}

/// Extract the llama-server binary from a downloaded archive.
pub fn extract_archive(archive_path: &Path, dest_dir: &Path) -> anyhow::Result<PathBuf> {
    // Validate the file looks like a zip before trying to extract
    let mut file = std::fs::File::open(archive_path)?;
    let mut magic = [0u8; 4];
    use std::io::Read;
    file.read_exact(&mut magic)?;
    drop(file);

    if magic[0..2] != [0x50, 0x4B] {
        // Not a zip file — log first bytes for debugging
        let file_size = std::fs::metadata(archive_path)?.len();
        // Read start of file to see if it's an HTML error page
        let preview = std::fs::read_to_string(archive_path)
            .unwrap_or_default()
            .chars()
            .take(200)
            .collect::<String>();
        return Err(anyhow::anyhow!(
            "Downloaded file is not a valid zip archive (size: {} bytes, starts with: {:?}). \
             Preview: {}",
            file_size,
            magic,
            preview
        ));
    }

    extract_zip(archive_path, dest_dir)
}

/// Detect if a zip archive has a single top-level directory wrapping all entries.
/// Returns 1 if yes (skip first path component), 0 if entries are at root level.
fn detect_top_level_dir(archive: &mut zip::ZipArchive<std::fs::File>) -> usize {
    if archive.is_empty() {
        return 0;
    }

    // Get the first path component of the first entry
    let first_entry = match archive.by_index_raw(0) {
        Ok(e) => e.name().to_string(),
        Err(_) => return 0,
    };

    let top_dir = match first_entry.split('/').next() {
        Some(d) if !d.is_empty() => d.to_string(),
        _ => return 0,
    };

    // Check that ALL entries start with this same top-level directory
    let prefix = format!("{top_dir}/");
    for i in 0..archive.len() {
        if let Ok(entry) = archive.by_index_raw(i) {
            let name = entry.name().to_string();
            // Allow the directory entry itself (e.g. "top_dir/") or entries under it
            if name != top_dir && !name.starts_with(&prefix) {
                tracing::info!(
                    entry = %name,
                    expected_prefix = %prefix,
                    "Archive has mixed top-level entries, not stripping prefix"
                );
                return 0;
            }
        }
    }

    tracing::info!(top_dir = %top_dir, "Archive has common top-level directory, stripping it");
    1
}

/// Extract a zip archive and find the llama-server binary.
fn extract_zip(archive_path: &Path, dest_dir: &Path) -> anyhow::Result<PathBuf> {
    let file = std::fs::File::open(archive_path)?;
    let mut archive = zip::ZipArchive::new(file)?;

    // Detect whether the archive has a common top-level directory to strip
    let skip_components = detect_top_level_dir(&mut archive);

    // Log first few entry names for debugging
    let sample_entries: Vec<String> = (0..archive.len().min(5))
        .filter_map(|i| archive.by_index_raw(i).ok().map(|e| e.name().to_string()))
        .collect();
    tracing::info!(
        entries = archive.len(),
        skip_components,
        sample = ?sample_entries,
        "Extracting zip archive"
    );

    let mut server_path: Option<PathBuf> = None;

    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;

        // Validate entry name to prevent path traversal
        let entry_name = entry.name().to_string();
        if entry_name.contains("..") {
            continue;
        }

        let rel_path: String = entry_name
            .split('/')
            .skip(skip_components)
            .collect::<Vec<_>>()
            .join("/");

        if rel_path.is_empty() {
            continue;
        }

        let outpath = dest_dir.join(&rel_path);

        if entry.is_dir() {
            std::fs::create_dir_all(&outpath)?;
        } else {
            if let Some(parent) = outpath.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let mut outfile = std::fs::File::create(&outpath)?;
            std::io::copy(&mut entry, &mut outfile)?;

            // Track the llama-server binary
            if let Some(name) = outpath.file_name() {
                let n = name.to_string_lossy().to_lowercase();
                if n == "llama-server" || n == "llama-server.exe" {
                    server_path = Some(outpath.clone());
                }
            }
        }
    }

    server_path
        .ok_or_else(|| {
            // CUDA runtime packages (cudart-*) might only contain DLLs, not llama-server.exe.
            // Check if llama-server.exe already exists in the dest directory.
            let existing = dest_dir.join("llama-server.exe");
            if existing.exists() {
                tracing::info!(
                    "Downloaded archive didn't contain llama-server.exe, but it exists in {}",
                    dest_dir.display()
                );
                return anyhow::anyhow!("__use_existing__");
            }
            anyhow::anyhow!("llama-server binary not found in the downloaded archive")
        })
        .or_else(|e| {
            // Special case: CUDA runtime package extracted DLLs alongside existing llama-server
            if e.to_string() == "__use_existing__" {
                Ok(dest_dir.join("llama-server.exe"))
            } else {
                Err(e)
            }
        })
}

#[cfg(test)]
mod tests {
    use super::{
        asset_pattern_for, candidate_runtime_dir, cuda_package_flavor, file_is_locked,
        find_matching_asset, find_preferred_release_asset, matching_cuda_runtime_asset,
        previous_runtime_dir, release_is_newer, GithubAsset, GithubRelease,
    };
    use crate::engine::process::LlamaProcess;

    fn asset(name: &str) -> GithubAsset {
        GithubAsset {
            name: name.to_string(),
            browser_download_url: format!("https://example.invalid/{name}"),
            size: 1,
        }
    }

    #[test]
    fn stable_requires_a_published_release_and_its_exact_pin() {
        let mut stable = GithubRelease {
            tag_name: "v1.0.0".into(),
            ..Default::default()
        };
        assert!(super::stable_marker(&stable).is_err());
        stable.assets.push(asset("nightly-tag.txt"));
        assert!(super::stable_marker(&stable).unwrap().is_some());
        let pin = super::pinned_build("b12000\r\n").unwrap();
        for invalid in ["", "b", "latest", "b12 b13", "b42/asset"] {
            assert!(super::pinned_build(invalid).is_err());
        }
        let mut build = GithubRelease {
            tag_name: pin.into(),
            prerelease: true,
            ..Default::default()
        };
        assert!(super::validate_pinned_release(pin, &build).is_ok());
        assert!(super::validate_pinned_release("b12001", &build).is_err());
        assert!(super::stable_marker(&build).is_err());
        build.prerelease = false;
        assert!(super::stable_marker(&build).unwrap().is_none());
        build.draft = true;
        assert!(super::validate_pinned_release(pin, &build).is_err());
        assert!(super::stable_marker(&build).is_err());
    }

    #[test]
    fn newer_llama_build_is_an_update() {
        assert!(release_is_newer(Some("b9968"), "b9983"));
    }

    #[test]
    fn candidate_runtime_is_isolated_from_active_and_rollback_slots() {
        let candidate = candidate_runtime_dir();
        assert_eq!(
            candidate.file_name().and_then(|name| name.to_str()),
            Some("bin-candidate")
        );
        assert_ne!(candidate, LlamaProcess::managed_binary_dir());
        assert_ne!(candidate, previous_runtime_dir());
    }

    #[test]
    fn older_llama_build_is_not_an_update() {
        assert!(!release_is_newer(Some("b9983"), "b9968"));
    }

    #[test]
    fn equal_llama_build_is_not_an_update() {
        assert!(!release_is_newer(Some("B9983"), "b9983"));
    }

    #[test]
    fn missing_runtime_can_install_latest_build() {
        assert!(release_is_newer(None, "b9983"));
    }

    #[test]
    fn current_windows_cpu_package_name_is_supported() {
        let packages = [asset("llama-b10273-bin-win-cpu-x64.zip")];
        assert!(super::WINDOWS_CPU
            .iter()
            .any(|pattern| find_matching_asset(&packages, pattern).is_some()));
        if cfg!(target_os = "windows") {
            assert_eq!(asset_pattern_for("cpu"), super::WINDOWS_CPU.join("|"));
        }
    }

    #[test]
    fn cuda_12_is_preferred_even_if_cuda_13_appears_first() {
        let assets = vec![
            asset("llama-b10273-bin-win-cuda-13.3-x64.zip"),
            asset("llama-b10273-bin-win-cuda-12.4-x64.zip"),
        ];
        if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
            assert_eq!(asset_pattern_for("cuda"), super::WINDOWS_CUDA.join("|"));
        }
        let selected = super::WINDOWS_CUDA
            .iter()
            .find_map(|pattern| find_matching_asset(&assets, pattern))
            .expect("a CUDA package should match");
        assert!(selected.name.contains("cuda-12.4"));
    }

    #[test]
    fn preferred_cuda_package_is_not_replaced_by_newer_cpu_only_release() {
        let releases = vec![
            GithubRelease {
                tag_name: "b10870".to_string(),
                assets: vec![asset("llama-b10870-bin-win-cpu-x64.zip")],
                ..Default::default()
            },
            GithubRelease {
                tag_name: "b10869".to_string(),
                assets: vec![asset("llama-b10869-bin-win-cuda-12.4-x64.zip")],
                ..Default::default()
            },
        ];
        let patterns = super::windows_x64_patterns();
        let (release, selected) = find_preferred_release_asset(&releases, &patterns)
            .expect("the CUDA package should remain preferred");

        assert_eq!(release.tag_name, "b10869");
        assert!(selected.name.contains("cuda-12.4"));
    }

    #[test]
    fn cuda_runtime_must_match_selected_server_flavor() {
        let assets = vec![
            asset("cudart-llama-bin-win-cuda-13.3-x64.zip"),
            asset("cudart-llama-bin-win-cuda-12.4-x64.zip"),
        ];
        let selected = matching_cuda_runtime_asset(
            &assets,
            "https://example.invalid/llama-b10273-bin-win-cuda-12.4-x64.zip",
        )
        .expect("matching CUDA runtime should exist");
        assert!(selected.name.contains("cuda-12.4"));
        assert_eq!(cuda_package_flavor(&selected.name), Some("12.4"));
    }

    #[test]
    fn windows_sharing_violation_is_treated_as_locked_file() {
        let error = std::io::Error::from_raw_os_error(32);

        assert!(file_is_locked(&error));
    }

    #[test]
    fn windows_lock_violation_is_treated_as_locked_file() {
        let error = std::io::Error::from_raw_os_error(33);

        assert!(file_is_locked(&error));
    }

    #[test]
    fn unrelated_io_errors_are_not_treated_as_locked_files() {
        let error = std::io::Error::new(std::io::ErrorKind::NotFound, "missing");

        assert!(!file_is_locked(&error));
    }
}
