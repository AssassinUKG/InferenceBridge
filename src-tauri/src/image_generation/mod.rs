use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::config::{
    app_support_dir, ImageGenerationConfig, ImageGenerationProfileConfig, ImageModelBundleConfig,
};

pub mod queue;

/// Staging a newer lab binary must never silently promote it to the desktop
/// runner. An explicitly configured path wins; otherwise use the runner that
/// completed the existing Qwen-Image 2.1 certification matrix.
pub(crate) fn select_image_runner(runtime_root: &Path, configured_path: &str) -> Option<PathBuf> {
    let configured_path = configured_path.trim();
    if !configured_path.is_empty() {
        let configured = PathBuf::from(configured_path);
        if configured.is_file() {
            return Some(configured);
        }
    }

    let certified = runtime_root
        .join("stable-diffusion-cpp-cuda12-740c7ae")
        .join("sd-cli.exe");
    certified.is_file().then_some(certified)
}

const MAX_PROMPT_CHARS: usize = 8_000;
const MAX_IMAGE_DIMENSION: u32 = 2_048;
pub const IMAGE_GENERATION_TOOL_NAME: &str = "generate_image";

static STEP_PROGRESS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?P<step>\d{1,4})/(?P<total>\d{1,4})\s*-\s*(?P<seconds>\d+(?:\.\d+)?)s/it")
        .expect("image progress regex must compile")
});

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageGenerationRequest {
    pub prompt: String,
    pub session_id: Option<String>,
    pub bundle_id: Option<String>,
    pub profile_id: Option<String>,
    pub seed: Option<i64>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub steps: Option<u32>,
    pub cfg_scale: Option<f32>,
    pub sampling_method: Option<String>,
    pub negative_prompt: Option<String>,
    /// Base64, data URL, or HTTP(S) image input. API handlers normalize remote
    /// URLs before the job enters the queue.
    pub reference_image: Option<String>,
    /// Desktop chat tools set this flag instead of copying an attachment into
    /// model-generated tool arguments.
    pub use_attached_image: Option<bool>,
    /// Legacy img2img denoising strength. Qwen-Image 2.1 performs direct
    /// instruction-based reference editing and ignores this value.
    pub reference_strength: Option<f32>,
    /// Honest routing hint: image, illustration, infographic, diagram, or chart.
    pub visual_type: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImageGenerationPreview {
    pub bundle_id: String,
    pub bundle_name: String,
    pub profile_id: String,
    pub profile_name: String,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub seed: i64,
    pub output_path: String,
    pub arguments: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageGenerationResult {
    pub job_id: String,
    pub status: String,
    pub bundle_id: String,
    pub bundle_name: String,
    pub quantization: String,
    pub profile_id: String,
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub seed: i64,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg_scale: f32,
    pub sampling_method: String,
    pub reference_image_used: bool,
    pub reference_strength: Option<f32>,
    pub visual_type: String,
    pub elapsed_seconds: f64,
    pub file_size_bytes: Option<u64>,
    pub output_path: Option<String>,
    pub error: Option<String>,
    #[serde(default)]
    pub chat_restore_required: bool,
    #[serde(default = "default_chat_restore_status")]
    pub chat_restore_status: String,
}

fn default_chat_restore_status() -> String {
    "not_required".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageGenerationProgress {
    pub job_id: String,
    pub status: String,
    pub stage: String,
    pub message: String,
    pub bundle_id: String,
    pub profile_id: String,
    pub current_step: u32,
    pub total_steps: u32,
    /// 0.0 to 1.0. Loading/saving stages use small reserved ranges around step progress.
    pub progress: f32,
    pub elapsed_seconds: f64,
    pub eta_seconds: Option<f64>,
    pub started_at: String,
    pub updated_at: String,
    pub done: bool,
    pub error: Option<String>,
    pub output_path: Option<String>,
}

impl ImageGenerationProgress {
    pub fn starting(
        job_id: String,
        bundle_id: String,
        profile_id: String,
        total_steps: u32,
    ) -> Self {
        let now = chrono::Utc::now().to_rfc3339();
        Self {
            job_id,
            status: "running".to_string(),
            stage: "loading".to_string(),
            message: "Loading image model".to_string(),
            bundle_id,
            profile_id,
            current_step: 0,
            total_steps,
            progress: 0.0,
            elapsed_seconds: 0.0,
            eta_seconds: None,
            started_at: now.clone(),
            updated_at: now,
            done: false,
            error: None,
            output_path: None,
        }
    }

    pub fn apply_step(&mut self, parsed: ParsedImageProgress, elapsed_seconds: f64) {
        self.status = "running".to_string();
        self.stage = "generating".to_string();
        self.current_step = parsed.current_step;
        self.total_steps = parsed.total_steps;
        self.progress = if parsed.total_steps == 0 {
            0.05
        } else {
            0.05 + 0.90 * (parsed.current_step as f32 / parsed.total_steps as f32).clamp(0.0, 1.0)
        };
        self.elapsed_seconds = elapsed_seconds;
        self.eta_seconds = Some(
            parsed.seconds_per_step * parsed.total_steps.saturating_sub(parsed.current_step) as f64,
        );
        self.message = format!(
            "Generating image - step {} of {}",
            parsed.current_step, parsed.total_steps
        );
        self.updated_at = chrono::Utc::now().to_rfc3339();
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ImageGenerationCapabilityStatus {
    pub enabled: bool,
    pub ready: bool,
    pub automatic_model_swap_enabled: bool,
    pub runner_path: Option<String>,
    pub output_dir: String,
    pub default_bundle: String,
    pub default_profile: String,
    pub warn_temperature_c: f32,
    pub cooldown_temperature_c: f32,
    pub reasons: Vec<String>,
    pub bundles: Vec<ImageBundleStatus>,
    pub profiles: Vec<ImageProfileStatus>,
    pub size_presets: Vec<ImageSizePreset>,
    pub active_job: Option<ImageGenerationProgress>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImageSizePreset {
    pub id: String,
    pub name: String,
    pub aspect_ratio: String,
    pub width: u32,
    pub height: u32,
    pub tier: String,
    pub note: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImageBundleStatus {
    pub id: String,
    pub name: String,
    pub architecture: String,
    pub quantization: String,
    pub ready: bool,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImageProfileStatus {
    pub id: String,
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub ready: bool,
    pub reason: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ResolvedImageJob {
    pub runner_path: PathBuf,
    pub bundle: ImageModelBundleConfig,
    pub profile: ImageGenerationProfileConfig,
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub seed: i64,
    pub reference_image_path: Option<PathBuf>,
    pub reference_strength: Option<f32>,
    pub visual_type: String,
    pub output_path: PathBuf,
    pub arguments: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParsedImageProgress {
    pub current_step: u32,
    pub total_steps: u32,
    pub seconds_per_step: f64,
}

#[derive(Default)]
pub struct NativeProgressParser {
    tail: String,
    last_step: Option<(u32, u32)>,
}

impl NativeProgressParser {
    pub fn push(&mut self, chunk: &str) -> Option<ParsedImageProgress> {
        self.tail.push_str(chunk);
        if self.tail.len() > 4_096 {
            let keep_from = self
                .tail
                .char_indices()
                .rev()
                .nth(2_047)
                .map(|(index, _)| index)
                .unwrap_or(0);
            self.tail = self.tail[keep_from..].to_string();
        }

        let parsed = STEP_PROGRESS_RE
            .captures_iter(&self.tail)
            .filter_map(|captures| {
                Some(ParsedImageProgress {
                    current_step: captures.name("step")?.as_str().parse().ok()?,
                    total_steps: captures.name("total")?.as_str().parse().ok()?,
                    seconds_per_step: captures.name("seconds")?.as_str().parse().ok()?,
                })
            })
            .last()?;

        if parsed.current_step > parsed.total_steps
            || self.last_step == Some((parsed.current_step, parsed.total_steps))
        {
            return None;
        }
        self.last_step = Some((parsed.current_step, parsed.total_steps));
        Some(parsed)
    }
}

pub fn capability_status(
    config: &ImageGenerationConfig,
    active_job: Option<ImageGenerationProgress>,
) -> ImageGenerationCapabilityStatus {
    let output_dir = configured_output_dir(config);
    let mut reasons = Vec::new();
    let runner = trimmed_path(&config.runner_path);
    if !config.enabled {
        reasons.push("Image generation is disabled in configuration".to_string());
    }
    match runner.as_deref() {
        None => reasons.push("Image runner path is not configured".to_string()),
        Some(path) if !path.is_absolute() => {
            reasons.push("Image runner path must be absolute".to_string())
        }
        Some(path) if !path.is_file() => {
            reasons.push(format!("Image runner does not exist: {}", path.display()))
        }
        Some(_) => {}
    }

    if let Some(path) = trimmed_path(&config.output_dir) {
        if !path.is_absolute() {
            reasons.push("Image output directory must be absolute".to_string());
        } else if path.exists() && !path.is_dir() {
            reasons.push(format!(
                "Image output path is not a directory: {}",
                path.display()
            ));
        }
    }
    if !config.warn_temperature_c.is_finite()
        || !(40.0..=100.0).contains(&config.warn_temperature_c)
    {
        reasons.push("Image warning temperature must be between 40 and 100 C".to_string());
    }
    if !config.cooldown_temperature_c.is_finite()
        || !(20.0..=90.0).contains(&config.cooldown_temperature_c)
    {
        reasons.push("Image cooldown temperature must be between 20 and 90 C".to_string());
    } else if config.cooldown_temperature_c >= config.warn_temperature_c {
        reasons.push("Cooldown temperature must be below warning temperature".to_string());
    }
    if !(1..=32).contains(&config.max_queued_jobs) {
        reasons.push("Image queue capacity must be between 1 and 32".to_string());
    }

    let bundles = config.bundles.iter().map(bundle_status).collect::<Vec<_>>();
    let profiles = config
        .profiles
        .iter()
        .map(profile_status)
        .collect::<Vec<_>>();
    let mut bundle_ids = HashSet::new();
    for bundle in &bundles {
        if !bundle_ids.insert(bundle.id.as_str()) {
            reasons.push(format!("Duplicate image bundle id: {}", bundle.id));
        }
    }
    let mut profile_ids = HashSet::new();
    for profile in &profiles {
        if !profile_ids.insert(profile.id.as_str()) {
            reasons.push(format!("Duplicate image profile id: {}", profile.id));
        }
    }

    let default_bundle_ready = bundles
        .iter()
        .any(|bundle| bundle.id == config.default_bundle && bundle.ready);
    if !default_bundle_ready {
        reasons.push(format!(
            "Default image bundle `{}` is missing or invalid",
            config.default_bundle
        ));
    }
    let default_profile_ready = profiles
        .iter()
        .any(|profile| profile.id == config.default_profile && profile.ready);
    if !default_profile_ready {
        reasons.push(format!(
            "Default image profile `{}` is missing or invalid",
            config.default_profile
        ));
    }

    ImageGenerationCapabilityStatus {
        enabled: config.enabled,
        ready: config.enabled && reasons.is_empty(),
        automatic_model_swap_enabled: config.automatic_model_swap_enabled,
        runner_path: runner.map(|path| path.to_string_lossy().to_string()),
        output_dir: output_dir.to_string_lossy().to_string(),
        default_bundle: config.default_bundle.clone(),
        default_profile: config.default_profile.clone(),
        warn_temperature_c: config.warn_temperature_c,
        cooldown_temperature_c: config.cooldown_temperature_c,
        reasons,
        bundles,
        profiles,
        size_presets: image_size_presets(),
        active_job,
    }
}

pub fn image_size_presets() -> Vec<ImageSizePreset> {
    [
        (
            "recommended_square",
            "Recommended square",
            "1:1",
            1024,
            1024,
            "recommended",
            "Recommended Qwen-Image 2.1 Q4_K_M balance of quality, heat, and generation time.",
        ),
        (
            "official_square",
            "Maximum square",
            "1:1",
            2048,
            2048,
            "max",
            "Native Qwen-Image 2.1 square size; slower and thermally demanding on RTX 3090.",
        ),
        (
            "widescreen",
            "Widescreen",
            "16:9",
            2048,
            1152,
            "official",
            "Official Qwen landscape preset.",
        ),
        (
            "portrait",
            "Tall portrait",
            "9:16",
            1152,
            2048,
            "official",
            "Official Qwen portrait preset.",
        ),
        (
            "landscape_4_3",
            "Landscape",
            "4:3",
            1536,
            1152,
            "official",
            "Official Qwen landscape preset.",
        ),
        (
            "portrait_3_4",
            "Portrait",
            "3:4",
            1152,
            1536,
            "official",
            "Official Qwen portrait preset.",
        ),
        (
            "photo_3_2",
            "Photo landscape",
            "3:2",
            1536,
            1024,
            "official",
            "Official Qwen photographic landscape preset.",
        ),
        (
            "photo_2_3",
            "Photo portrait",
            "2:3",
            1024,
            1536,
            "official",
            "Official Qwen photographic portrait preset.",
        ),
    ]
    .into_iter()
    .map(
        |(id, name, aspect_ratio, width, height, tier, note)| ImageSizePreset {
            id: id.to_string(),
            name: name.to_string(),
            aspect_ratio: aspect_ratio.to_string(),
            width,
            height,
            tier: tier.to_string(),
            note: note.to_string(),
        },
    )
    .collect()
}

pub fn image_generation_tool_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "function",
        "function": {
            "name": IMAGE_GENERATION_TOOL_NAME,
            "description": "Render or edit a real image with InferenceBridge's local Qwen-Image 2.1 Dynamic 2.0 engine. Use this whenever the user asks to create, draw, illustrate, render, or edit an image. The recommended quality defaults are a 1024x1024 canvas, 20 steps, CFG 6, and Euler sampling; omit optional fields unless the user requests a different shape, speed, seed, or exclusions.",
            "parameters": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "A complete visual prompt for the requested image. Preserve the user's subject count and composition: do not turn a requested group or army into one person. Preserve text, style, lighting, and constraints. For a standing person in a portrait canvas, specify head-to-toe framing with the face and feet inside the image unless the user requested a close-up."
                    },
                    "canvas": {
                        "type": "string",
                        "enum": [
                            "square",
                            "max_square",
                            "widescreen",
                            "tall_portrait",
                            "landscape_4_3",
                            "portrait_3_4",
                            "photo_3_2",
                            "photo_2_3"
                        ],
                        "description": "Canvas shape. Omit for the recommended 1024x1024 square. max_square is slower and thermally demanding."
                    },
                    "steps": {
                        "type": "integer",
                        "enum": [8, 20, 30, 40, 50, 60],
                        "description": "Diffusion steps. Omit for the recommended 20-step quality default."
                    },
                    "seed": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 4294967295_u64,
                        "description": "Optional fixed seed for reproducibility. Omit for a fresh random seed."
                    },
                    "negative_prompt": {
                        "type": "string",
                        "description": "Optional concise list of visual defects or unwanted elements."
                    },
                    "use_attached_image": {
                        "type": "boolean",
                        "description": "Set true when the user attached an image and wants its composition, subject, colours, or design used as a visual reference."
                    },
                    "reference_strength": {
                        "type": "number",
                        "minimum": 0.05,
                        "maximum": 1.0,
                        "description": "Legacy img2img redraw strength. Qwen-Image 2.1 uses direct instruction-based reference editing and does not need this field."
                    },
                    "visual_type": {
                        "type": "string",
                        "enum": ["image", "illustration", "infographic"],
                        "description": "The kind of diffusion-rendered visual. Exact charts, flowcharts, architecture diagrams, and data graphics should be returned as Mermaid or self-contained HTML instead of using this tool."
                    }
                },
                "required": ["prompt"]
            }
        }
    })
}

pub fn image_generation_tool_instruction() -> &'static str {
    "InferenceBridge provides a real Qwen-Image 2.1 renderer. For artistic images, illustrations, or visual infographics, call generate_image instead of claiming you cannot make images. A direct image request, or an affirmative reply such as yes, go ahead, or generate it after you offered an image, is already authorization: call the tool immediately and never ask for the same confirmation again. If the user attached an image and wants it edited or reused, inspect it with vision, write the requested edit as a complete prompt, and set use_attached_image=true. Preserve the user's requested subject count; an army or group scene should not silently become a single-person portrait. When describing a standing person on a portrait canvas, keep the entire main subject, including face and feet, inside the frame unless the user requested a close-up. Use: <tool_call>{\"name\":\"generate_image\",\"arguments\":{\"prompt\":\"complete visual prompt\",\"canvas\":\"square\",\"use_attached_image\":true}}</tool_call>. Omit canvas and steps for the Qwen-Image 2.1 defaults (1024x1024, 20 steps, CFG 6, Euler). For a transparent result, explicitly prompt: This is an RGBA image with transparency ... The image has alpha channel and the background is transparent. For exact charts, flowcharts, architecture diagrams, timelines, and visuals with factual labels or numeric data, do not use diffusion: return a fenced mermaid diagram or complete self-contained HTML so InferenceBridge renders it deterministically. Output one image tool call and do not invent a result."
}

fn chat_image_prompt_with_framing(prompt: &str, canvas: &str, use_reference: bool) -> String {
    if use_reference || !["portrait", "portrait_3_4", "photo_2_3"].contains(&canvas) {
        return prompt.to_string();
    }
    let lower = prompt.to_ascii_lowercase();
    let words = lower
        .split(|character: char| !character.is_ascii_alphabetic())
        .filter(|word| !word.is_empty())
        .collect::<std::collections::HashSet<_>>();
    let has_person = [
        "person",
        "people",
        "human",
        "figure",
        "character",
        "man",
        "woman",
        "boy",
        "girl",
        "soldier",
        "soldiers",
        "warrior",
        "warriors",
    ]
    .iter()
    .any(|word| words.contains(word));
    let standing = ["stand", "stands", "standing"]
        .iter()
        .any(|word| words.contains(word))
        || ["full-body", "full body", "full-length", "head-to-toe"]
            .iter()
            .any(|phrase| lower.contains(phrase));
    let close_crop = [
        "close-up",
        "close up",
        "headshot",
        "waist-up",
        "waist up",
        "upper body",
        "bust portrait",
    ]
    .iter()
    .any(|phrase| lower.contains(phrase));
    if has_person && standing && !close_crop {
        format!(
            "{prompt}\nComposition: Frame the entire main subject from head to toe, with the face, hands, legs, and footwear visible and breathing room above the head and below the feet. Do not crop the person at the head, waist, knees, or ankles."
        )
    } else {
        prompt.to_string()
    }
}

pub fn image_request_from_tool_call(
    arguments: &serde_json::Value,
    session_id: &str,
) -> Result<ImageGenerationRequest, String> {
    let object = arguments
        .as_object()
        .ok_or_else(|| "Image tool arguments must be a JSON object".to_string())?;
    let prompt = object
        .get("prompt")
        .or_else(|| object.get("description"))
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| "Image tool call is missing a non-empty prompt".to_string())?;

    let canvas = object
        .get("canvas")
        .or_else(|| object.get("size"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("square")
        .trim()
        .to_ascii_lowercase();
    let preset_id = match canvas.as_str() {
        "square" | "recommended_square" | "1:1" | "1024x1024" => "recommended_square",
        "max_square" | "official_square" | "2048x2048" => "official_square",
        "widescreen" | "16:9" => "widescreen",
        "tall_portrait" | "portrait" | "9:16" => "portrait",
        "landscape_4_3" | "4:3" => "landscape_4_3",
        "portrait_3_4" | "3:4" => "portrait_3_4",
        "photo_3_2" | "3:2" => "photo_3_2",
        "photo_2_3" | "2:3" => "photo_2_3",
        other => {
            return Err(format!(
                "Unsupported image canvas `{other}`. Use square, max_square, widescreen, tall_portrait, landscape_4_3, portrait_3_4, photo_3_2, or photo_2_3."
            ))
        }
    };
    let preset = image_size_presets()
        .into_iter()
        .find(|preset| preset.id == preset_id)
        .expect("built-in image canvas preset exists");

    let steps = match object.get("steps") {
        Some(value) => {
            let value = value
                .as_u64()
                .ok_or_else(|| "Image steps must be an integer".to_string())?;
            let value =
                u32::try_from(value).map_err(|_| "Image steps are out of range".to_string())?;
            if ![8, 20, 30, 40, 50, 60].contains(&value) {
                return Err("Image steps must be 8, 20, 30, 40, 50, or 60".to_string());
            }
            value
        }
        None => 20,
    };
    let seed = object
        .get("seed")
        .map(|value| {
            value
                .as_u64()
                .filter(|seed| *seed <= u32::MAX as u64)
                .map(|seed| seed as i64)
                .ok_or_else(|| "Image seed must be between 0 and 4294967295".to_string())
        })
        .transpose()?;
    let negative_prompt = object
        .get("negative_prompt")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string);
    let use_attached_image = object
        .get("use_attached_image")
        .or_else(|| object.get("use_reference_image"))
        .and_then(serde_json::Value::as_bool);
    let reference_strength = object
        .get("reference_strength")
        .or_else(|| object.get("strength"))
        .map(|value| {
            let value = value
                .as_f64()
                .ok_or_else(|| "Reference strength must be a number".to_string())?
                as f32;
            if !value.is_finite() || !(0.05..=1.0).contains(&value) {
                return Err("Reference strength must be between 0.05 and 1.0".to_string());
            }
            Ok(value)
        })
        .transpose()?;
    let visual_type = object
        .get("visual_type")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or("image")
        .to_ascii_lowercase();
    if !["image", "illustration", "infographic"].contains(&visual_type.as_str()) {
        return Err(
            "Image visual_type must be image, illustration, or infographic; use Mermaid/HTML for exact diagrams and charts."
                .to_string(),
        );
    }

    Ok(ImageGenerationRequest {
        prompt: chat_image_prompt_with_framing(prompt, preset_id, use_attached_image == Some(true)),
        session_id: Some(session_id.to_string()),
        bundle_id: None,
        profile_id: Some("quality".to_string()),
        seed,
        width: Some(preset.width),
        height: Some(preset.height),
        steps: Some(steps),
        cfg_scale: Some(6.0),
        sampling_method: Some("euler".to_string()),
        negative_prompt,
        reference_image: None,
        use_attached_image,
        reference_strength,
        visual_type: Some(visual_type),
    })
}

pub fn resolve_job(
    config: &ImageGenerationConfig,
    request: &ImageGenerationRequest,
    output_path: PathBuf,
) -> Result<ResolvedImageJob, String> {
    resolve_job_with_reference(config, request, output_path, None)
}

pub fn resolve_job_with_reference(
    config: &ImageGenerationConfig,
    request: &ImageGenerationRequest,
    output_path: PathBuf,
    reference_image_path: Option<PathBuf>,
) -> Result<ResolvedImageJob, String> {
    let status = capability_status(config, None);
    if !status.ready {
        return Err(status.reasons.join("; "));
    }
    let prompt = request.prompt.trim();
    if prompt.is_empty() {
        return Err("Image prompt cannot be empty".to_string());
    }
    if prompt.chars().count() > MAX_PROMPT_CHARS {
        return Err(format!(
            "Image prompt exceeds the {MAX_PROMPT_CHARS} character limit"
        ));
    }
    if prompt.contains('\0') {
        return Err("Image prompt contains an invalid null character".to_string());
    }

    let bundle_id = request
        .bundle_id
        .as_deref()
        .unwrap_or(&config.default_bundle);
    let profile_id = request
        .profile_id
        .as_deref()
        .unwrap_or(&config.default_profile);
    let bundle = config
        .bundles
        .iter()
        .find(|bundle| bundle.id == bundle_id)
        .cloned()
        .ok_or_else(|| format!("Unknown image bundle: {bundle_id}"))?;
    let bundle_check = bundle_status(&bundle);
    if !bundle_check.ready {
        return Err(bundle_check.reasons.join("; "));
    }
    if (reference_image_path.is_some() || request.reference_image.is_some())
        && bundle.architecture == "qwen_image_2_1"
        && trimmed_path(&bundle.vision_encoder_path).is_none_or(|path| !path.is_file())
    {
        return Err(
            "Qwen-Image 2.1 reference editing requires a valid vision projector (--llm_vision)"
                .to_string(),
        );
    }
    let mut profile = config
        .profiles
        .iter()
        .find(|profile| profile.id == profile_id)
        .cloned()
        .ok_or_else(|| format!("Unknown image profile: {profile_id}"))?;
    let profile_check = profile_status(&profile);
    if !profile_check.ready {
        return Err(profile_check
            .reason
            .unwrap_or_else(|| format!("Invalid image profile: {profile_id}")));
    }
    if let Some(width) = request.width {
        profile.width = width;
    }
    if let Some(height) = request.height {
        profile.height = height;
    }
    if let Some(steps) = request.steps {
        profile.steps = steps;
    }
    if let Some(cfg_scale) = request.cfg_scale {
        profile.cfg_scale = cfg_scale;
    }
    if let Some(sampling_method) = request.sampling_method.as_ref() {
        profile.sampling_method = sampling_method.trim().to_ascii_lowercase();
    }
    validate_profile(&profile)?;
    let negative_prompt = request
        .negative_prompt
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty());
    if negative_prompt.is_some_and(|value| value.chars().count() > 4_000) {
        return Err("Negative image prompt exceeds the 4000 character limit".to_string());
    }
    if negative_prompt.is_some_and(|value| value.contains('\0')) {
        return Err("Negative image prompt contains an invalid null character".to_string());
    }
    let reference_strength = (bundle.architecture != "qwen_image_2_1"
        && (reference_image_path.is_some() || request.reference_image.is_some()))
    .then(|| request.reference_strength.unwrap_or(0.55));
    if reference_strength.is_some_and(|value| !value.is_finite() || !(0.05..=1.0).contains(&value))
    {
        return Err("Reference strength must be between 0.05 and 1.0".to_string());
    }
    let visual_type = request
        .visual_type
        .as_deref()
        .unwrap_or("image")
        .trim()
        .to_ascii_lowercase();
    if !["image", "illustration", "infographic"].contains(&visual_type.as_str()) {
        return Err(
            "visual_type must be image, illustration, or infographic; use Mermaid or HTML for exact diagrams and charts."
                .to_string(),
        );
    }
    let runner_path = trimmed_path(&config.runner_path)
        .ok_or_else(|| "Image runner path is not configured".to_string())?;
    let seed = request.seed.unwrap_or_else(|| {
        let bytes = *uuid::Uuid::new_v4().as_bytes();
        i64::from(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    });
    let arguments = build_native_arguments(
        &bundle,
        &profile,
        prompt,
        negative_prompt,
        seed,
        &output_path,
        reference_image_path.as_deref(),
        reference_strength,
    );
    Ok(ResolvedImageJob {
        runner_path,
        bundle,
        profile,
        prompt: prompt.to_string(),
        negative_prompt: negative_prompt.map(str::to_string),
        seed,
        reference_image_path,
        reference_strength,
        visual_type,
        output_path,
        arguments,
    })
}

pub fn configured_output_dir(config: &ImageGenerationConfig) -> PathBuf {
    trimmed_path(&config.output_dir).unwrap_or_else(|| app_support_dir().join("images"))
}

pub fn preview_output_path(config: &ImageGenerationConfig) -> PathBuf {
    configured_output_dir(config).join("image-preview.png")
}

pub fn build_preview(
    config: &ImageGenerationConfig,
    request: &ImageGenerationRequest,
) -> Result<ImageGenerationPreview, String> {
    let resolved = resolve_job(config, request, preview_output_path(config))?;
    Ok(ImageGenerationPreview {
        bundle_id: resolved.bundle.id,
        bundle_name: resolved.bundle.name,
        profile_id: resolved.profile.id,
        profile_name: resolved.profile.name,
        width: resolved.profile.width,
        height: resolved.profile.height,
        steps: resolved.profile.steps,
        seed: resolved.seed,
        output_path: resolved.output_path.to_string_lossy().to_string(),
        arguments: resolved.arguments,
    })
}

pub fn output_png_dimensions(path: &Path) -> Result<(u32, u32), String> {
    let bytes =
        std::fs::read(path).map_err(|error| format!("Failed to open generated image: {error}"))?;
    if bytes.len() < 45 {
        return Err("Generated image is incomplete".to_string());
    }
    if &bytes[..8] != b"\x89PNG\r\n\x1a\n" {
        return Err("Generated output is not a valid PNG".to_string());
    }

    let mut cursor = 8_usize;
    let mut width = None;
    let mut height = None;
    let mut saw_image_data = false;
    let mut saw_end = false;
    while cursor < bytes.len() {
        let header_end = cursor
            .checked_add(8)
            .filter(|end| *end <= bytes.len())
            .ok_or_else(|| "Generated PNG has a truncated chunk header".to_string())?;
        let length = u32::from_be_bytes(
            bytes[cursor..cursor + 4]
                .try_into()
                .expect("PNG chunk length is four bytes"),
        ) as usize;
        let kind = &bytes[cursor + 4..header_end];
        let data_start = header_end;
        let data_end = data_start
            .checked_add(length)
            .filter(|end| {
                end.checked_add(4)
                    .is_some_and(|crc_end| crc_end <= bytes.len())
            })
            .ok_or_else(|| "Generated PNG has a truncated chunk".to_string())?;
        let crc_end = data_end + 4;

        let stored_crc = u32::from_be_bytes(
            bytes[data_end..crc_end]
                .try_into()
                .expect("PNG chunk CRC is four bytes"),
        );
        let mut crc_input = Vec::with_capacity(4 + length);
        crc_input.extend_from_slice(kind);
        crc_input.extend_from_slice(&bytes[data_start..data_end]);
        if png_crc32(&crc_input) != stored_crc {
            return Err("Generated PNG failed its integrity check".to_string());
        }

        match kind {
            b"IHDR" if cursor == 8 && length == 13 => {
                width = Some(u32::from_be_bytes(
                    bytes[data_start..data_start + 4]
                        .try_into()
                        .expect("PNG width is four bytes"),
                ));
                height = Some(u32::from_be_bytes(
                    bytes[data_start + 4..data_start + 8]
                        .try_into()
                        .expect("PNG height is four bytes"),
                ));
            }
            b"IHDR" => return Err("Generated PNG has an invalid IHDR chunk".to_string()),
            b"IDAT" => saw_image_data = true,
            b"IEND" if length == 0 => {
                saw_end = true;
                cursor = crc_end;
                break;
            }
            b"IEND" => return Err("Generated PNG has an invalid IEND chunk".to_string()),
            _ => {}
        }
        cursor = crc_end;
    }

    if !saw_image_data || !saw_end || cursor != bytes.len() {
        return Err("Generated PNG is incomplete or has trailing data".to_string());
    }
    let width = width
        .filter(|value| *value > 0)
        .ok_or_else(|| "Generated PNG is missing a valid width in its IHDR chunk".to_string())?;
    let height = height
        .filter(|value| *value > 0)
        .ok_or_else(|| "Generated PNG is missing a valid height in its IHDR chunk".to_string())?;
    Ok((width, height))
}

fn png_crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffff_u32;
    for byte in bytes {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320_u32 & (0_u32.wrapping_sub(crc & 1)));
        }
    }
    !crc
}

// Native backend switches remain explicit to make the generated command auditable.
#[allow(clippy::too_many_arguments)]
fn build_native_arguments(
    bundle: &ImageModelBundleConfig,
    profile: &ImageGenerationProfileConfig,
    prompt: &str,
    negative_prompt: Option<&str>,
    seed: i64,
    output_path: &Path,
    reference_image_path: Option<&Path>,
    reference_strength: Option<f32>,
) -> Vec<String> {
    let mut arguments = vec![
        "--diffusion-model".to_string(),
        bundle.transformer_path.clone(),
        "--vae".to_string(),
        bundle.vae_path.clone(),
        "--llm".to_string(),
        bundle.text_encoder_path.clone(),
        "-p".to_string(),
        prompt.to_string(),
        "--cfg-scale".to_string(),
        profile.cfg_scale.to_string(),
        "--sampling-method".to_string(),
        profile.sampling_method.clone(),
        "-W".to_string(),
        profile.width.to_string(),
        "-H".to_string(),
        profile.height.to_string(),
        "--steps".to_string(),
        profile.steps.to_string(),
        "--seed".to_string(),
        seed.to_string(),
        "--rng".to_string(),
        "cuda".to_string(),
        "--output".to_string(),
        output_path.to_string_lossy().to_string(),
        "--max-vram".to_string(),
        profile.max_vram_gib.to_string(),
        "--verbose".to_string(),
    ];
    // Qwen-Image 2.1 selects its resolution-dependent flow schedule itself.
    // A non-zero value remains available for legacy bundles and manual profiles.
    if profile.flow_shift != 0.0 {
        arguments.push("--flow-shift".to_string());
        arguments.push(profile.flow_shift.to_string());
    }
    if profile.auto_fit {
        arguments.push("--auto-fit".to_string());
        arguments.push("on".to_string());
    }
    if profile.diffusion_flash_attention {
        arguments.push("--diffusion-fa".to_string());
    }
    if let Some(negative_prompt) = negative_prompt {
        arguments.push("-n".to_string());
        arguments.push(negative_prompt.to_string());
    }
    if let Some(reference_image_path) = reference_image_path {
        if bundle.architecture == "qwen_image_2_1" {
            arguments.push("--llm_vision".to_string());
            arguments.push(bundle.vision_encoder_path.clone());
            arguments.push("-r".to_string());
            arguments.push(reference_image_path.to_string_lossy().to_string());
        } else {
            arguments.push("--init-img".to_string());
            arguments.push(reference_image_path.to_string_lossy().to_string());
            arguments.push("--strength".to_string());
            arguments.push(reference_strength.unwrap_or(0.55).to_string());
        }
    }
    arguments
}

fn trimmed_path(value: &str) -> Option<PathBuf> {
    let trimmed = value.trim();
    (!trimmed.is_empty()).then(|| PathBuf::from(trimmed))
}

fn bundle_status(bundle: &ImageModelBundleConfig) -> ImageBundleStatus {
    let mut reasons = Vec::new();
    if bundle.id.trim().is_empty() {
        reasons.push("Bundle id is empty".to_string());
    }
    if !["qwen_image", "qwen_image_2_1"].contains(&bundle.architecture.trim()) {
        reasons.push(format!(
            "Unsupported image architecture: {}",
            bundle.architecture
        ));
    }
    for (role, value, extensions) in [
        (
            "transformer",
            bundle.transformer_path.as_str(),
            &["gguf"][..],
        ),
        (
            "text encoder",
            bundle.text_encoder_path.as_str(),
            &["gguf"][..],
        ),
        ("VAE", bundle.vae_path.as_str(), &["safetensors"][..]),
    ] {
        let Some(path) = trimmed_path(value) else {
            reasons.push(format!("{role} path is not configured"));
            continue;
        };
        if !path.is_absolute() {
            reasons.push(format!("{role} path must be absolute"));
            continue;
        }
        if !path.is_file() {
            reasons.push(format!("{role} file does not exist: {}", path.display()));
            continue;
        }
        let extension = path
            .extension()
            .and_then(|value| value.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if !extensions.contains(&extension.as_str()) {
            reasons.push(format!(
                "{role} has unsupported file type: {}",
                path.display()
            ));
        }
    }
    ImageBundleStatus {
        id: bundle.id.clone(),
        name: bundle.name.clone(),
        architecture: bundle.architecture.clone(),
        quantization: bundle.quantization.clone(),
        ready: reasons.is_empty(),
        reasons,
    }
}

fn profile_status(profile: &ImageGenerationProfileConfig) -> ImageProfileStatus {
    let reason = validate_profile(profile).err();
    ImageProfileStatus {
        id: profile.id.clone(),
        name: profile.name.clone(),
        width: profile.width,
        height: profile.height,
        steps: profile.steps,
        ready: reason.is_none(),
        reason,
    }
}

fn validate_profile(profile: &ImageGenerationProfileConfig) -> Result<(), String> {
    if profile.id.trim().is_empty() {
        return Err("Image profile id is empty".to_string());
    }
    if !(64..=MAX_IMAGE_DIMENSION).contains(&profile.width)
        || !(64..=MAX_IMAGE_DIMENSION).contains(&profile.height)
        || !profile.width.is_multiple_of(32)
        || !profile.height.is_multiple_of(32)
    {
        return Err(format!(
            "Image dimensions must be multiples of 32 between 64 and {MAX_IMAGE_DIMENSION}"
        ));
    }
    if !(1..=150).contains(&profile.steps) {
        return Err("Image steps must be between 1 and 150".to_string());
    }
    if !["euler", "euler_a", "heun", "dpm2", "dpm++2m"].contains(&profile.sampling_method.as_str())
    {
        return Err(format!(
            "Unsupported image sampler: {}",
            profile.sampling_method
        ));
    }
    if !profile.cfg_scale.is_finite() || !(0.0..=20.0).contains(&profile.cfg_scale) {
        return Err("Image CFG scale must be between 0 and 20".to_string());
    }
    if !profile.flow_shift.is_finite() || !(-20.0..=20.0).contains(&profile.flow_shift) {
        return Err("Image flow shift must be between -20 and 20".to_string());
    }
    if !profile.max_vram_gib.is_finite() || !(-16.0..=128.0).contains(&profile.max_vram_gib) {
        return Err("Image max VRAM must be between -16 and 128 GiB".to_string());
    }
    if profile.timeout_seconds < 30 || profile.timeout_seconds > 14_400 {
        return Err("Image timeout must be between 30 seconds and 4 hours".to_string());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        build_native_arguments, image_generation_tool_schema, image_request_from_tool_call,
        image_size_presets, output_png_dimensions, select_image_runner,
        ImageGenerationProfileConfig, ImageModelBundleConfig, NativeProgressParser,
    };
    use crate::config::ImageGenerationConfig;
    use std::path::Path;

    #[test]
    fn staged_image_runtime_does_not_auto_replace_certified_runner() {
        let root = std::env::temp_dir().join(format!(
            "ib-image-runtime-selection-{}",
            uuid::Uuid::new_v4()
        ));
        let certified_dir = root.join("stable-diffusion-cpp-cuda12-740c7ae");
        let staged_dir = root.join("stable-diffusion-cpp-cuda12-95b3090");
        std::fs::create_dir_all(&certified_dir).expect("certified fixture directory");
        std::fs::create_dir_all(&staged_dir).expect("staged fixture directory");
        let certified = certified_dir.join("sd-cli.exe");
        let staged = staged_dir.join("sd-cli.exe");
        std::fs::write(&certified, b"certified").expect("certified fixture");
        std::fs::write(&staged, b"staged").expect("staged fixture");

        assert_eq!(select_image_runner(&root, ""), Some(certified.clone()));
        assert_eq!(
            select_image_runner(&root, "C:\\missing\\sd-cli.exe"),
            Some(certified.clone())
        );
        assert_eq!(
            select_image_runner(&root, staged.to_str().expect("fixture path")),
            Some(staged.clone()),
            "only an explicit configured path may select the staged runner"
        );

        std::fs::remove_file(staged).expect("remove staged fixture");
        std::fs::remove_file(certified).expect("remove certified fixture");
        std::fs::remove_dir(staged_dir).expect("remove staged fixture directory");
        std::fs::remove_dir(certified_dir).expect("remove certified fixture directory");
        std::fs::remove_dir(root).expect("remove fixture root");
    }

    fn bundle() -> ImageModelBundleConfig {
        ImageModelBundleConfig {
            id: "qwen".to_string(),
            name: "Qwen".to_string(),
            architecture: "qwen_image".to_string(),
            quantization: "Q6_K".to_string(),
            transformer_path: "C:\\models\\transformer.gguf".to_string(),
            text_encoder_path: "C:\\models\\encoder.gguf".to_string(),
            vision_encoder_path: String::new(),
            vae_path: "C:\\models\\vae.safetensors".to_string(),
        }
    }

    #[test]
    fn native_arguments_are_allowlisted_and_prompt_is_one_argument() {
        let profile = ImageGenerationProfileConfig::default();
        let prompt = "A cat beside a sign reading \"EXACT TEXT\"";
        let arguments = build_native_arguments(
            &bundle(),
            &profile,
            prompt,
            Some("blurry, distorted"),
            42,
            Path::new("output.png"),
            None,
            None,
        );
        assert_eq!(
            arguments[arguments.iter().position(|arg| arg == "-p").unwrap() + 1],
            prompt
        );
        assert!(arguments.contains(&"--auto-fit".to_string()));
        assert_eq!(
            arguments[arguments
                .iter()
                .position(|argument| argument == "--auto-fit")
                .expect("auto-fit flag")
                + 1],
            "on"
        );
        assert!(arguments.contains(&"--diffusion-fa".to_string()));
        assert!(!arguments.contains(&"--taesd".to_string()));
        assert_eq!(
            arguments[arguments.iter().position(|arg| arg == "-n").unwrap() + 1],
            "blurry, distorted"
        );
        assert_eq!(
            arguments[arguments.iter().position(|arg| arg == "--steps").unwrap() + 1],
            "20"
        );
        assert!(!arguments.contains(&"--flow-shift".to_string()));
    }

    #[test]
    fn qwen_image_2_1_edit_uses_reference_and_vision_projector_flags() {
        let mut qwen_2_1 = bundle();
        qwen_2_1.architecture = "qwen_image_2_1".to_string();
        qwen_2_1.vision_encoder_path = "C:\\models\\mmproj-F16.gguf".to_string();
        let arguments = build_native_arguments(
            &qwen_2_1,
            &ImageGenerationProfileConfig::default(),
            "Replace the background",
            None,
            42,
            Path::new("output.png"),
            Some(Path::new("reference.png")),
            Some(0.55),
        );
        assert!(arguments.contains(&"--llm_vision".to_string()));
        assert!(arguments.contains(&"C:\\models\\mmproj-F16.gguf".to_string()));
        assert!(arguments.contains(&"-r".to_string()));
        assert!(arguments.contains(&"reference.png".to_string()));
        assert!(!arguments.contains(&"--init-img".to_string()));
        assert!(!arguments.contains(&"--strength".to_string()));
    }

    #[test]
    fn quality_defaults_and_official_sizes_are_stable() {
        let config = ImageGenerationConfig::default();
        assert_eq!(config.default_bundle, "qwen-image-2.1-q4-k-m");
        assert_eq!(config.default_profile, "quality");
        let quality = config
            .profiles
            .iter()
            .find(|profile| profile.id == config.default_profile)
            .expect("quality profile should exist");
        assert_eq!(
            (quality.width, quality.height, quality.steps),
            (1024, 1024, 20)
        );
        assert_eq!(quality.sampling_method, "euler");
        assert!((quality.cfg_scale - 6.0).abs() < f32::EPSILON);

        let presets = image_size_presets();
        let recommended = presets
            .first()
            .expect("recommended square preset should exist");
        assert_eq!(recommended.id, "recommended_square");
        assert_eq!((recommended.width, recommended.height), (1024, 1024));
        for aspect_ratio in ["1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3"] {
            assert!(
                presets
                    .iter()
                    .any(|preset| preset.aspect_ratio == aspect_ratio),
                "missing {aspect_ratio} preset"
            );
        }
    }

    #[test]
    fn image_tool_uses_protected_quality_defaults_and_typed_canvases() {
        let schema = image_generation_tool_schema();
        assert_eq!(schema["function"]["name"], "generate_image");
        assert_eq!(schema["function"]["parameters"]["required"][0], "prompt");
        assert!(
            schema["function"]["parameters"]["properties"]["prompt"]["description"]
                .as_str()
                .unwrap()
                .contains("subject count")
        );

        let request = image_request_from_tool_call(
            &serde_json::json!({
                "prompt": "A red fox in snow",
                "canvas": "16:9"
            }),
            "session-1",
        )
        .expect("valid image tool call");
        assert_eq!((request.width, request.height), (Some(2048), Some(1152)));
        assert_eq!(request.steps, Some(20));
        assert_eq!(request.cfg_scale, Some(6.0));
        assert_eq!(request.sampling_method.as_deref(), Some("euler"));
        assert_eq!(request.session_id.as_deref(), Some("session-1"));

        let invalid = image_request_from_tool_call(
            &serde_json::json!({"prompt": "fox", "steps": 12}),
            "session-1",
        );
        assert!(invalid.is_err());
    }

    #[test]
    fn portrait_standing_person_keeps_head_and_feet_in_frame() {
        let request = image_request_from_tool_call(
            &serde_json::json!({
                "prompt": "A USA Army soldier in combat boots stands in a heroic pose",
                "canvas": "portrait_3_4"
            }),
            "session-1",
        )
        .expect("valid standing-person image request");
        assert!(request
            .prompt
            .contains("Frame the entire main subject from head to toe"));
        assert!(request.prompt.contains("Do not crop"));
    }

    #[test]
    fn framing_safeguard_preserves_closeups_references_and_landscapes() {
        for arguments in [
            serde_json::json!({
                "prompt": "Close-up of a soldier standing under a streetlight",
                "canvas": "portrait_3_4"
            }),
            serde_json::json!({
                "prompt": "A soldier standing under a streetlight",
                "canvas": "portrait_3_4",
                "use_attached_image": true
            }),
            serde_json::json!({
                "prompt": "A soldier standing under a streetlight",
                "canvas": "widescreen"
            }),
        ] {
            let original = arguments["prompt"].as_str().unwrap();
            let request =
                image_request_from_tool_call(&arguments, "session-1").expect("valid image request");
            assert_eq!(request.prompt, original);
        }
    }

    #[test]
    fn native_progress_parser_handles_split_and_repeated_chunks() {
        let mut parser = NativeProgressParser::default();
        assert_eq!(parser.push("loading model\r  |===="), None);
        let parsed = parser
            .push("====> | 11/50 - 3.54s/it\r")
            .expect("step should parse");
        assert_eq!(parsed.current_step, 11);
        assert_eq!(parsed.total_steps, 50);
        assert!((parsed.seconds_per_step - 3.54).abs() < f64::EPSILON);
        assert_eq!(parser.push("  |====> | 11/50 - 3.54s/it\r"), None);
    }

    #[test]
    fn native_progress_parser_matches_measured_qwen_runner_output_only() {
        let mut parser = NativeProgressParser::default();
        let parsed = parser
            .push("\u{1b}[DEBUG]\r  |=======================> | 23/50 - 3.58s/it\u{1b}[K")
            .expect("measured runner progress should parse");
        assert_eq!(parsed.current_step, 23);
        assert_eq!(parsed.total_steps, 50);
        assert_eq!(
            parser.push("  |########| 104/104 - 662.24MB/s\u{1b}[K"),
            None
        );
    }

    #[test]
    fn png_dimensions_reject_non_png_data() {
        let path = std::env::temp_dir().join(format!("ib-image-test-{}.bin", uuid::Uuid::new_v4()));
        std::fs::write(&path, b"not a PNG").expect("fixture should write");
        let result = output_png_dimensions(&path);
        let _ = std::fs::remove_file(path);
        assert!(result.is_err());
    }

    #[test]
    fn png_dimensions_reject_header_without_image_data_or_end_chunk() {
        let path = std::env::temp_dir().join(format!("ib-image-test-{}.png", uuid::Uuid::new_v4()));
        let mut header_only = b"\x89PNG\r\n\x1a\n".to_vec();
        header_only.extend_from_slice(&13_u32.to_be_bytes());
        header_only.extend_from_slice(b"IHDR");
        header_only.extend_from_slice(&[0, 0, 0, 64, 0, 0, 0, 64, 8, 2, 0, 0, 0]);
        header_only.extend_from_slice(&[0, 0, 0, 0]);
        header_only.resize(45, 0);
        std::fs::write(&path, header_only).expect("fixture should write");
        let result = output_png_dimensions(&path);
        let _ = std::fs::remove_file(path);
        assert!(result.is_err());
    }
}
