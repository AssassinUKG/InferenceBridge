use serde::Serialize;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::config::KnowledgeConfig;
use crate::engine::client::LlamaClient;
use crate::engine::process::{LaunchConfig, ProcessState};
use crate::state::SharedState;

#[derive(Debug, Clone, Copy)]
enum AuxiliaryKind {
    Embedding,
    Reranker,
}

impl AuxiliaryKind {
    fn label(self) -> &'static str {
        match self {
            Self::Embedding => "embedding",
            Self::Reranker => "reranker",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct KnowledgeRuntimeStatus {
    pub enabled: bool,
    pub mode: String,
    pub embedding_model_path: String,
    pub embedding_running: bool,
    pub embedding_port: Option<u16>,
    pub reranker_model_path: String,
    pub reranker_running: bool,
    pub reranker_port: Option<u16>,
    pub gpu_layers: i32,
    pub context_size: u32,
    pub candidate_multiplier: usize,
    pub semantic_weight: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct KnowledgeBenchmarkReport {
    pub passed: bool,
    pub model: String,
    pub reranker_model: String,
    pub backend: String,
    pub gpu_layers: i32,
    pub samples: usize,
    pub dimensions: usize,
    pub elapsed_ms: u64,
    pub vectors_per_second: f64,
    pub finite_vectors: bool,
    pub embedding_relevance_passed: bool,
    pub embedding_relevant_score: f64,
    pub embedding_irrelevant_score: f64,
    pub reranker_tested: bool,
    pub reranker_passed: bool,
    pub reranker_elapsed_ms: u64,
    pub reranker_relevant_score: Option<f64>,
    pub reranker_irrelevant_score: Option<f64>,
    pub recommendation: String,
}

fn model_path(config: &KnowledgeConfig, kind: AuxiliaryKind) -> &str {
    match kind {
        AuxiliaryKind::Embedding => &config.embedding_model_path,
        AuxiliaryKind::Reranker => &config.reranker_model_path,
    }
}

fn filename(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| path.to_string_lossy().to_string())
}

fn auxiliary_backend_preference(
    config: &KnowledgeConfig,
    process_config: &crate::config::ProcessConfig,
) -> String {
    if config.gpu_layers == 0 {
        "auto".to_string()
    } else {
        process_config.backend_preference.clone()
    }
}

fn build_launch_config(
    config: &KnowledgeConfig,
    process_config: &crate::config::ProcessConfig,
    kind: AuxiliaryKind,
) -> Result<LaunchConfig, String> {
    let path = PathBuf::from(model_path(config, kind).trim());
    if path.as_os_str().is_empty() {
        return Err(format!("No {} model is configured", kind.label()));
    }
    if !path.is_file() {
        return Err(format!(
            "Configured {} model does not exist: {}",
            kind.label(),
            path.display()
        ));
    }
    let extra_args = match kind {
        AuxiliaryKind::Embedding => vec![
            "--embeddings".to_string(),
            "--pooling".to_string(),
            // Qwen's official GGUF card requires last-token pooling. Mean
            // pooling produces valid-looking vectors but degrades retrieval.
            "last".to_string(),
        ],
        AuxiliaryKind::Reranker => vec![
            "--reranking".to_string(),
            "--pooling".to_string(),
            "rank".to_string(),
        ],
    };
    Ok(LaunchConfig {
        model_path: path,
        hf_repo: None,
        hf_file: None,
        context_size: Some(config.context_size.max(512)),
        gpu_layers: config.gpu_layers,
        threads: config.threads,
        threads_batch: config.threads,
        port: 0,
        // `gpu_layers = 0` controls CPU execution. Keep binary discovery on
        // auto so IB's managed CUDA-capable llama-server can still be reused;
        // that binary also runs pure CPU inference and lives in a generic bin
        // directory that must not be filtered out as a non-CPU package.
        backend_preference: auxiliary_backend_preference(config, process_config),
        batch_size: config.batch_size.max(32),
        ubatch_size: config.batch_size.clamp(32, 512),
        flash_attn: false,
        use_mmap: true,
        use_mlock: false,
        cont_batching: true,
        parallel_slots: 1,
        main_gpu: process_config.main_gpu,
        defrag_thold: 0.0,
        rope_freq_scale: 0.0,
        fit_mode: None,
        cache_ram_mb: None,
        slot_save_path: String::new(),
        cache_idle_slots: false,
        lora_paths: Vec::new(),
        lora_init_without_apply: true,
        ctxcp: None,
        use_jinja: false,
        reasoning_mode: None,
        reasoning_effort: None,
        reasoning_preserve: false,
        template_mode: "builtin".to_string(),
        template_source: None,
        template_file: None,
        template_name: None,
        chat_template_kwargs_json: None,
        extra_args,
        kv_cache_precision: "f16".to_string(),
        cache_type_k: "f16".to_string(),
        cache_type_v: "f16".to_string(),
        kv_unified: false,
        no_warmup: false,
        ctx_shift: false,
        tensor_split: Vec::new(),
        draft_model_path: String::new(),
        spec_type: String::new(),
        spec_draft_n_max: 0,
        draft_max_tokens: 0,
        draft_min_tokens: 0,
        draft_p_min: 0.0,
        diffusion_n_predict: 1,
        diffusion_kv_cache: "off".to_string(),
        diffusion_visual: false,
        diffusion_extra_args: Vec::new(),
        attach_mmproj: false,
    })
}

async fn ensure_runtime(state: &SharedState, kind: AuxiliaryKind) -> Result<(u16, String), String> {
    let (knowledge, process_config, process, gpu_ownership) = {
        let app = state.read().await;
        let process = match kind {
            AuxiliaryKind::Embedding => app.knowledge_embedding_process.clone(),
            AuxiliaryKind::Reranker => app.knowledge_reranker_process.clone(),
        };
        (
            app.config.knowledge.clone(),
            app.config.process.clone(),
            process,
            app.gpu_ownership.clone(),
        )
    };
    if !knowledge.enabled {
        return Err("The dedicated knowledge runtime is disabled".to_string());
    }
    let launch = build_launch_config(&knowledge, &process_config, kind)?;
    let mut gpu_claim = if launch.gpu_layers != 0 {
        Some(
            gpu_ownership
                .claim(
                    crate::gpu_ownership::GpuWorkload::Knowledge,
                    &[
                        crate::gpu_ownership::GpuWorkload::Idle,
                        crate::gpu_ownership::GpuWorkload::Knowledge,
                    ],
                    None,
                )
                .map_err(|error| {
                    format!(
                        "{error}. Set Knowledge GPU layers to 0 to keep this lane in system RAM, or unload the current GPU workload first."
                    )
                })?,
        )
    } else {
        None
    };
    let expected = filename(&launch.model_path);
    let timeout = Duration::from_secs(process_config.model_load_timeout_secs.clamp(30, 600));
    let mut process = process.lock().await;
    if process.state() == ProcessState::Running
        && process.current_model() == Some(expected.as_str())
        && process.check_health().await
    {
        if let Some(claim) = gpu_claim.as_mut() {
            claim.commit();
        }
        return Ok((process.port(), expected));
    }
    if !process_config.llama_server_path.trim().is_empty() {
        process.set_server_path(PathBuf::from(&process_config.llama_server_path));
    }
    process
        .launch(launch)
        .await
        .map_err(|error| format!("Could not launch the {} runtime: {error}", kind.label()))?;
    if let Err(error) = process.wait_for_healthy(timeout).await {
        let _ = process.shutdown().await;
        return Err(format!(
            "The {} runtime did not become healthy: {error}",
            kind.label()
        ));
    }
    process.set_state_running();
    if let Some(claim) = gpu_claim.as_mut() {
        claim.commit();
    }
    Ok((process.port(), expected))
}

fn parse_embeddings(value: &Value, expected: usize) -> Result<Vec<Vec<f32>>, String> {
    let data = value
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| "Embedding response did not contain a data array".to_string())?;
    if data.len() != expected {
        return Err(format!(
            "Embedding response returned {} vectors for {expected} inputs",
            data.len()
        ));
    }
    let mut indexed =
        data.iter()
            .map(|item| {
                let index = item.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let vector =
                    item.get("embedding")
                        .and_then(Value::as_array)
                        .ok_or_else(|| "Embedding item did not contain a vector".to_string())?
                        .iter()
                        .map(|number| {
                            number.as_f64().map(|number| number as f32).ok_or_else(|| {
                                "Embedding vector contained a non-number".to_string()
                            })
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                Ok::<_, String>((index, vector))
            })
            .collect::<Result<Vec<_>, _>>()?;
    indexed.sort_by_key(|(index, _)| *index);
    Ok(indexed.into_iter().map(|(_, vector)| vector).collect())
}

pub async fn embed_texts(state: &SharedState, texts: &[String]) -> Result<Vec<Vec<f32>>, String> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    let (port, model) = ensure_runtime(state, AuxiliaryKind::Embedding).await?;
    let client = LlamaClient::new(port);
    let body = json!({"model": model, "input": texts});
    let response = client
        .embeddings(&body)
        .await
        .map_err(|error| format!("Embedding request failed: {error}"))?;
    parse_embeddings(&response, texts.len())
}

pub async fn rerank_texts(
    state: &SharedState,
    query: &str,
    texts: &[String],
    top_n: usize,
) -> Result<Vec<(usize, f64)>, String> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    let (port, model) = ensure_runtime(state, AuxiliaryKind::Reranker).await?;
    let response = reqwest::Client::new()
        .post(format!("http://127.0.0.1:{port}/rerank"))
        .json(&json!({
            "model": model,
            "query": query,
            "documents": texts,
            "top_n": top_n.clamp(1, texts.len()),
        }))
        .send()
        .await
        .map_err(|error| format!("Reranker request failed: {error}"))?;
    let status = response.status();
    let body: Value = response
        .json()
        .await
        .map_err(|error| format!("Could not decode reranker response: {error}"))?;
    if !status.is_success() {
        return Err(format!("Reranker returned HTTP {status}: {body}"));
    }
    let rows = body
        .get("results")
        .or_else(|| body.get("data"))
        .and_then(Value::as_array)
        .ok_or_else(|| "Reranker response did not contain results".to_string())?;
    Ok(rows
        .iter()
        .filter_map(|row| {
            let index = row.get("index").and_then(Value::as_u64)? as usize;
            let score = row
                .get("relevance_score")
                .or_else(|| row.get("score"))
                .and_then(Value::as_f64)?;
            Some((index, score))
        })
        .collect())
}

pub fn cosine_similarity(left: &[f32], right: &[f32]) -> f64 {
    if left.len() != right.len() || left.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut left_norm = 0.0f64;
    let mut right_norm = 0.0f64;
    for (left, right) in left.iter().zip(right) {
        let left = f64::from(*left);
        let right = f64::from(*right);
        dot += left * right;
        left_norm += left * left;
        right_norm += right * right;
    }
    if left_norm <= f64::EPSILON || right_norm <= f64::EPSILON {
        0.0
    } else {
        dot / (left_norm.sqrt() * right_norm.sqrt())
    }
}

pub async fn runtime_status(state: &SharedState) -> KnowledgeRuntimeStatus {
    let (config, embedding, reranker) = {
        let app = state.read().await;
        (
            app.config.knowledge.clone(),
            app.knowledge_embedding_process.clone(),
            app.knowledge_reranker_process.clone(),
        )
    };
    let embedding = embedding.lock().await;
    let reranker = reranker.lock().await;
    let embedding_running = embedding.state() == ProcessState::Running;
    let reranker_running = reranker.state() == ProcessState::Running;
    KnowledgeRuntimeStatus {
        enabled: config.enabled,
        mode: if !config.enabled || config.embedding_model_path.trim().is_empty() {
            "lexical_fallback".to_string()
        } else if config.reranker_model_path.trim().is_empty() {
            "embedding_hybrid".to_string()
        } else {
            "embedding_reranker".to_string()
        },
        embedding_model_path: config.embedding_model_path,
        embedding_running,
        embedding_port: embedding_running.then(|| embedding.port()),
        reranker_model_path: config.reranker_model_path,
        reranker_running,
        reranker_port: reranker_running.then(|| reranker.port()),
        gpu_layers: config.gpu_layers,
        context_size: config.context_size,
        candidate_multiplier: config.candidate_multiplier,
        semantic_weight: config.semantic_weight,
    }
}

pub async fn benchmark(state: &SharedState) -> Result<KnowledgeBenchmarkReport, String> {
    let config = state.read().await.config.knowledge.clone();
    let samples = (0..32)
        .map(|index| {
            format!(
                "InferenceBridge semantic retrieval acceptance sample {index}: Rust, Python, CUDA, Windows internals and project documentation."
            )
        })
        .collect::<Vec<_>>();
    let started = Instant::now();
    let vectors = embed_texts(state, &samples).await?;
    let elapsed = started.elapsed();
    let dimensions = vectors.first().map(Vec::len).unwrap_or(0);
    let finite_vectors = dimensions > 0
        && vectors.iter().all(|vector| {
            vector.len() == dimensions && vector.iter().all(|value| value.is_finite())
        });
    let seconds = elapsed.as_secs_f64().max(0.001);
    let vectors_per_second = vectors.len() as f64 / seconds;
    let query = "How does the request scheduler cancel a running request?";
    let relevant = "The request scheduler stores cancellation tokens and removes them after terminal completion.";
    let irrelevant = "Chocolate cake is baked with flour, eggs, cocoa, and sugar.";
    let instructed_query = format!(
        "Instruct: Given a technical project query, retrieve relevant code and documentation that answer the query.\nQuery: {query}"
    );
    let quality_vectors = embed_texts(
        state,
        &[
            instructed_query,
            relevant.to_string(),
            irrelevant.to_string(),
        ],
    )
    .await?;
    let embedding_relevant_score = quality_vectors
        .first()
        .zip(quality_vectors.get(1))
        .map(|(query, document)| cosine_similarity(query, document))
        .unwrap_or_default();
    let embedding_irrelevant_score = quality_vectors
        .first()
        .zip(quality_vectors.get(2))
        .map(|(query, document)| cosine_similarity(query, document))
        .unwrap_or_default();
    let embedding_relevance_passed = embedding_relevant_score - embedding_irrelevant_score >= 0.1;
    let throughput_passed =
        finite_vectors && vectors.len() == samples.len() && vectors_per_second >= 2.0;

    let reranker_tested = !config.reranker_model_path.trim().is_empty();
    let mut reranker_passed = !reranker_tested;
    let mut reranker_elapsed_ms = 0;
    let mut reranker_relevant_score = None;
    let mut reranker_irrelevant_score = None;
    if reranker_tested {
        let reranker_started = Instant::now();
        let ranks = rerank_texts(
            state,
            query,
            &[relevant.to_string(), irrelevant.to_string()],
            2,
        )
        .await?;
        reranker_elapsed_ms = reranker_started.elapsed().as_millis() as u64;
        reranker_relevant_score = ranks
            .iter()
            .find_map(|(index, score)| (*index == 0).then_some(*score));
        reranker_irrelevant_score = ranks
            .iter()
            .find_map(|(index, score)| (*index == 1).then_some(*score));
        reranker_passed = reranker_relevant_score
            .zip(reranker_irrelevant_score)
            .is_some_and(|(relevant, irrelevant)| relevant - irrelevant >= 0.1);
    }
    let passed = throughput_passed && embedding_relevance_passed && reranker_passed;
    Ok(KnowledgeBenchmarkReport {
        passed,
        model: config.embedding_model_path,
        reranker_model: config.reranker_model_path,
        backend: if config.gpu_layers == 0 {
            "CPU / system RAM".to_string()
        } else {
            format!("GPU offload ({} layers)", config.gpu_layers)
        },
        gpu_layers: config.gpu_layers,
        samples: vectors.len(),
        dimensions,
        elapsed_ms: elapsed.as_millis() as u64,
        vectors_per_second,
        finite_vectors,
        embedding_relevance_passed,
        embedding_relevant_score,
        embedding_irrelevant_score,
        reranker_tested,
        reranker_passed,
        reranker_elapsed_ms,
        reranker_relevant_score,
        reranker_irrelevant_score,
        recommendation: if passed {
            if reranker_tested {
                "Accepted for semantic retrieval and classifier reranking".to_string()
            } else {
                "Accepted for embedding-only semantic project retrieval".to_string()
            }
        } else {
            "Keep lexical fallback until throughput and relevant-vs-irrelevant score separation pass"
                .to_string()
        },
    })
}

pub async fn shutdown(state: &SharedState) {
    let (embedding, reranker, gpu_ownership) = {
        let app = state.read().await;
        (
            app.knowledge_embedding_process.clone(),
            app.knowledge_reranker_process.clone(),
            app.gpu_ownership.clone(),
        )
    };
    let _ = embedding.lock().await.shutdown().await;
    let _ = reranker.lock().await.shutdown().await;
    gpu_ownership.release_if(crate::gpu_ownership::GpuWorkload::Knowledge);
}

#[cfg(test)]
mod tests {
    use super::{auxiliary_backend_preference, cosine_similarity};
    use crate::config::{KnowledgeConfig, ProcessConfig};

    #[test]
    fn cosine_similarity_ranks_matching_vectors_above_opposites() {
        let query = [1.0, 0.5, 0.0];
        assert!(cosine_similarity(&query, &[1.0, 0.5, 0.0]) > 0.99);
        assert!(cosine_similarity(&query, &[-1.0, -0.5, 0.0]) < -0.99);
        assert_eq!(cosine_similarity(&query, &[1.0]), 0.0);
    }

    #[test]
    fn cpu_lane_reuses_the_managed_auto_binary_without_gpu_offload() {
        let mut knowledge = KnowledgeConfig::default();
        let process = ProcessConfig {
            backend_preference: "cuda".to_string(),
            ..Default::default()
        };
        assert_eq!(auxiliary_backend_preference(&knowledge, &process), "auto");

        knowledge.gpu_layers = 12;
        assert_eq!(auxiliary_backend_preference(&knowledge, &process), "cuda");
    }
}
