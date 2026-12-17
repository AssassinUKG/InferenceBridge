// Typed wrappers around Tauri invoke calls.

import { Channel, invoke as tauriInvoke } from "@tauri-apps/api/core";
import type { BenchmarkArchive } from "./benchmarkData";

export interface ToolWorkflowInfo {
  id: string; session_id: string; message_id: number; model: string;
  status: "running" | "paused" | "needs_review" | "completed" | "abandoned" | "verification_failed" | "verification_required";
  verification_status?: "not_required" | "required" | "failed" | "passed" | null;
  revision: number; error: string | null; updated_at: string;
  uncertain_actions: number; completed_actions: number;
}
export interface WorkflowActionInfo { turn: number; ordinal: number; call: { name?: string; arguments?: unknown }; status: string }
export interface RequestTimelineEvent { sequence: number; request_id: string; kind: string; at: string; data: unknown }
export interface RequestTimelineInfo { request_id: string; started_at: string; updated_at: string; events: number }
/** Window (not Tauri) event fired after a workflow is resolved in the Tools view. */
export const TOOL_WORKFLOWS_CHANGED_EVENT = "ib-tool-workflows-changed";
export const listToolWorkflows = (refreshVerification = false) =>
  invoke<ToolWorkflowInfo[]>("list_tool_workflows", { refreshVerification });
export const listWorkflowActions = (id: string) => invoke<WorkflowActionInfo[]>("list_workflow_actions", { id });
export const resumeToolWorkflow = (id: string, revision: number, replyLimit?: number) =>
  invoke<void>("resume_tool_workflow", { id, revision, replyLimit: replyLimit ?? null });
export const endToolWorkflow = (id: string, revision: number) => invoke<void>("end_tool_workflow", { id, revision });
export const reviewWorkflowAction = (id: string, revision: number, turn: number, ordinal: number, notRun: boolean, result?: string, success = false) => invoke<void>("review_workflow_action", { id, revision, turn, ordinal, notRun, result: result ?? null, success });
export const getTimelineWarning = () => invoke<string | null>("get_timeline_warning");
export const listRequestTimelines = () => invoke<RequestTimelineInfo[]>("list_request_timelines");
export const getRequestTimeline = (id: string) => invoke<RequestTimelineEvent[]>("get_request_timeline", { id });
export const exportRequestRegression = (id: string) => invoke<unknown>("export_request_regression", { id });
export const replayRequestRegression = (caseData: unknown) => invoke<{ passed: boolean; turns: number; elapsed_ms: number; answer: string; real_tools_executed: number }>("replay_request_regression", { case: caseData });
import type {
  AppSettings,
  ApiAccessInfo,
  ContextStatus,
  DebugApiResponse,
  DetectedImageLabSetup,
  EffectiveProfileInfo,
  GpuStats,
  HubAccessStatus,
  HfSidecarCacheStatus,
  HfSidecarRollbackSummary,
  HfSidecarSyncSummary,
  ImageGenerationCapabilityStatus,
  ImageGenerationPreview,
  ImageGenerationRequest,
  ImageGenerationResult,
  ImageJobRecord,
  ImageQueueSnapshot,
  ImageSwapCertificationReport,
  LlamaServerInfo,
  KnowledgeBenchmarkReport,
  KnowledgeRuntimeStatus,
  LastUsedModelInfo,
  LogEntry,
  MessageInfo,
  ModelInfo,
  ModelLaunchPreferences,
  ProcessStatusInfo,
  RuntimePackInfo,
  DesktopToolSettings,
  McpToolDescriptor,
  ToolAuditEntry,
  ToolApprovalRequest,
  UniversalStopResult,
  RuntimeDoctorReport,
  ServerInfo,
  SessionInfo,
  SavedPromptInfo,
  TemplateDryRunReport,
} from "./types";

export type { HubAccessStatus, HfSidecarCacheStatus, HfSidecarRollbackSummary, HfSidecarSyncSummary } from "./types";

function isTauriRuntime() {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

function invoke<T>(command: string, args?: Record<string, unknown>): Promise<T> {
  if (!isTauriRuntime()) {
    return Promise.reject(
      new Error(
        "Tauri desktop runtime is not available. Start the full app with `npm run tauri dev`; the Vite URL is only the frontend preview."
      )
    );
  }

  return tauriInvoke<T>(command, args);
}

// Image generation

export const getImageGenerationStatus = () =>
  invoke<ImageGenerationCapabilityStatus>("get_image_generation_status");

export const detectImageLabSetup = () =>
  invoke<DetectedImageLabSetup>("detect_image_lab_setup");

export const previewImageGeneration = (request: ImageGenerationRequest) =>
  invoke<ImageGenerationPreview>("preview_image_generation", { request });

export const generateImage = (request: ImageGenerationRequest) =>
  invoke<ImageGenerationResult>("generate_image", { request });

export const cancelImageGeneration = () =>
  invoke<void>("cancel_image_generation");

export const getImageJobs = () =>
  invoke<ImageQueueSnapshot>("get_image_jobs");

export const cancelImageJob = (jobId: string) =>
  invoke<ImageJobRecord>("cancel_image_job", { jobId });

export const certifyImageModelSwap = () =>
  invoke<ImageSwapCertificationReport>("certify_image_model_swap");

export const readGeneratedImageDataUrl = (path: string) =>
  invoke<string>("read_generated_image_data_url", { path });

// Models

export const listModels = () => invoke<ModelInfo[]>("list_models");

export const scanModels = () => invoke<number>("scan_models");

export const setModelVisionOverride = (modelName: string, supportsVision: boolean) =>
  invoke<void>("set_model_vision_override", { modelName, supportsVision });

export const getModelLaunchPreferences = (modelName: string) =>
  invoke<ModelLaunchPreferences>("get_model_launch_preferences", { modelName });

export const getLastUsedModel = () => invoke<LastUsedModelInfo | null>("get_last_used_model");
export const loadLastUsedModel = () => invoke<string>("load_last_used_model");

export const setModelRememberedLaunchConfig = (modelName: string, config: unknown | null) =>
  invoke<void>("set_model_remembered_launch_config", { modelName, config });

export const setModelSavedLaunchConfigs = (modelName: string, configs: unknown[]) =>
  invoke<void>("set_model_saved_launch_configs", { modelName, configs });

export const saveNamedModelLaunchConfig = (modelName: string, config: import("./benchmarkLaunch").SavedModelConfig) =>
  invoke<void>("save_named_model_launch_config", { modelName, config });

export interface LoadModelOptions {
  contextSize?: number;
  gpuLayers?: number;
  threads?: number;
  threadsBatch?: number;
  batchSize?: number;
  ubatchSize?: number;
  flashAttn?: boolean;
  useMmap?: boolean;
  useMlock?: boolean;
  contBatching?: boolean;
  parallelSlots?: number;
  mainGpu?: number;
  defragThold?: number;
  ropeFreqScale?: number;
  kvCachePrecision?: import("./types").KvCachePrecision;
  kvCacheTypeK?: import("./types").KvCacheType;
  kvCacheTypeV?: import("./types").KvCacheType;
  kvUnified?: boolean;
  noWarmup?: boolean;
  ctxShift?: boolean;
  hfRepo?: string;
  hfFile?: string;
  fitMode?: string;
  cacheRamMb?: number | null;
  ctxcp?: number | null;
  useJinja?: boolean;
  reasoningMode?: string;
  reasoningEffort?: import("./reasoning").ReasoningEffort | "";
  reasoningPreserve?: boolean;
  templateMode?: string;
  templateName?: string | null;
  customTemplatePath?: string | null;
  chatTemplateKwargsJson?: string | null;
  draftModelPath?: string | null;
  specType?: string | null;
  specDraftNMax?: number;
  draftMaxTokens?: number;
  draftMinTokens?: number;
  draftPMin?: number;
  attachMmproj?: boolean;
  forceReload?: boolean;
  extraArgs?: string[];
}

export const loadModel = (modelName: string, options?: LoadModelOptions) =>
  invoke<string>("load_model", {
    modelName,
    options: {
      contextSize: options?.contextSize,
      gpuLayers: options?.gpuLayers,
      threads: options?.threads,
      threadsBatch: options?.threadsBatch,
      batchSize: options?.batchSize,
      ubatchSize: options?.ubatchSize,
      flashAttn: options?.flashAttn,
      useMmap: options?.useMmap,
      useMlock: options?.useMlock,
      contBatching: options?.contBatching,
      parallelSlots: options?.parallelSlots,
      mainGpu: options?.mainGpu,
      defragThold: options?.defragThold,
      ropeFreqScale: options?.ropeFreqScale,
      kvCachePrecision: options?.kvCachePrecision,
      kvCacheTypeK: options?.kvCacheTypeK,
      kvCacheTypeV: options?.kvCacheTypeV,
      kvUnified: options?.kvUnified,
      noWarmup: options?.noWarmup,
      ctxShift: options?.ctxShift,
      hfRepo: options?.hfRepo,
      hfFile: options?.hfFile,
      fitMode: options?.fitMode,
      cacheRamMb: options?.cacheRamMb ?? null,
      ctxcp: options?.ctxcp ?? null,
      useJinja: options?.useJinja,
      reasoningMode: options?.reasoningMode,
      reasoningEffort: options?.reasoningEffort,
      reasoningPreserve: options?.reasoningPreserve,
      templateMode: options?.templateMode,
      templateName: options?.templateName ?? null,
      customTemplatePath: options?.customTemplatePath ?? null,
      chatTemplateKwargsJson: options?.chatTemplateKwargsJson ?? null,
      draftModelPath: options?.draftModelPath ?? null,
      specType: options?.specType ?? null,
      specDraftNMax: options?.specDraftNMax,
      draftMaxTokens: options?.draftMaxTokens,
      draftMinTokens: options?.draftMinTokens,
      draftPMin: options?.draftPMin,
      attachMmproj: options?.attachMmproj,
      forceReload: options?.forceReload,
      extraArgs: options?.extraArgs,
    },
  });

export const setActiveModelReasoning = (reasoningMode: "on" | "off") =>
  invoke<string>("set_active_model_reasoning", { reasoningMode });

export const unloadModel = () => invoke<string>("unload_model");

export const universalStop = () => invoke<UniversalStopResult>("universal_stop");

export const swapModel = (modelName?: string, options?: LoadModelOptions) =>
  invoke<string>("swap_model", {
    modelName,
    options: {
      contextSize: options?.contextSize,
      gpuLayers: options?.gpuLayers,
      threads: options?.threads,
      threadsBatch: options?.threadsBatch,
      batchSize: options?.batchSize,
      ubatchSize: options?.ubatchSize,
      flashAttn: options?.flashAttn,
      useMmap: options?.useMmap,
      useMlock: options?.useMlock,
      contBatching: options?.contBatching,
      parallelSlots: options?.parallelSlots,
      mainGpu: options?.mainGpu,
      defragThold: options?.defragThold,
      ropeFreqScale: options?.ropeFreqScale,
      kvCachePrecision: options?.kvCachePrecision,
      kvCacheTypeK: options?.kvCacheTypeK,
      kvCacheTypeV: options?.kvCacheTypeV,
      kvUnified: options?.kvUnified,
      noWarmup: options?.noWarmup,
      ctxShift: options?.ctxShift,
      hfRepo: options?.hfRepo,
      hfFile: options?.hfFile,
      fitMode: options?.fitMode,
      cacheRamMb: options?.cacheRamMb ?? null,
      ctxcp: options?.ctxcp ?? null,
      useJinja: options?.useJinja,
      reasoningMode: options?.reasoningMode,
      reasoningEffort: options?.reasoningEffort,
      reasoningPreserve: options?.reasoningPreserve,
      templateMode: options?.templateMode,
      templateName: options?.templateName ?? null,
      customTemplatePath: options?.customTemplatePath ?? null,
      chatTemplateKwargsJson: options?.chatTemplateKwargsJson ?? null,
      draftModelPath: options?.draftModelPath ?? null,
      specType: options?.specType ?? null,
      specDraftNMax: options?.specDraftNMax,
      draftMaxTokens: options?.draftMaxTokens,
      draftMinTokens: options?.draftMinTokens,
      draftPMin: options?.draftPMin,
      attachMmproj: options?.attachMmproj,
      forceReload: options?.forceReload,
      extraArgs: options?.extraArgs,
    },
  });

export const getProcessStatus = () =>
  invoke<ProcessStatusInfo>("get_process_status");

export const killProcess = (pid: number) =>
  invoke<string>("kill_process", { pid });

export const recoverApiPort = (pid: number, port: number, expectedKind: string) =>
  invoke<string>("recover_api_port", { pid, port, expectedKind });

export const checkLlamaServer = () =>
  invoke<ServerInfo>("check_llama_server");

export const updateLlamaServer = () =>
  invoke<string>("update_llama_server");

export const getLlamaInfo = () =>
  invoke<LlamaServerInfo>("get_llama_info");

export const listRuntimePacks = () =>
  invoke<RuntimePackInfo[]>("list_runtime_packs");

export const downloadLlamaBuild = (backend: string) =>
  invoke<string>("download_llama_build", { backend });

export const stageLlamaCandidate = (backend: string, nightly = false) =>
  invoke<string>("stage_llama_candidate", { backend, nightly });

export const rollbackLlamaBuild = () =>
  invoke<string>("rollback_llama_build");

// Settings

export const getSettings = () => invoke<AppSettings>("get_settings");

export const getApiAccessInfo = () => invoke<ApiAccessInfo>("get_api_access_info");

export const getConfigFilePath = () => invoke<string>("get_config_file_path");

export const updateSettings = (settings: AppSettings) =>
  invoke<void>("update_settings", { settings });

export const setApiServerRunning = (running: boolean) =>
  invoke<string>("set_api_server_running", { running });

export const getKnowledgeRuntimeStatus = () =>
  invoke<KnowledgeRuntimeStatus>("get_knowledge_runtime_status");

export const benchmarkKnowledgeRuntime = () =>
  invoke<KnowledgeBenchmarkReport>("benchmark_knowledge_runtime");

export const stopKnowledgeRuntime = () =>
  invoke<void>("stop_knowledge_runtime");

export const listChatKnowledgeDocuments = () =>
  invoke<import("./types").KnowledgeDocumentInfo[]>("list_chat_knowledge_documents");

export const addChatKnowledgeDocument = (name: string, content: string, source?: string) =>
  invoke<import("./types").KnowledgeDocumentInfo>("add_chat_knowledge_document", { name, content, source });

export const deleteChatKnowledgeDocument = (id: string) =>
  invoke<void>("delete_chat_knowledge_document", { id });

// Chat

export interface SamplingParams {
  reasoning_effort?: import("./reasoning").ReasoningEffort;
  temperature?: number;
  top_p?: number;
  top_k?: number;
  min_p?: number;
  presence_penalty?: number;
  repeat_penalty?: number;
  max_tokens?: number;
  seed?: number;
  use_knowledge?: boolean;
  context_notes?: string;
}

export const sendMessage = (
  sessionId: string,
  content: string,
  sampling?: SamplingParams,
  imagesBase64?: readonly string[],
  showThinking?: boolean | null
) =>
  invoke<string>("send_message", {
    sessionId,
    content,
    temperature: sampling?.temperature,
    topP: sampling?.top_p,
    topK: sampling?.top_k,
    minP: sampling?.min_p,
    presencePenalty: sampling?.presence_penalty,
    repeatPenalty: sampling?.repeat_penalty,
    maxTokens: sampling?.max_tokens,
    seed: sampling?.seed,
    imagesBase64,
    showThinking,
    useKnowledge: sampling?.use_knowledge,
    contextNotes: sampling?.context_notes,
    reasoningEffort: sampling?.reasoning_effort,
  });

export const stopGeneration = (sessionId?: string | null) =>
  invoke<void>("stop_generation", { sessionId: sessionId ?? null });

export const stopGenerationRequest = (requestId: string) =>
  invoke<boolean>("stop_generation_request", { requestId });

export const getDesktopToolSettings = () =>
  invoke<DesktopToolSettings>("get_desktop_tool_settings");

export const updateDesktopToolSettings = (settings: DesktopToolSettings) =>
  invoke<DesktopToolSettings>("update_desktop_tool_settings", { settings });

export const getSessionDesktopToolSettings = (sessionId: string) =>
  invoke<DesktopToolSettings | null>("get_session_desktop_tool_settings", { sessionId });

export const updateSessionDesktopToolSettings = (
  sessionId: string,
  settings: DesktopToolSettings | null,
) => invoke<DesktopToolSettings | null>("update_session_desktop_tool_settings", {
  sessionId,
  settings,
});

export const listDesktopToolAudit = (query?: string, limit = 200) =>
  invoke<ToolAuditEntry[]>("list_desktop_tool_audit", {
    query: query?.trim() || null,
    limit,
  });

export const clearDesktopToolAudit = () =>
  invoke<number>("clear_desktop_tool_audit");

export const respondDesktopToolApproval = (
  requestId: string,
  approved: boolean,
  selectedHunks?: number[],
) => invoke<void>("respond_desktop_tool_approval", {
  requestId,
  approved,
  selectedHunks,
});

export type { ToolApprovalRequest };

// Sessions

export const createSession = (name: string) =>
  invoke<string>("create_session", { name });

export const listSessions = () => invoke<SessionInfo[]>("list_sessions");

export const searchSessions = (query: string) =>
  invoke<SessionInfo[]>("search_sessions", { query });

export const deleteSession = (sessionId: string) =>
  invoke<void>("delete_session", { sessionId });

export const renameSession = (sessionId: string, name: string) =>
  invoke<void>("rename_session", { sessionId, name });

export const deleteMessage = (sessionId: string, messageId: number) =>
  invoke<void>("delete_message", { sessionId, messageId });

export const truncateMessagesFrom = (sessionId: string, messageId: number) =>
  invoke<void>("truncate_messages_from", { sessionId, messageId });

export const setSessionPinned = (sessionId: string, pinned: boolean) =>
  invoke<void>("set_session_pinned", { sessionId, pinned });

export const getSessionMessages = (sessionId: string) =>
  invoke<MessageInfo[]>("get_session_messages", { sessionId });

export const setSessionSystemPrompt = (sessionId: string, content: string | null) =>
  invoke<void>("set_session_system_prompt", { sessionId, content });

export const listSavedPrompts = () =>
  invoke<SavedPromptInfo[]>("list_saved_prompts");

export const savePrompt = (id: string | null, name: string, content: string) =>
  invoke<string>("save_prompt", { id, name, content });

export const deleteSavedPrompt = (id: string) =>
  invoke<void>("delete_saved_prompt", { id });

// Context

export const getContextStatus = () =>
  invoke<ContextStatus>("get_context_status");

// Debug

export const getRawPrompt = () => invoke<string>("get_raw_prompt");

export const getParseTrace = () => invoke<string>("get_parse_trace");

export const getLaunchPreview = () => invoke<string>("get_launch_preview");

export const getEffectiveProfile = (modelName?: string) =>
  invoke<EffectiveProfileInfo>("get_effective_profile", { modelName });

export const getRuntimeDoctor = () =>
  invoke<RuntimeDoctorReport>("get_runtime_doctor");

export const templateDryRun = (request: {
  modelName?: string | null;
  useJinja: boolean;
  templateMode: string;
  templateName?: string | null;
  customTemplatePath?: string | null;
  chatTemplateKwargsJson?: string | null;
  reasoningMode: string;
  parallelSlots: number;
}) => invoke<TemplateDryRunReport>("template_dry_run", { request });

export const getLogs = (limit?: number) =>
  invoke<LogEntry[]>("get_logs", { limit });

export const clearLogs = () => invoke<void>("clear_logs");

export const debugApiRequest = (request: {
  method: string;
  path: string;
  body?: string | null;
}) => invoke<DebugApiResponse>("debug_api_request", { request });

// GPU Stats

export const getGpuStats = () => invoke<GpuStats>("get_gpu_stats");

// Model Browser

export interface HubQuant {
  quant: string;
  size_bytes?: number | null;
  size_gb: number;
  url: string;
  filename: string;
  source_revision?: string | null;
  file_oid?: string | null;
}

export interface HubCompanion {
  size_bytes?: number | null;
  url: string;
  filename: string;
  source_revision?: string | null;
  file_oid?: string | null;
}

export interface HubModel {
  id: string;
  name: string;
  family: string;
  author: string | null;
  params: string;
  description: string;
  hf_url: string;
  readme?: string | null;
  license?: string | null;
  base_model?: string | null;
  pipeline_tag?: string | null;
  library_name: string | null;
  tags: string[];
  supports_vision: boolean;
  downloads: number;
  likes: number;
  created_at: string | null;
  last_modified: string | null;
  gguf_total: number | null;
  gguf_architecture: string | null;
  gguf_context_length: number | null;
  vision_projector: HubCompanion | null;
  quants: HubQuant[];
}

export interface DownloadProgress {
  id: string;
  filename: string;
  dest_path: string | null;
  partial_path: string | null;
  supports_vision?: boolean | null;
  repo_id?: string | null;
  source_revision?: string | null;
  file_oid?: string | null;
  downloaded_bytes: number;
  total_bytes: number;
  percent: number;
  speed_bps?: number | null;
  eta_seconds?: number | null;
  resumable: boolean;
  attempt: number;
  done: boolean;
  status: string;
  error: string | null;
}

export interface MetadataSyncSummary {
  scanned_models: number;
  matched_models: number;
  updated_models: number;
}

export interface HubModelUpdateFile {
  kind: "weight" | "projector" | "draft";
  filename: string;
  url: string;
  size_bytes: number | null;
  file_oid: string | null;
  local_path: string | null;
  update_available: boolean;
  missing: boolean;
  verified_current: boolean;
}

export interface HubModelUpdateStatus {
  model_name: string;
  repo_id: string;
  remote_revision: string;
  installed_revision: string | null;
  update_available: boolean;
  total_download_bytes: number;
  verification_performed: boolean;
  reason: string;
  files: HubModelUpdateFile[];
}

export const searchHubModels = (query: string, offset: number = 0, sort?: string, tag?: string | null) =>
  invoke<HubModel[]>("search_hub_models", { query, offset, sort, tag: tag ?? null });

export const getHubModelDetails = (repoId: string, includeReadme = false) =>
  invoke<HubModel | null>("get_hub_model_details", { repoId, includeReadme });

export const openExternalUrl = (url: string) =>
  invoke<void>("open_external_url", { url });

export const showInFolder = (path: string) =>
  invoke<void>("show_in_folder", { path });

export const downloadHubModel = (
  url: string,
  filename: string,
  supportsVision?: boolean,
  repoId?: string,
  sourceRevision?: string,
  fileOid?: string,
  visionProjector?: HubCompanion | null,
) => invoke<string>("download_hub_model", {
  url,
  filename,
  supportsVision,
  repoId,
  sourceRevision,
  fileOid,
  visionProjector: visionProjector ?? null,
});

export const listDownloads = () =>
  invoke<DownloadProgress[]>("list_downloads");

export const cancelDownload = (id: string) =>
  invoke<void>("cancel_download", { id });

export const pauseDownload = (id: string) =>
  invoke<void>("pause_download", { id });

export const clearCompletedDownloads = () =>
  invoke<void>("clear_completed_downloads");

export const getHubAccessStatus = () =>
  invoke<HubAccessStatus>("get_hub_access_status");

export const syncLocalModelMetadata = () =>
  invoke<MetadataSyncSummary>("sync_local_model_metadata");

export const checkHubModelUpdate = (modelName: string) =>
  invoke<HubModelUpdateStatus>("check_hub_model_update", { modelName });

export const updateHubModelBundle = (modelName: string) =>
  invoke<string>("update_hub_model_bundle", { modelName });

export const getHfSidecarCacheStatus = () =>
  invoke<HfSidecarCacheStatus[]>("get_hf_sidecar_cache_status");

export const checkHfSidecarUpdates = (modelNames?: string[]) =>
  invoke<HfSidecarSyncSummary>("check_hf_sidecar_updates", {
    modelNames: modelNames ?? null,
  });

export const inspectMcpServerTools = (
  server: import("./types").McpServerSettings,
  timeoutSeconds: number,
) => invoke<McpToolDescriptor[]>("inspect_mcp_server_tools", { server, timeoutSeconds });

export const syncHfSidecarCache = (modelNames?: string[]) =>
  invoke<HfSidecarSyncSummary>("sync_hf_sidecar_cache", {
    modelNames: modelNames ?? null,
  });

export const rollbackHfSidecarCache = (modelName: string) =>
  invoke<HfSidecarRollbackSummary>("rollback_hf_sidecar_cache", { modelName });

export const deleteModelFile = (path: string) =>
  invoke<string>("delete_model_file", { path });

// Benchmarks
export const captureBenchmarkRuntime = () => invoke<unknown>("capture_benchmark_runtime");
export const restoreBenchmarkRuntime = (checkpoint: unknown) => invoke<void>("restore_benchmark_runtime", { checkpoint });
export const loadBenchmarkData = () => invoke<BenchmarkArchive | null>("load_benchmark_data");
export const saveBenchmarkData = (data: unknown) => invoke<void>("save_benchmark_data", { data });
export const loadBenchmarkJob = <TModel, TResult>() => invoke<import("./benchmarkRun").BenchmarkJob<TModel, TResult> | null>("load_benchmark_job");
export const createBenchmarkJob = <TModel, TResult>(plan: import("./benchmarkRun").BenchmarkRunPlan<TModel>) =>
  invoke<import("./benchmarkRun").BenchmarkJob<TModel, TResult>>("create_benchmark_job", { plan });
export const resumeBenchmarkJob = <TModel, TResult>(id: string, revision: number) =>
  invoke<import("./benchmarkRun").BenchmarkJob<TModel, TResult>>("resume_benchmark_job", { id, revision });
export const pauseBenchmarkTrial = (id: string, revision: number, trialId: string) =>
  invoke<boolean>("pause_benchmark_trial", { id, revision, trialId });
export const saveBenchmarkJobProgress = (id: string, revision: number, result: unknown) =>
  invoke<number>("save_benchmark_job_progress", { id, revision, result });
export const finishBenchmarkJob = <TModel, TResult>(id: string, revision: number, outcome: "paused" | "completed" | "cancelled") =>
  invoke<import("./benchmarkRun").BenchmarkJob<TModel, TResult>>("finish_benchmark_job", { id, revision, outcome });
export const archiveBenchmarkJob = (id: string, revision: number) => invoke<number>("archive_benchmark_job", { id, revision });

export interface ModelTestStats {
  model: string;
  context_size: number;
  prompt: string;
  response: string;
  tool_calls: Array<{
    id: string;
    name: string;
    arguments: unknown;
    raw_text: string | null;
  }>;
  tool_remaining_text: string;
  load_ms: number | null;
  load_reused: boolean;
  ttft_ms: number | null;
  elapsed_ms: number;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  total_tokens: number | null;
  prompt_tokens_per_second: number | null;
  decode_tokens_per_second: number | null;
  end_to_end_tokens_per_second: number | null;
  prefill_ms: number | null;
  decode_ms: number | null;
  gpu_memory_used_mb?: number | null;
  gpu_memory_total_mb?: number | null;
  timings?: import("./types").TokenTimings | null;
  sampling: {
    reasoning_effort?: import("./reasoning").ReasoningEffort | null;
    temperature: number | null;
    top_p: number | null;
    top_k: number | null;
    min_p: number | null;
    presence_penalty: number | null;
    repeat_penalty: number | null;
    seed: number | null;
  };
  runtime: {
    spec_type: string;
    spec_draft_n_max: number;
    launch_args: string[];
    kv_cache_precision?: string;
    cache_type_k?: string | null;
    cache_type_v?: string | null;
    actual_context_size?: number | null;
    backend_version?: string | null;
    warmup_performed?: boolean;
  };
  agent_steps: Array<{
    turn: number;
    tool: string;
    arguments: unknown;
    ok: boolean;
    result: unknown;
  }>;
  agent_success: boolean | null;
  agent_failure: string | null;
  output_limit_reached?: boolean;
  output_retries?: number;
  quality_checks?: import("./benchmarkAdvanced").AdvancedCheck[];
}

export interface BenchmarkRunRequest {
  modelName: string;
  contextSize: number;
  temperature?: number | null;
  topP?: number | null;
  topK?: number | null;
  minP?: number | null;
  presencePenalty?: number | null;
  repeatPenalty?: number | null;
  seed?: number | null;
  specType?: string | null;
  specDraftNMax?: number | null;
  reasoningEffort?: import("./reasoning").ReasoningEffort;
  kvCachePrecision?: import("./types").KvCacheType;
  warmup?: boolean;
  benchmarkJobId?: string;
  benchmarkJobRevision?: number;
  benchmarkTrialId?: string;
  advancedCase?: import("./benchmarkAdvanced").AdvancedBenchmarkId;
}

export type BenchmarkStage =
  | { stage: "loading_model" | "checking_model" | "warming_up" | "evaluating_prompt" | "generating" | "checking_code" }
  | { stage: "retrying_output"; max_tokens: number }
  | { stage: "agent_turn"; turn: number; total_turns: number }
  | { stage: "checking_tool"; turn: number; tool: string };

export const runModelTest = (request: BenchmarkRunRequest & {
  prompt: string;
  maxTokens: number;
  vision?: boolean;
  qualityCheck?: boolean;
}, onProgress?: (stage: BenchmarkStage) => void) =>
  invoke<ModelTestStats>("run_model_test", {
    modelName: request.modelName,
    contextSize: request.contextSize,
    prompt: request.prompt,
    maxTokens: request.maxTokens,
    vision: request.vision ?? false,
    qualityCheck: request.qualityCheck ?? false,
    temperature: request.temperature ?? null,
    topP: request.topP ?? null,
    topK: request.topK ?? null,
    minP: request.minP ?? null,
    presencePenalty: request.presencePenalty ?? null,
    repeatPenalty: request.repeatPenalty ?? null,
    seed: request.seed ?? null,
    specType: request.specType ?? null,
    specDraftNMax: request.specDraftNMax ?? null,
    kvCachePrecision: request.kvCachePrecision ?? "f16",
    warmup: request.warmup ?? true,
    reasoningEffort: request.reasoningEffort ?? null,
    benchmarkJobId: request.benchmarkJobId ?? null,
    benchmarkJobRevision: request.benchmarkJobRevision ?? null,
    benchmarkTrialId: request.benchmarkTrialId ?? null,
    progress: onProgress ? new Channel(onProgress) : null,
    advancedCase: request.advancedCase ?? null,
  });

export const runAgentToolLoop = (request: BenchmarkRunRequest, onProgress?: (stage: BenchmarkStage) => void) =>
  invoke<ModelTestStats>("run_agent_tool_loop", {
    modelName: request.modelName,
    contextSize: request.contextSize,
    temperature: request.temperature ?? null,
    topP: request.topP ?? null,
    topK: request.topK ?? null,
    minP: request.minP ?? null,
    presencePenalty: request.presencePenalty ?? null,
    repeatPenalty: request.repeatPenalty ?? null,
    seed: request.seed ?? null,
    specType: request.specType ?? null,
    specDraftNMax: request.specDraftNMax ?? null,
    kvCachePrecision: request.kvCachePrecision ?? "f16",
    warmup: request.warmup ?? true,
    reasoningEffort: request.reasoningEffort ?? null,
    benchmarkJobId: request.benchmarkJobId ?? null,
    benchmarkJobRevision: request.benchmarkJobRevision ?? null,
    benchmarkTrialId: request.benchmarkTrialId ?? null,
    progress: onProgress ? new Channel(onProgress) : null,
    advancedCase: request.advancedCase ?? null,
  });
