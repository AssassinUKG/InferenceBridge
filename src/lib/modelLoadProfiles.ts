export const TESS_QWEN_RECOMMENDED_CONTEXT = 35_000;
export const QWEN38_QUALITY_CONTEXT = 16_384;
export const QWEN38_LONG_CONTEXT = 65_536;

export interface LoadProfileModel {
  filename: string;
  family: string;
  gguf_architecture: string | null;
  context_window: number | null;
  max_context_window: number | null;
  supports_reasoning: boolean;
  supports_tools: boolean;
  supports_parallel_tools?: boolean;
  supports_vision: boolean;
  has_chat_template: boolean;
  hf_repo: string | null;
}

export interface SamplingSettings {
  temperature: number;
  topP: number;
  topK: number;
  minP: number;
  presencePenalty: number;
  repeatPenalty: number;
}

export interface RecommendedLoadPreset {
  id: "general-thinking" | "precise-coding" | "tools-direct" | "agent-stability";
  name: string;
  description: string;
  reasoningMode: "on" | "off";
  contextSize: number;
  sampling: SamplingSettings;
  parallelSlots: number | null;
}

// This profile is deliberately restricted to the locally validated RVN Q4
// build. Other "uncensored" filenames do not imply equivalent weights or
// memory headroom on a 24 GB card.
export function isRvnQwen38UnrestrictedQ4(model: Pick<LoadProfileModel, "filename" | "hf_repo">) {
  return model.filename.toLowerCase() === "rvn-q4_k_m-multilingual-mtp.gguf"
    && (!model.hf_repo || model.hf_repo.toLowerCase() === "0bserverx/qwen3.8-27b-heretic-abliterated-uncensored-gguf");
}

export type ReasoningDepthId = "deep" | "balanced" | "direct" | "agent";

export interface OfficialSettingOption {
  id: ReasoningDepthId;
  label: string;
  description: string;
  presetId: RecommendedLoadPreset["id"];
}

/// User-facing reasoning depth choices backed by the published Tess/Qwen
/// sampler profiles below. "Agent" is kept as an explicit low-variance mode
/// because it is useful for tool-loop benchmarking even though reasoning is off.
export const OFFICIAL_SETTING_OPTIONS: readonly OfficialSettingOption[] = [
  {
    id: "deep",
    label: "Deep",
    description: "Full thinking for broad and multi-step work.",
    presetId: "general-thinking",
  },
  {
    id: "balanced",
    label: "Balanced",
    description: "Focused reasoning for coding and exact work.",
    presetId: "precise-coding",
  },
  {
    id: "direct",
    label: "Direct",
    description: "Fast answers and reliable serial tool calls.",
    presetId: "tools-direct",
  },
  {
    id: "agent",
    label: "Agent",
    description: "Lowest-variance autonomous tool operation.",
    presetId: "agent-stability",
  },
];

const TESS_QWEN_PRESETS: readonly RecommendedLoadPreset[] = [
  {
    id: "general-thinking",
    name: "General Thinking",
    description: "Adaptive reasoning for broad questions and multi-step work.",
    reasoningMode: "on",
    contextSize: TESS_QWEN_RECOMMENDED_CONTEXT,
    sampling: {
      temperature: 1,
      topP: 0.95,
      topK: 20,
      minP: 0,
      presencePenalty: 0,
      repeatPenalty: 1,
    },
    parallelSlots: null,
  },
  {
    id: "precise-coding",
    name: "Precise Coding",
    description: "Lower-variance reasoning for code and exact technical work.",
    reasoningMode: "on",
    contextSize: TESS_QWEN_RECOMMENDED_CONTEXT,
    sampling: {
      temperature: 0.6,
      topP: 0.95,
      topK: 20,
      minP: 0,
      presencePenalty: 0,
      repeatPenalty: 1,
    },
    parallelSlots: null,
  },
  {
    id: "tools-direct",
    name: "Tools / Direct",
    description: "Direct answers and reliable serial tool calls with thinking disabled.",
    reasoningMode: "off",
    contextSize: TESS_QWEN_RECOMMENDED_CONTEXT,
    sampling: {
      temperature: 0.7,
      topP: 0.8,
      topK: 20,
      minP: 0,
      presencePenalty: 1.5,
      repeatPenalty: 1,
    },
    parallelSlots: 1,
  },
  {
    id: "agent-stability",
    name: "Agent Stability",
    description: "Lowest-variance serial tool calls for autonomous workers and readiness tests.",
    reasoningMode: "off",
    contextSize: TESS_QWEN_RECOMMENDED_CONTEXT,
    sampling: {
      temperature: 0.1,
      topP: 0.95,
      topK: 20,
      minP: 0,
      presencePenalty: 0,
      repeatPenalty: 1,
    },
    parallelSlots: 1,
  },
];

export function isTessQwenModel(model: Pick<LoadProfileModel, "filename" | "family" | "gguf_architecture">) {
  const filename = model.filename.toLowerCase();
  const family = model.family.toLowerCase().replace(/[._-]/g, "");
  const architecture = (model.gguf_architecture ?? "").toLowerCase().replace(/[._-]/g, "");

  return (
    filename.includes("tess-4") ||
    filename.includes("tess_4") ||
    filename.includes("qwen3.6") ||
    filename.includes("qwen3_6") ||
    filename.includes("qwen3-6") ||
    filename.includes("qwen3.8") ||
    filename.includes("qwen3_8") ||
    filename.includes("qwen3-8") ||
    family.includes("qwen35") ||
    family.includes("qwen36") ||
    family.includes("qwen38") ||
    architecture.includes("qwen35") ||
    architecture.includes("qwen36") ||
    architecture.includes("qwen38")
  );
}

export function recommendedLoadPresets(model: LoadProfileModel): readonly RecommendedLoadPreset[] {
  if (!isTessQwenModel(model)) return [];
  const advertised = model.max_context_window ?? model.context_window ?? TESS_QWEN_RECOMMENDED_CONTEXT;
  const contextSize = recommendedContextForModel(model, advertised) ?? TESS_QWEN_RECOMMENDED_CONTEXT;
  return TESS_QWEN_PRESETS.map((preset) => ({ ...preset, contextSize }));
}

export function defaultRecommendedLoadPreset(model: LoadProfileModel) {
  const defaultId = isQwen38Model(model) ? "agent-stability" : "tools-direct";
  // Qwen3.8 is the locally validated agent runtime. Older unified Qwen/Tess
  // models retain their existing Direct default instead of inheriting a newer
  // generation's tuning solely because they share an architecture identifier.
  return recommendedLoadPresets(model).find((preset) => preset.id === defaultId) ?? null;
}

export function officialPresetForDepth(model: LoadProfileModel, depth: ReasoningDepthId) {
  const option = OFFICIAL_SETTING_OPTIONS.find((candidate) => candidate.id === depth);
  if (!option) return null;
  return recommendedLoadPresets(model).find((preset) => preset.id === option.presetId) ?? null;
}

export function matchRecommendedLoadPreset(
  model: LoadProfileModel,
  args: readonly string[],
  reasoningMode?: string | null,
) {
  return recommendedLoadPresets(model).find(
    (preset) =>
      (!reasoningMode || reasoningMode === "auto" || preset.reasoningMode === reasoningMode) &&
      samplingArgsMatch(args, preset.sampling),
  ) ?? null;
}

export function speculationTypeIsEnabled(value: string | null | undefined) {
  const normalized = value?.trim().toLowerCase() ?? "";
  return !!normalized && !["disabled", "off", "none"].includes(normalized);
}

export type MtpLoadMode = "off" | "self" | "companion";

export function defaultMtpSettings(supportsMtp: boolean, model?: Pick<LoadProfileModel, "filename" | "hf_repo">) {
  return {
    speculativeEnabled: supportsMtp,
    draftModelPath: "",
    specType: "draft-mtp",
    specDraftNMax: supportsMtp ? (model && isRvnQwen38UnrestrictedQ4(model) ? 3 : 2) : 0,
  } as const;
}

export function mtpLoadMode(
  speculativeEnabled: boolean,
  draftModelPath: string | null | undefined,
): MtpLoadMode {
  if (!speculativeEnabled) return "off";
  return draftModelPath?.trim() ? "companion" : "self";
}

function normalizedModelIdentity(value: string) {
  return value.toLowerCase().replace(/[^a-z0-9]/g, "");
}

export function isQwen38ModelName(value: string) {
  return normalizedModelIdentity(value).includes("qwen38");
}

/**
 * Qwen3.8 conversions normally retain the family name, but the current RVN
 * unrestricted release deliberately uses short `RVN-*` artifact names. Keep
 * those files on the Qwen3.8 agent profile even when they were copied into the
 * scan folder without Hugging Face download metadata.
 */
export function isQwen38Model(model: Pick<LoadProfileModel, "filename" | "hf_repo">) {
  const filename = normalizedModelIdentity(model.filename);
  return (
    isQwen38ModelName(model.filename) ||
    isQwen38ModelName(model.hf_repo ?? "") ||
    filename.startsWith("rvnq")
  );
}

/**
 * Flash-Next is a 125B-total / 6B-active architecture preview. It is part of
 * the Qwen3.8 family, but its much larger weight footprint makes it unsuitable
 * as an automatic 24 GB desktop default.
 */
export function isQwen38FlashNextModel(
  model: Pick<LoadProfileModel, "filename" | "hf_repo">,
) {
  return normalizedModelIdentity(`${model.filename} ${model.hf_repo ?? ""}`).includes("qwen38flashnext");
}

/**
 * Generation gate for automatic model selection. An already-loaded model is
 * still kept by the callers, but whenever IB needs to choose a fresh default,
 * an installed Qwen3.8 must sort ahead of older Qwen generations and unrelated
 * fallback models. Quality/fit scoring then chooses the best Qwen3.8 variant.
 */
export function automaticModelGenerationPriority(
  model: Pick<LoadProfileModel, "filename" | "hf_repo">,
) {
  if (isQwen38FlashNextModel(model)) return 1;
  return isQwen38Model(model) ? 2 : 0;
}

export type ModelPreferenceKind = "aligned-default" | "aligned-fallback" | "unrestricted" | "experimental" | "standard";

export interface ModelPreference {
  kind: ModelPreferenceKind;
  label: string | null;
  detail: string;
  scoreBoost: number;
}

/**
 * Keep the normal default aligned and evidence-backed. Unrestricted variants
 * remain easy to find, but they are alternatives for prompts that need them,
 * not a blanket quality upgrade over the official model.
 */
export function modelPreference(model: Pick<LoadProfileModel, "filename" | "hf_repo">): ModelPreference {
  const identity = normalizedModelIdentity(`${model.filename} ${model.hf_repo ?? ""}`);
  if (!isQwen38Model(model)) {
    return { kind: "standard", label: null, detail: "Standard model", scoreBoost: 0 };
  }
  if (isQwen38FlashNextModel(model)) {
    return {
      kind: "experimental",
      label: "Experimental",
      detail: "125B / 6B-active architecture preview; not a 24 GB automatic default",
      scoreBoost: 10,
    };
  }

  const unrestricted = /(?:uncensored|abliterated|heretic)/.test(identity) || identity.includes("rvnq");
  const unsloth = identity.includes("unsloth");
  const preferredQuant = identity.includes("udq4km");

  if (!unrestricted && (unsloth || preferredQuant)) {
    return {
      kind: "aligned-default",
      label: "Default",
      detail: "Preferred general-purpose Qwen3.8 build (Unsloth UD-Q4_K_M)",
      scoreBoost: preferredQuant ? 140 : 120,
    };
  }
  if (!unrestricted) {
    return {
      kind: "aligned-fallback",
      label: "Standard",
      detail: "Original instruction-tuned Qwen3.8; Unsloth UD-Q4_K_M is the preferred general-purpose build where available",
      scoreBoost: 90,
    };
  }
  return {
    kind: "unrestricted",
    label: "Unrestricted",
    detail: identity.includes("rvnq")
      ? "Preferred unrestricted Qwen3.8 alternative"
      : "Use when an unrestricted response is specifically required",
    scoreBoost: identity.includes("rvnq") ? 60 : 30,
  };
}

function parameterScale(value: string) {
  return value.match(/(?:^|[^\d.])(\d+(?:\.\d+)?)b(?:[^a-z]|$)/i)?.[1] ?? null;
}

function looksLikeMtpCompanion(value: string) {
  const filename = value.split(/[\\/]/).pop()?.toLowerCase() ?? "";
  return /(?:^|[-_.])mtp(?:[-_.]|$)/.test(filename);
}

/**
 * Guard the easy companion-MTP path against the most common bad pairing:
 * attaching a full/random draft model or a different Qwen generation/size.
 * The Rust launch validator repeats this check so API callers cannot bypass it.
 */
export function mtpCompanionValidationError(targetModelName: string, draftPath: string) {
  const draft = draftPath.trim();
  if (!draft) return "Choose a matching MTP companion GGUF.";
  if (!draft.toLowerCase().endsWith(".gguf")) return "The MTP companion must be a GGUF file.";
  if (!looksLikeMtpCompanion(draft)) {
    return "Choose an MTP-only companion GGUF, not another full chat model.";
  }

  if (isQwen38ModelName(targetModelName)) {
    const draftName = draft.split(/[\\/]/).pop() ?? draft;
    if (!isQwen38ModelName(draftName)) {
      return "Qwen3.8 requires a Qwen3.8 MTP companion from the same model release.";
    }
    const targetScale = parameterScale(targetModelName);
    const draftScale = parameterScale(draftName);
    if (targetScale && draftScale !== targetScale) {
      return `This target is ${targetScale}B; choose the matching Qwen3.8 ${targetScale}B MTP companion.`;
    }
  }

  return null;
}

export function recommendedContextForModel(model: LoadProfileModel, advertisedContext: number) {
  if (!isTessQwenModel(model)) return null;
  if (isQwen38Model(model)) {
    const identity = normalizedModelIdentity(`${model.filename} ${model.hf_repo ?? ""}`);
    if (identity.includes("27b") && identity.includes("iq4xs")) {
      return Math.min(QWEN38_LONG_CONTEXT, advertisedContext);
    }
    if (identity.includes("27b") && (identity.includes("q5km") || identity.includes("q5kp"))) {
      return Math.min(QWEN38_QUALITY_CONTEXT, advertisedContext);
    }
  }
  return Math.min(TESS_QWEN_RECOMMENDED_CONTEXT, advertisedContext);
}

function formatNumber(value: number) {
  return Number.isInteger(value)
    ? value.toString()
    : value.toFixed(3).replace(/0+$/, "").replace(/\.$/, "");
}

const SAMPLING_VALUE_FLAGS = new Set([
  "--temp",
  "--temperature",
  "--top-p",
  "--top-k",
  "--min-p",
  "--presence-penalty",
  "--repeat-penalty",
]);

export function samplingArgs(settings: SamplingSettings) {
  return [
    "--temp",
    formatNumber(settings.temperature),
    "--top-p",
    formatNumber(settings.topP),
    "--top-k",
    formatNumber(settings.topK),
    "--min-p",
    formatNumber(settings.minP),
    "--presence-penalty",
    formatNumber(settings.presencePenalty),
    "--repeat-penalty",
    formatNumber(settings.repeatPenalty),
  ];
}

export function replaceSamplingArgs(args: readonly string[], settings: SamplingSettings) {
  const preserved: string[] = [];
  for (let index = 0; index < args.length; index += 1) {
    const arg = args[index];
    const flag = arg.split("=", 1)[0];
    if (SAMPLING_VALUE_FLAGS.has(flag)) {
      if (!arg.includes("=") && index + 1 < args.length) index += 1;
      continue;
    }
    preserved.push(arg);
  }
  return [...preserved, ...samplingArgs(settings)];
}

function samplingValue(args: readonly string[], wantedFlag: string) {
  for (let index = 0; index < args.length; index += 1) {
    const arg = args[index];
    const [flag, inlineValue] = arg.split("=", 2);
    if (flag !== wantedFlag && !(wantedFlag === "--temp" && flag === "--temperature")) continue;
    const raw = inlineValue ?? args[index + 1];
    const value = Number(raw);
    return Number.isFinite(value) ? value : null;
  }
  return null;
}

export function readSamplingSettings(args: readonly string[]) {
  return {
    temperature: samplingValue(args, "--temp"),
    topP: samplingValue(args, "--top-p"),
    topK: samplingValue(args, "--top-k"),
    minP: samplingValue(args, "--min-p"),
    presencePenalty: samplingValue(args, "--presence-penalty"),
    repeatPenalty: samplingValue(args, "--repeat-penalty"),
  };
}

export function samplingArgsMatch(args: readonly string[], settings: SamplingSettings) {
  const expected: [string, number][] = [
    ["--temp", settings.temperature],
    ["--top-p", settings.topP],
    ["--top-k", settings.topK],
    ["--min-p", settings.minP],
    ["--presence-penalty", settings.presencePenalty],
    ["--repeat-penalty", settings.repeatPenalty],
  ];
  return expected.every(([flag, value]) => samplingValue(args, flag) === value);
}

const STALE_THINKING_KEYS = new Set([
  "enable_thinking",
  "enableThinking",
  "reasoning",
  "thinking",
]);

export function stripStaleThinkingKwargs(value: string) {
  const trimmed = value.trim();
  if (!trimmed) return { value: "", removed: false };

  try {
    const parsed = JSON.parse(trimmed) as unknown;
    if (!parsed || Array.isArray(parsed) || typeof parsed !== "object") {
      return { value, removed: false };
    }

    const entries = Object.entries(parsed as Record<string, unknown>);
    const filtered = entries.filter(([key]) => !STALE_THINKING_KEYS.has(key));
    if (filtered.length === entries.length) return { value, removed: false };
    return {
      value: filtered.length > 0 ? JSON.stringify(Object.fromEntries(filtered)) : "",
      removed: true,
    };
  } catch {
    return { value, removed: false };
  }
}

export interface PromptRenderingSelection {
  templateMode: string;
  templateName: string;
  customTemplatePath: string;
  useJinja: boolean;
}

export function describePromptRendering(model: LoadProfileModel, selection: PromptRenderingSelection) {
  if (selection.templateMode === "custom") {
    return {
      label: "Custom Jinja file",
      source: selection.customTemplatePath.trim() || "No file selected",
      effective: !!selection.customTemplatePath.trim(),
    };
  }

  if (selection.templateMode === "repo") {
    return {
      label: "Hugging Face repo Jinja",
      source: model.hf_repo ? `${model.hf_repo}/chat_template.jinja` : "Repo metadata unavailable",
      effective: !!model.hf_repo,
    };
  }

  if (selection.templateName.trim()) {
    return {
      label: "Named llama.cpp template",
      source: `builtin:${selection.templateName.trim()}`,
      effective: true,
    };
  }

  if (selection.useJinja && model.has_chat_template) {
    return {
      label: "Embedded GGUF Jinja",
      source: "gguf:embedded-jinja",
      effective: true,
    };
  }

  return {
    label: "llama.cpp fallback",
    source: selection.useJinja ? "No embedded template detected" : "Jinja disabled",
    effective: false,
  };
}
