import type { LoadModelOptions, ModelTestStats } from "./tauri";
import type { KvCacheType } from "./types";

export interface BenchmarkLaunch {
  modelName: string;
  profileName: string;
  options: LoadModelOptions;
}

export interface SavedModelConfig {
  name: string;
  contextSize: number;
  fitMode: string;
  useJinja: boolean;
  reasoningMode: string;
  templateMode: string;
  chatTemplateKwargsJson: string;
  extraArgs: string;
  runtime?: LoadModelOptions;
}

const caches: readonly string[] = ["f16", "bf16", "f8_e4m3", "q8_0", "q4_0"];
function cache(value?: string | null): KvCacheType | undefined {
  return value && caches.includes(value) ? value as KvCacheType : undefined;
}

function flagValue(args: readonly string[], flag: string) {
  const value = args.find(arg => arg.startsWith(`${flag}=`));
  if (value) return value.slice(flag.length + 1);
  const index = args.indexOf(flag);
  return index < 0 ? undefined : args[index + 1];
}

function numericFlag(args: readonly string[], flag: string) {
  const value = Number(flagValue(args, flag));
  return Number.isFinite(value) ? value : undefined;
}

export function launchOptionsFromBenchmark(stats: ModelTestStats, requestedContext: number): LoadModelOptions | null {
  const runtime = stats.runtime;
  const args = runtime?.launch_args;
  if (!args?.length || !runtime.spec_type && runtime.spec_draft_n_max > 0) return null;
  const k = cache(runtime.cache_type_k ?? flagValue(args, "--cache-type-k"));
  const v = cache(runtime.cache_type_v ?? flagValue(args, "--cache-type-v"));
  if (!k || !v) return null;

  const sampling = stats.sampling;
  const samplingFlags = [
    ["--temp", sampling?.temperature], ["--top-p", sampling?.top_p], ["--top-k", sampling?.top_k],
    ["--min-p", sampling?.min_p], ["--presence-penalty", sampling?.presence_penalty],
    ["--repeat-penalty", sampling?.repeat_penalty], ["--seed", sampling?.seed],
  ] as const;
  const extraArgs = samplingFlags.flatMap(([flag, value]) => value == null ? [] : [flag, String(value)]);
  // Restore model flags explicitly. Generated --port, --host and --model values belong to the old process.
  for (const flag of ["--reasoning-budget", "--reasoning-budget-message", "--lazy-mode", "-ot", "--override-tensor", "--lora", "--lora-scaled"]) {
    for (let i = 0; i < args.length; i++) {
      if (args[i] === flag && args[i + 1] && !args[i + 1].startsWith("--")) extraArgs.push(flag, args[++i]);
      else if (args[i].startsWith(`${flag}=`)) extraArgs.push(args[i]);
    }
  }
  const flash = flagValue(args, "--flash-attn");
  const loadMode = flagValue(args, "--load-mode");
  const customTemplatePath = flagValue(args, "--chat-template-file");
  const templateName = flagValue(args, "--chat-template");
  const draftModelPath = flagValue(args, "--model-draft");
  return {
    contextSize: numericFlag(args, "--ctx-size") ?? requestedContext,
    fitMode: flagValue(args, "--fit") ?? "off",
    kvCachePrecision: k === v ? k : "custom", kvCacheTypeK: k, kvCacheTypeV: v,
    specType: runtime.spec_type || "off", specDraftNMax: runtime.spec_draft_n_max,
    draftModelPath: draftModelPath ?? "",
    draftMaxTokens: numericFlag(args, "--draft-max"),
    draftMinTokens: numericFlag(args, "--draft-min"),
    draftPMin: numericFlag(args, "--draft-p-min"),
    reasoningMode: flagValue(args, "--reasoning"),
    reasoningEffort: sampling?.reasoning_effort ?? "",
    reasoningPreserve: args.includes("--reasoning-preserve"),
    gpuLayers: numericFlag(args, "--n-gpu-layers"),
    parallelSlots: numericFlag(args, "--parallel"),
    threads: numericFlag(args, "--threads"),
    threadsBatch: numericFlag(args, "--threads-batch"),
    batchSize: numericFlag(args, "--batch-size"),
    ubatchSize: numericFlag(args, "--ubatch-size"),
    mainGpu: numericFlag(args, "--main-gpu"),
    cacheRamMb: numericFlag(args, "--cache-ram"),
    ctxcp: numericFlag(args, "--ctxcp"),
    flashAttn: flash === undefined ? undefined : flash !== "off",
    useMmap: loadMode === undefined ? !args.includes("--no-mmap") : loadMode.startsWith("mmap"),
    useMlock: args.includes("--mlock") || loadMode?.includes("mlock") === true,
    contBatching: args.includes("--cont-batching"),
    kvUnified: args.includes("--kv-unified"),
    noWarmup: args.includes("--no-warmup"),
    ctxShift: args.includes("--context-shift") ? true : args.includes("--no-context-shift") ? false : undefined,
    attachMmproj: args.includes("--mmproj") || args.some(arg => arg.startsWith("--mmproj=")),
    useJinja: args.includes("--jinja"),
    templateMode: customTemplatePath ? "custom" : "builtin",
    customTemplatePath, templateName,
    chatTemplateKwargsJson: flagValue(args, "--chat-template-kwargs"),
    extraArgs,
  };
}

export function formatProfileArgs(args: readonly string[]) {
  return args.map(value => /[\s,"'\\]/.test(value) ? JSON.stringify(value) : value).join(" ");
}

export function namedConfigFromBenchmark({ profileName, options }: BenchmarkLaunch): SavedModelConfig {
  return {
    name: profileName,
    contextSize: options.contextSize ?? 0,
    fitMode: options.fitMode ?? "off",
    useJinja: options.useJinja ?? true,
    reasoningMode: options.reasoningMode ?? "auto",
    templateMode: options.templateMode ?? "builtin",
    chatTemplateKwargsJson: options.chatTemplateKwargsJson ?? "",
    extraArgs: formatProfileArgs(options.extraArgs ?? []),
    runtime: options,
  };
}

