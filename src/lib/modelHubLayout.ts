export const HUB_LIST_MIN_WIDTH = 320;
export const HUB_DETAIL_MIN_WIDTH = 520;
export const HUB_SEPARATOR_WIDTH = 8;

const DEFAULT_LIST_FRACTION = 0.36;

/**
 * A deliberately small structural type so the recommendation remains useful
 * for API results without depending on download or installation state.
 */
export interface QuantCandidate {
  quant: string;
  filename?: string | null;
  size_bytes?: number | null;
  size_gb?: number | null;
}

export interface QuantFitAssessment {
  label: string;
  detail: string;
  tone: "good" | "warn" | "risk" | "neutral";
}

export interface HubRecommendationCandidate {
  id: string;
  name?: string | null;
  author?: string | null;
  downloads?: number | null;
  likes?: number | null;
  tags?: readonly string[];
  pipeline_tag?: string | null;
  quants: readonly QuantCandidate[];
}

/** Draft/speculative GGUFs are companions, not standalone chat models. */
export function isAuxiliaryQuant(candidate: QuantCandidate) {
  const filename = candidate.filename?.toLowerCase() ?? "";
  return /(?:^|[\/_-])(?:dflash\d*|draft(?:er)?|eagle\d*)(?:[\/_\.-]|$)/.test(filename);
}

const BALANCED_QUANT_PREFERENCE = [
  "Q4_K_M",
  "Q4_K",
  "Q4_K_XL",
  "Q5_K_M",
  "Q5_K_S",
  "Q6_K",
  "Q4_K_S",
  "Q8_0",
  "Q4_0",
  "IQ4_XS",
  "Q3_K_M",
  "Q3_K_S",
  "Q2_K",
  "F16",
  "BF16",
] as const;

function usableContainerWidth(containerWidth: number) {
  return Number.isFinite(containerWidth) ? Math.max(0, containerWidth) : 0;
}

function maximumListWidth(containerWidth: number) {
  return Math.max(
    HUB_LIST_MIN_WIDTH,
    usableContainerWidth(containerWidth) - HUB_DETAIL_MIN_WIDTH - HUB_SEPARATOR_WIDTH,
  );
}

/** Return the LM Studio-style initial split, while preserving both panel minima. */
export function defaultHubListWidth(containerWidth: number) {
  const requestedWidth = Math.round(usableContainerWidth(containerWidth) * DEFAULT_LIST_FRACTION);
  return clampHubListWidth(containerWidth, requestedWidth);
}

/** Keep the list within the space left after reserving the detail panel. */
export function clampHubListWidth(containerWidth: number, requestedWidth: number) {
  const fallbackWidth = Math.round(usableContainerWidth(containerWidth) * DEFAULT_LIST_FRACTION);
  const width = Number.isFinite(requestedWidth) ? requestedWidth : fallbackWidth;
  return Math.min(maximumListWidth(containerWidth), Math.max(HUB_LIST_MIN_WIDTH, width));
}

/** Apply a pointer drag delta to the width captured at drag start. */
export function resizeHubListWidth(startWidth: number, deltaX: number, containerWidth: number) {
  const safeStart = Number.isFinite(startWidth) ? startWidth : defaultHubListWidth(containerWidth);
  const safeDelta = Number.isFinite(deltaX) ? deltaX : 0;
  return clampHubListWidth(containerWidth, safeStart + safeDelta);
}

/**
 * Keyboard support for the split separator. Arrow keys resize one step, while
 * Home and End move to the smallest and largest valid list widths.
 */
export function adjustHubListWidthByKeyboard(
  currentWidth: number,
  key: string,
  containerWidth: number,
  step = 24,
) {
  const safeStep = Number.isFinite(step) ? Math.abs(step) : 24;
  const current = clampHubListWidth(containerWidth, currentWidth);

  switch (key) {
    case "ArrowLeft":
      return clampHubListWidth(containerWidth, current - safeStep);
    case "ArrowRight":
      return clampHubListWidth(containerWidth, current + safeStep);
    case "Home":
      return HUB_LIST_MIN_WIDTH;
    case "End":
      return maximumListWidth(containerWidth);
    default:
      return current;
  }
}

function normalizedQuant(value: string) {
  return value.trim().toUpperCase().replace(/-/g, "_").replace(/^UD_?/, "");
}

export function quantCandidateBytes(candidate: QuantCandidate) {
  if (candidate.size_bytes && candidate.size_bytes > 0) return candidate.size_bytes;
  if (candidate.size_gb && candidate.size_gb > 0) return Math.round(candidate.size_gb * 1_073_741_824);
  return 0;
}

/** Short, plain-English quality guidance for a GGUF quantization name. */
export function quantQualityLabel(candidate: QuantCandidate) {
  if (isAuxiliaryQuant(candidate)) return "Speculative draft companion";
  const quant = normalizedQuant(candidate.quant);
  if (/^(?:BF16|F16|F32)$/.test(quant)) return "Maximum fidelity";
  if (/^Q8/.test(quant)) return "Highest quantized quality";
  if (/^(?:Q6|Q5)/.test(quant)) return "High quality";
  if (/^(?:Q4|IQ4)/.test(quant)) return "Balanced quality and size";
  if (/^(?:Q3|IQ3)/.test(quant)) return "Compact";
  if (/^(?:Q2|IQ2|IQ1)/.test(quant)) return "Minimum memory";
  return "Custom format";
}

/**
 * Estimate fit using weight size only. The UI explicitly notes that context and
 * KV cache still need headroom, so this is guidance rather than a load promise.
 */
export function assessQuantFit(
  candidate: QuantCandidate,
  dedicatedVramMb?: number | null,
  systemRamMb?: number | null,
): QuantFitAssessment {
  const bytes = quantCandidateBytes(candidate);
  if (bytes <= 0 || !dedicatedVramMb || dedicatedVramMb <= 0) {
    return { label: "Fit unknown", detail: "File or GPU size is unavailable", tone: "neutral" };
  }

  const ratio = bytes / (dedicatedVramMb * 1_048_576);
  if (ratio <= 0.6) return { label: "Comfortable GPU fit", detail: "Plenty of VRAM remains for context and KV cache", tone: "good" };
  if (ratio <= 0.78) return { label: "Good GPU fit", detail: "Leaves useful VRAM headroom for context", tone: "good" };
  if (ratio <= 0.9) return { label: "Tight at large context", detail: "Weights fit, but context and KV cache may need tuning", tone: "warn" };
  if (ratio <= 1) return { label: "Very tight GPU fit", detail: "Expect a smaller context or partial CPU offload", tone: "warn" };
  if (systemRamMb && systemRamMb > 0) {
    // Reserve 20% of host RAM for Windows, llama.cpp buffers and KV cache. A
    // preset must not claim fit merely because weight bytes are smaller than
    // the raw sum printed on the hardware box.
    const usableCombinedBytes = (dedicatedVramMb + systemRamMb * 0.8) * 1_048_576;
    if (bytes > usableCombinedBytes) {
      return { label: "Does not fit this PC", detail: "Weights exceed usable VRAM plus RAM before context and runtime overhead", tone: "risk" };
    }
    return { label: "Heavy CPU/RAM offload", detail: "Load may work, but most weights spill to system RAM and generation will be much slower", tone: "risk" };
  }
  return { label: "RAM spill likely", detail: "Weights exceed dedicated VRAM before context overhead", tone: "risk" };
}

export function localLoadPresetEligible(
  candidate: QuantCandidate,
  dedicatedVramMb?: number | null,
  systemRamMb?: number | null,
) {
  if (!dedicatedVramMb || !systemRamMb || quantCandidateBytes(candidate) <= 0) return false;
  return assessQuantFit(candidate, dedicatedVramMb, systemRamMb).tone !== "risk";
}

export function isSmallQuant(candidate: QuantCandidate, limitBytes = 4 * 1_073_741_824) {
  if (isAuxiliaryQuant(candidate)) return false;
  const bytes = quantCandidateBytes(candidate);
  return bytes > 0 && bytes <= limitBytes;
}

/** Rank established, useful and locally runnable Hub results above fresh noise. */
export function modelHubRecommendationScore(model: HubRecommendationCandidate, dedicatedVramMb?: number | null) {
  const identity = `${model.id} ${model.name ?? ""} ${model.author ?? ""}`.toLowerCase();
  const tags = (model.tags ?? []).map((tag) => tag.toLowerCase());
  const quant = chooseRecommendedQuant(model.quants, dedicatedVramMb);
  let score = Math.log10(Math.max(0, model.downloads ?? 0) + 1) * 28;
  score += Math.log10(Math.max(0, model.likes ?? 0) + 1) * 34;

  if (identity.includes("unsloth/")) score += 45;
  if (identity.includes("qwen3.8") || identity.includes("qwen38")) score += 35;
  if (/qwen3[._-]?8.*flash.*next/.test(identity) && dedicatedVramMb && dedicatedVramMb <= 32 * 1024) {
    // Flash-Next is 125B total. Its 6B active footprint improves compute cost,
    // not the amount of weights a 24/32 GB desktop GPU must hold or offload.
    score -= 90;
  }
  if (tags.some((tag) => ["conversational", "text-generation", "agent", "agentic", "agentic-coding"].includes(tag))) score += 20;
  if (tags.some((tag) => ["tool-use", "tools", "function-calling"].includes(tag))) score += 12;
  if (model.pipeline_tag === "text-generation" || model.pipeline_tag === "conversational") score += 15;
  if (/(?:bootstrap|random|ternary|embedding)/.test(identity)) score -= 30;
  if (tags.includes("vllm") || tags.includes("runpod")) score -= 12;

  if (!quant) return score - 60;
  const fit = assessQuantFit(quant, dedicatedVramMb);
  if (fit.tone === "good") score += 38;
  else if (fit.tone === "warn") score += 10;
  else if (fit.tone === "risk") score -= 55;
  else score -= 8;
  if (quantQualityLabel(quant) === "Balanced quality and size") score += 18;
  return score;
}

/**
 * Choose a predictable balanced quant from the files a repository actually
 * offers. Installation state is intentionally absent: installing a file must
 * not silently change which quant is labelled as recommended.
 */
export function chooseRecommendedQuant<T extends QuantCandidate>(quants: readonly T[], dedicatedVramMb?: number | null): T | null {
  const mainModels = quants.filter((candidate) => !isAuxiliaryQuant(candidate));
  const candidates = mainModels.length ? mainModels : quants;
  for (const preferred of BALANCED_QUANT_PREFERENCE) {
    const match = candidates.find((candidate) => normalizedQuant(candidate.quant) === preferred);
    if (match) return match;
  }

  // Repositories with custom mixed-precision names do not expose a standard
  // quant rank. On a known GPU, prefer the largest build that leaves at least
  // useful context headroom; otherwise retain the conservative file order.
  if (dedicatedVramMb && dedicatedVramMb > 0) {
    const comfortable = candidates
      .filter((candidate) => assessQuantFit(candidate, dedicatedVramMb).tone === "good")
      .sort((left, right) => quantCandidateBytes(right) - quantCandidateBytes(left));
    if (comfortable.length) return comfortable[0];
  }

  return candidates[0] ?? null;
}
