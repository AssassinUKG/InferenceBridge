export const REASONING_EFFORTS = ["none", "low", "medium", "high", "xhigh"] as const;
export type ReasoningEffort = typeof REASONING_EFFORTS[number];

export function isReasoningEffort(value: unknown): value is ReasoningEffort {
  return REASONING_EFFORTS.includes(value as ReasoningEffort);
}

export function supportedEfforts(selected: readonly ReasoningEffort[], model: {
  supports_reasoning?: boolean;
  reasoning_effort_levels?: readonly string[];
}): ReasoningEffort[] {
  if (model.reasoning_effort_levels) return selected.filter(level => model.reasoning_effort_levels!.includes(level));
  // Unknown templates are verified after loading; non-reasoning models need one baseline.
  return model.supports_reasoning ? [...new Set(selected)] : ["none"];
}

export function effortLabel(effort?: string) {
  return effort ? `Reasoning ${effort}` : "Inherited reasoning";
}
