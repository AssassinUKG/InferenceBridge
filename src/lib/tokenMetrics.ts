import type { TokenTimings } from "./types";

export function positiveMetric(value: number | null | undefined): number | null {
  return value != null && Number.isFinite(value) && value > 0 ? value : null;
}

export function tokenTimingDetails(timings: TokenTimings | null | undefined) {
  const generated = positiveMetric(timings?.draft_n);
  const accepted = timings?.draft_n_accepted;
  return {
    millisecondsPerToken: positiveMetric(timings?.predicted_per_second) == null
      ? null : 1000 / timings!.predicted_per_second!,
    draftAcceptance: generated != null && accepted != null && Number.isFinite(accepted) && accepted >= 0 && accepted <= generated
      ? accepted / generated : null,
  };
}
