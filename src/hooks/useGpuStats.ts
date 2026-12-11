import { useEffect, useState } from "react";
import type { GpuStats } from "../lib/types";
import * as api from "../lib/tauri";
import { startVisiblePolling } from "../lib/polling";

const POLL_INTERVAL_MS = 5000;

function sameGpuStats(a: GpuStats | null, b: GpuStats | null) {
  if (a === b) return true;
  if (!a || !b) return false;
  return a.name === b.name &&
    a.used_mb === b.used_mb &&
    a.dedicated_mb === b.dedicated_mb &&
    a.free_mb === b.free_mb &&
    a.system_ram_mb === b.system_ram_mb;
}

export function useGpuStats() {
  const [stats, setStats] = useState<GpuStats | null>(null);

  useEffect(() => {
    let cancelled = false;
    // Keep the previous object when nothing changed so App does not re-render.
    const update = (next: GpuStats | null) => {
      if (!cancelled) setStats((current) => (sameGpuStats(current, next) ? current : next));
    };

    // Self-scheduling (no overlapping nvidia-smi calls) and paused while hidden.
    const stop = startVisiblePolling(async () => {
      try {
        update(await api.getGpuStats());
      } catch {
        // nvidia-smi not available — leave stats null
        update(null);
      }
    }, POLL_INTERVAL_MS);
    return () => {
      cancelled = true;
      stop();
    };
  }, []);

  return stats;
}
