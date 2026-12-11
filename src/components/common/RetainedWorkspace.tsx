import { useEffect, useState, type ReactNode } from "react";

/** Load on first visit, then keep task state alive while its workspace is hidden. */
export function RetainedWorkspace({ active, children }: { active: boolean; children: ReactNode }) {
  const [visited, setVisited] = useState(active);
  useEffect(() => {
    if (active) setVisited(true);
  }, [active]);
  return active || visited ? children : null;
}
