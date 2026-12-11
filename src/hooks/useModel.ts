import { useState, useCallback, useEffect } from "react";
import { listen } from "@tauri-apps/api/event";
import type { ApiServerAction, LastUsedModelInfo, ModelInfo, ProcessStatusInfo, LoadProgress } from "../lib/types";
import * as api from "../lib/tauri";
import { startVisiblePolling } from "../lib/polling";
import type { LoadModelOptions } from "../lib/tauri";

const STATUS_POLL_MS = 5000;

interface ModelState {
  models: ModelInfo[];
  processStatus: ProcessStatusInfo | null;
  lastUsedModel: LastUsedModelInfo | null;
  isLoading: boolean;
  loadProgress: LoadProgress | null;
  apiAction: ApiServerAction;
  error: string | null;
}

function deriveLoadProgress(status: ProcessStatusInfo | null): LoadProgress | null {
  const transition = status?.model_load_progress ?? null;
  if (!transition) {
    return null;
  }
  if (!transition.done || transition.error) {
    return transition;
  }
  return null;
}

function deriveIsLoading(status: ProcessStatusInfo | null) {
  const transition = deriveLoadProgress(status);
  return (
    !!transition ||
    ["Starting", "Stopping"].includes(status?.state ?? "Idle") ||
    ["Loading", "Swapping", "Unloading"].includes(
      status?.model_load_state ?? "Idle"
    )
  );
}

function sameProcessStatus(
  a: ProcessStatusInfo | null,
  b: ProcessStatusInfo | null
) {
  if (a === b) {
    return true;
  }

  if (!a || !b) {
    return false;
  }

  const latestA = a.live_streams.length > 0 ? a.live_streams[a.live_streams.length - 1] : null;
  const latestB = b.live_streams.length > 0 ? b.live_streams[b.live_streams.length - 1] : null;

  return (
    a.state === b.state &&
    a.model === b.model &&
    a.previous_model === b.previous_model &&
    a.model_load_state === b.model_load_state &&
    a.model_load_progress?.stage === b.model_load_progress?.stage &&
    a.model_load_progress?.message === b.model_load_progress?.message &&
    a.model_load_progress?.progress === b.model_load_progress?.progress &&
    a.model_load_progress?.done === b.model_load_progress?.done &&
    a.model_load_progress?.error === b.model_load_progress?.error &&
    a.active_generation?.id === b.active_generation?.id &&
    a.active_generation?.status === b.active_generation?.status &&
    a.last_generation_metrics?.finished_at === b.last_generation_metrics?.finished_at &&
    a.last_generation_metrics?.decode_tokens_per_second ===
      b.last_generation_metrics?.decode_tokens_per_second &&
    a.live_stream?.request_id === b.live_stream?.request_id &&
    a.live_stream?.status === b.live_stream?.status &&
    a.live_stream?.raw_output.length === b.live_stream?.raw_output.length &&
    a.live_stream?.events.length === b.live_stream?.events.length &&
    a.live_streams.length === b.live_streams.length &&
    (latestA?.request_id ?? null) === (latestB?.request_id ?? null) &&
    (latestA?.status ?? null) === (latestB?.status ?? null) &&
    (latestA?.raw_output.length ?? 0) === (latestB?.raw_output.length ?? 0) &&
    (latestA?.events.length ?? 0) === (latestB?.events.length ?? 0) &&
    a.crash_count === b.crash_count &&
    a.server_version === b.server_version &&
    a.server_path === b.server_path &&
    a.backend === b.backend &&
    a.api_state === b.api_state &&
    a.api_error === b.api_error &&
    a.api_url === b.api_url &&
    a.api_reachable === b.api_reachable &&
    a.api_port_owner?.pid === b.api_port_owner?.pid &&
    a.api_port_owner?.killable === b.api_port_owner?.killable &&
    a.last_launch_preview?.context_size === b.last_launch_preview?.context_size &&
    a.last_launch_preview?.model_path === b.last_launch_preview?.model_path &&
    a.last_launch_preview?.mmproj_path === b.last_launch_preview?.mmproj_path &&
    a.last_launch_preview?.reasoning_mode === b.last_launch_preview?.reasoning_mode &&
    a.last_launch_preview?.reasoning_effort === b.last_launch_preview?.reasoning_effort &&
    JSON.stringify(a.last_launch_preview?.reasoning_effort_levels) === JSON.stringify(b.last_launch_preview?.reasoning_effort_levels)
  );
}

export function useModel() {
  const [state, setState] = useState<ModelState>({
    models: [],
    processStatus: null,
    lastUsedModel: null,
    isLoading: false,
    loadProgress: null,
    apiAction: null,
    error: null,
  });

  const refresh = useCallback(async () => {
    try {
      const [models, status, lastUsedModel] = await Promise.all([
        api.listModels(),
        api.getProcessStatus(),
        api.getLastUsedModel(),
      ]);
      const transition = deriveLoadProgress(status);
      setState((s) => ({
        ...s,
        models,
        processStatus: status,
        lastUsedModel,
        isLoading: deriveIsLoading(status),
        loadProgress: transition,
        error: transition?.error ?? null,
      }));
    } catch (err) {
      setState((s) => ({ ...s, error: String(err) }));
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  // Listen for model load progress events from Rust
  useEffect(() => {
    let doneTimer: ReturnType<typeof setTimeout> | undefined;
    const unlisten = listen<LoadProgress>("model-load-progress", (event) => {
      const p = event.payload;
      setState((s) => ({
        ...s,
        loadProgress: p,
        error: p.error ?? s.error,
      }));
      // When loading is done, refresh model list and status
        if (p.done && !p.error) {
          if (doneTimer !== undefined) clearTimeout(doneTimer);
          doneTimer = setTimeout(() => {
            doneTimer = undefined;
            refresh();
            setState((s) => ({ ...s, isLoading: false, loadProgress: null }));
          }, 100);
        }
      if (p.done && p.error) {
        setState((s) => ({ ...s, isLoading: false }));
      }
    });
    return () => {
      if (doneTimer !== undefined) clearTimeout(doneTimer);
      unlisten.then((fn) => fn());
    };
  }, [refresh]);

  // Slow background poll so API-driven loads still appear if an event is missed.
  // Load/API events trigger immediate refreshes; keep this cadence gentle because
  // get_process_status may probe the backend and inspect port owners.
  // Self-scheduling (a slow get_process_status never overlaps the next poll)
  // and paused while the window is hidden; refreshes immediately on return.
  useEffect(() => {
    return startVisiblePolling(async () => {
      try {
        const status = await api.getProcessStatus();
        setState((s) =>
          sameProcessStatus(s.processStatus, status)
            ? s
            : {
                ...s,
                processStatus: status,
                isLoading: deriveIsLoading(status),
                loadProgress: deriveLoadProgress(status),
                error: status.model_load_progress?.error ?? s.error,
              }
        );
      } catch {
        // ignore polling errors
      }
    }, STATUS_POLL_MS, { immediate: false });
  }, []);

  // Listen for instant API server state notifications (no poll delay).
  useEffect(() => {
    const unlisten = listen<{ state: string; error: string | null }>(
      "api-server-state-changed",
      () => {
        // Re-read full process status so the GUI reflects the new state immediately.
        refresh();
      }
    );
    return () => {
      unlisten.then((fn) => fn());
    };
  }, [refresh]);

  // Listen for llama-server process state changes (Starting/Running/Stopping/
  // Error) pushed from Rust, so status reflects start/stop/crash instantly
  // instead of waiting for the background poll.
  useEffect(() => {
    const unlisten = listen<string>("process-state-changed", () => {
      refresh();
    });
    return () => {
      unlisten.then((fn) => fn());
    };
  }, [refresh]);

  const scanModels = useCallback(async () => {
    setState((s) => ({ ...s, isLoading: true, error: null }));
    try {
      const count = await api.scanModels();
      const models = await api.listModels();
      setState((s) => ({ ...s, models, isLoading: false, error: null }));
      return count;
    } catch (err) {
      setState((s) => ({ ...s, isLoading: false, error: String(err) }));
    }
  }, []);

  const loadModel = useCallback(
    async (modelName: string, options?: LoadModelOptions) => {
      setState((s) => ({
        ...s,
        isLoading: true,
        error: null,
        loadProgress: {
          stage: "resolving",
          message: "Starting...",
          progress: 0,
          done: false,
          error: null,
        },
      }));
      try {
        const result = await api.swapModel(modelName, options);
        await refresh();
        setState((s) => ({ ...s, isLoading: false, loadProgress: null }));
        return result;
      } catch (err) {
        setState((s) => ({
          ...s,
          isLoading: false,
          error: String(err),
          loadProgress: {
            stage: "error",
            message: String(err),
            progress: 0,
            done: true,
            error: String(err),
          },
        }));
      }
    },
    [refresh]
  );

  const unloadModel = useCallback(async () => {
    setState((s) => ({ ...s, isLoading: true }));
    try {
      await api.unloadModel();
      await refresh();
      setState((s) => ({ ...s, isLoading: false, loadProgress: null }));
    } catch (err) {
      setState((s) => ({ ...s, isLoading: false, error: String(err) }));
    }
  }, [refresh]);

  const setReasoningMode = useCallback(
    async (reasoningMode: "on" | "off") => {
      setState((s) => ({
        ...s,
        isLoading: true,
        error: null,
        loadProgress: {
          stage: "reasoning",
          message: `Reloading with reasoning ${reasoningMode}...`,
          progress: 0,
          done: false,
          error: null,
        },
      }));
      try {
        const result = await api.setActiveModelReasoning(reasoningMode);
        await refresh();
        setState((s) => ({ ...s, isLoading: false, loadProgress: null, error: null }));
        return result;
      } catch (err) {
        const message = String(err);
        setState((s) => ({
          ...s,
          isLoading: false,
          error: message,
          loadProgress: {
            stage: "error",
            message,
            progress: 0,
            done: true,
            error: message,
          },
        }));
        throw err;
      }
    },
    [refresh]
  );

  const loadLastUsedModel = useCallback(async () => {
    setState((s) => ({ ...s, isLoading: true, error: null }));
    try {
      const result = await api.loadLastUsedModel();
      await refresh();
      setState((s) => ({ ...s, isLoading: false, loadProgress: null }));
      return result;
    } catch (err) {
      setState((s) => ({ ...s, isLoading: false, error: String(err) }));
      return null;
    }
  }, [refresh]);

  const swapModel = useCallback(
    async (modelName?: string, options?: LoadModelOptions) => {
      setState((s) => ({
        ...s,
        isLoading: true,
        error: null,
        loadProgress: {
          stage: "resolving",
          message: modelName ? `Swapping to ${modelName}...` : "Swapping back...",
          progress: 0,
          done: false,
          error: null,
        },
      }));
      try {
        const result = await api.swapModel(modelName, options);
        await refresh();
        setState((s) => ({ ...s, isLoading: false, loadProgress: null }));
        return result;
      } catch (err) {
        setState((s) => ({
          ...s,
          isLoading: false,
          error: String(err),
          loadProgress: {
            stage: "error",
            message: String(err),
            progress: 0,
            done: true,
            error: String(err),
          },
        }));
      }
    },
    [refresh]
  );

  const setApiServerRunning = useCallback(
    async (running: boolean) => {
      const apiAction: ApiServerAction = running ? "starting" : "stopping";
      setState((s) => ({
        ...s,
        apiAction,
        error: null,
        processStatus: s.processStatus
          ? {
              ...s.processStatus,
              api_state: running ? "Starting" : "Stopping",
              api_error: null,
              api_reachable: running ? s.processStatus.api_reachable : false,
            }
          : s.processStatus,
      }));
      try {
        await api.setApiServerRunning(running);
        await refresh();
      } catch (err) {
        try {
          await refresh();
        } catch {
          // Preserve the original API action error below.
        }
        setState((s) => ({ ...s, error: String(err) }));
      } finally {
        setState((s) => ({ ...s, apiAction: null }));
      }
    },
    [refresh]
  );

  return { ...state, scanModels, loadModel, loadLastUsedModel, unloadModel, swapModel, setReasoningMode, setApiServerRunning, refresh };
}
