import { useState, useCallback, useEffect, useRef } from "react";
import { listen } from "@tauri-apps/api/event";
import type { MessageInfo } from "../lib/types";
import * as api from "../lib/tauri";
import type { SamplingParams } from "../lib/tauri";
import {
  chatMessageImages,
  createOptimisticUserMessage,
  reconcileLoadedSessionMessages,
} from "../lib/chatPresentation";

interface ChatState {
  messages: MessageInfo[];
  isStreaming: boolean;
  streamingText: string;
  streamingReasoning: string;
  retryStatus: string | null;
  tokensPerSecond: number | null;
  error: string | null;
  startedAt: number | null;
}

const emptyChatState = (): ChatState => ({
  messages: [],
  isStreaming: false,
  streamingText: "",
  streamingReasoning: "",
  retryStatus: null,
  tokensPerSecond: null,
  error: null,
  startedAt: null,
});

// Stable fallback so memoized consumers do not see a fresh `messages` array on
// every render for sessions that have no state yet.
const EMPTY_CHAT_STATE: ChatState = emptyChatState();

export function useChat(sessionId: string | null) {
  const pendingTextRef = useRef("");
  const pendingReasoningRef = useRef("");
  const flushFrameRef = useRef<number | null>(null);
  const optimisticMessageIdRef = useRef(-1);
  const activeGenerationSessionRef = useRef<string | null>(null);
  const [generationSessionId, setGenerationSessionId] = useState<string | null>(null);
  const [sessionStates, setSessionStates] = useState<Record<string, ChatState>>({});
  const state = sessionId ? sessionStates[sessionId] ?? EMPTY_CHAT_STATE : EMPTY_CHAT_STATE;
  const updateSession = useCallback((id: string, update: (current: ChatState) => ChatState) => {
    setSessionStates((states) => ({
      ...states,
      [id]: update(states[id] ?? emptyChatState()),
    }));
  }, []);

  useEffect(() => {
    if (!sessionId) return;

    let cancelled = false;

    api.getSessionMessages(sessionId).then(
      (messages) => {
        if (cancelled) return;
        updateSession(sessionId, (current) => ({
          ...current,
          messages: reconcileLoadedSessionMessages(
            current.messages,
            messages,
            current.isStreaming,
          ),
          error: null,
        }));
      },
      (error) => {
        if (!cancelled) updateSession(sessionId, (current) => ({ ...current, error: String(error) }));
      }
    );

    return () => {
      cancelled = true;
    };
  }, [sessionId, updateSession]);

  useEffect(() => {
    if (!sessionId) return undefined;
    let mounted = true;
    let stopListening: (() => void) | undefined;
    void listen<string>("session-messages-changed", (event) => {
      if (!mounted || event.payload !== sessionId) return;
      void api.getSessionMessages(sessionId).then(
        (messages) => {
          if (mounted) {
            updateSession(sessionId, (current) => ({
              ...current,
              messages: reconcileLoadedSessionMessages(current.messages, messages, current.isStreaming),
              error: null,
            }));
          }
        },
        (error) => {
          if (mounted) {
            updateSession(sessionId, (current) => ({ ...current, error: String(error) }));
          }
        },
      );
    }).then((unlisten) => {
      if (mounted) stopListening = unlisten;
      else unlisten();
    });
    return () => {
      mounted = false;
      stopListening?.();
    };
  }, [sessionId, updateSession]);

  const flushStreamingBuffers = useCallback(() => {
    flushFrameRef.current = null;
    const text = pendingTextRef.current;
    const reasoning = pendingReasoningRef.current;
    if (!text && !reasoning) return;

    pendingTextRef.current = "";
    pendingReasoningRef.current = "";
    const requestSessionId = activeGenerationSessionRef.current;
    if (!requestSessionId) return;
    updateSession(requestSessionId, (current) => ({
      ...current,
      streamingText: current.streamingText + text,
      streamingReasoning: current.streamingReasoning + reasoning,
    }));
  }, [updateSession]);

  const scheduleStreamingFlush = useCallback(() => {
    if (flushFrameRef.current !== null) return;
    flushFrameRef.current = requestAnimationFrame(flushStreamingBuffers);
  }, [flushStreamingBuffers]);

  const cancelStreamingFlush = useCallback(() => {
    if (flushFrameRef.current !== null) {
      cancelAnimationFrame(flushFrameRef.current);
      flushFrameRef.current = null;
    }
    pendingTextRef.current = "";
    pendingReasoningRef.current = "";
  }, []);

  useEffect(() => cancelStreamingFlush, [cancelStreamingFlush]);

  const sendMessageForSession = useCallback(
    async (
      requestSessionId: string,
      content: string,
      sampling?: SamplingParams,
      imagesBase64?: readonly string[],
      showThinking?: boolean | null
    ) => {
      if (activeGenerationSessionRef.current) {
        throw new Error("Another chat generation is already running.");
      }
      activeGenerationSessionRef.current = requestSessionId;
      setGenerationSessionId(requestSessionId);

      const optimisticMessageId = optimisticMessageIdRef.current--;
      const optimisticMessage = createOptimisticUserMessage(
        optimisticMessageId,
        content,
        imagesBase64,
      );

      updateSession(requestSessionId, (current) => ({
        ...current,
        messages: [...current.messages, optimisticMessage],
        isStreaming: true,
        streamingText: "",
        streamingReasoning: "",
        retryStatus: null,
        tokensPerSecond: null,
        error: null,
        startedAt: Date.now(),
      }));

      const cleanups: Array<() => void> = [];
      let generationCompleted = false;

      try {
        const tokenUnsub = await listen<string>("stream-token", (event) => {
          pendingTextRef.current += event.payload;
          scheduleStreamingFlush();
        });
        cleanups.push(tokenUnsub);

        const thinkingUnsub = await listen<string>("stream-thinking", (event) => {
          pendingReasoningRef.current += event.payload;
          scheduleStreamingFlush();
        });
        cleanups.push(thinkingUnsub);

        cleanups.push(await listen<string>("stream-retrying", (event) => {
          updateSession(requestSessionId, (current) => ({ ...current, retryStatus: event.payload }));
        }));
        cleanups.push(await listen<{ text: string; reasoning?: string }>("stream-replace", (event) => {
          const { text, reasoning } = event.payload;
          flushStreamingBuffers();
          cancelStreamingFlush();
          updateSession(requestSessionId, (current) => ({
            ...current, streamingText: text, streamingReasoning: reasoning ?? current.streamingReasoning, retryStatus: null,
          }));
        }));

        const doneUnsub = await listen<number>("stream-done", (event) => {
          flushStreamingBuffers();
          updateSession(requestSessionId, (current) => ({
            ...current,
            tokensPerSecond: event.payload,
            retryStatus: null,
          }));
        });
        cleanups.push(doneUnsub);

        const errorUnsub = await listen<string>("stream-error", (event) => {
          flushStreamingBuffers();
          cancelStreamingFlush();
          updateSession(requestSessionId, (current) => ({
            ...current,
            isStreaming: false,
            error: event.payload,
            retryStatus: null,
            startedAt: null,
          }));
        });
        cleanups.push(errorUnsub);

        await api.sendMessage(requestSessionId, content, sampling, imagesBase64, showThinking);
        generationCompleted = true;
        flushStreamingBuffers();
        const messages = await api.getSessionMessages(requestSessionId);
        updateSession(requestSessionId, (current) => ({
          ...current,
          messages,
          streamingText: "",
          streamingReasoning: "",
          retryStatus: null,
          isStreaming: false,
          startedAt: null,
        }));
      } catch (error) {
        flushStreamingBuffers();
        cancelStreamingFlush();
        let persistedMessages: MessageInfo[] | null = null;
        try {
          persistedMessages = await api.getSessionMessages(requestSessionId);
        } catch {
          // Keep the optimistic prompt visible when reconciliation itself fails.
        }
        updateSession(requestSessionId, (current) => ({
          ...current,
          messages: persistedMessages ?? current.messages,
          isStreaming: false,
          error: generationCompleted
            ? persistedMessages ? null : "Reply completed, but saved messages could not be refreshed. Reopen this chat to reload."
            : String(error),
          streamingText: generationCompleted && persistedMessages ? "" : current.streamingText,
          streamingReasoning: generationCompleted && persistedMessages ? "" : current.streamingReasoning,
          retryStatus: null,
          startedAt: null,
        }));
        if (!generationCompleted) throw error;
      } finally {
        cleanups.forEach((cleanup) => cleanup());
        if (activeGenerationSessionRef.current === requestSessionId) {
          activeGenerationSessionRef.current = null;
          setGenerationSessionId(null);
        }
      }
    },
    [
      updateSession,
      scheduleStreamingFlush,
      flushStreamingBuffers,
      cancelStreamingFlush,
    ]
  );

  const sendMessage = useCallback(
    async (
      content: string,
      sampling?: SamplingParams,
      imagesBase64?: readonly string[],
      showThinking?: boolean | null,
    ) => {
      if (!sessionId) throw new Error("Select a conversation before sending.");
      return sendMessageForSession(sessionId, content, sampling, imagesBase64, showThinking);
    },
    [sessionId, sendMessageForSession],
  );

  const stopGeneration = useCallback(async () => {
    const requestSessionId = activeGenerationSessionRef.current;
    if (!requestSessionId) return;
    let stopError: unknown = null;
    try {
      await api.stopGeneration(requestSessionId);
    } catch (error) {
      stopError = error;
    } finally {
      // Always leave the streaming state, even if the backend stop call fails,
      // so the composer and Stop control never get stuck.
      flushStreamingBuffers();
      cancelStreamingFlush();
      updateSession(requestSessionId, (current) => ({
        ...current,
        isStreaming: false,
        error: stopError
          ? `Stop request failed: ${String(stopError)}. Any visible reply is incomplete.`
          : "Generation stopped. Any visible reply is incomplete.",
        startedAt: null,
      }));
    }
  }, [cancelStreamingFlush, flushStreamingBuffers, updateSession]);

  const retryFromMessage = useCallback(async (
    messageId: number,
    sampling?: SamplingParams,
    showThinking?: boolean | null,
  ) => {
    if (!sessionId || activeGenerationSessionRef.current) return;
    const messageIndex = state.messages.findIndex((message) => message.id === messageId);
    if (messageIndex < 0) return;
    const requested = state.messages[messageIndex];
    let userIndex = requested.role === "user" ? messageIndex : -1;
    if (userIndex < 0) {
      for (let index = messageIndex - 1; index >= 0; index -= 1) {
        if (state.messages[index].role === "user") {
          userIndex = index;
          break;
        }
      }
    }
    if (userIndex < 0) return;
    const userMessage = state.messages[userIndex];
    const content = userMessage.content ?? "";
    const imagesBase64 = chatMessageImages(userMessage);

    try {
      await api.truncateMessagesFrom(sessionId, userMessage.id);
      updateSession(sessionId, (current) => ({
        ...current,
        messages: current.messages.filter((message) => message.id < userMessage.id),
        error: null,
      }));
      await sendMessage(content, sampling, imagesBase64, showThinking);
    } catch (error) {
      updateSession(sessionId, (current) => ({ ...current, error: String(error) }));
    }
  }, [sendMessage, sessionId, state.messages, updateSession]);

  const editAndResend = useCallback(async (
    messageId: number,
    content: string,
    sampling?: SamplingParams,
    showThinking?: boolean | null,
  ) => {
    if (!sessionId || activeGenerationSessionRef.current || !content.trim()) return;
    const message = state.messages.find((candidate) => candidate.id === messageId);
    if (!message || message.role !== "user") return;
    try {
      await api.truncateMessagesFrom(sessionId, message.id);
      updateSession(sessionId, (current) => ({
        ...current,
        messages: current.messages.filter((candidate) => candidate.id < message.id),
        error: null,
      }));
      await sendMessage(content.trim(), sampling, chatMessageImages(message), showThinking);
    } catch (error) {
      updateSession(sessionId, (current) => ({ ...current, error: String(error) }));
    }
  }, [sendMessage, sessionId, state.messages, updateSession]);

  const deleteMessage = useCallback(async (messageId: number) => {
    if (!sessionId || activeGenerationSessionRef.current) return;
    try {
      await api.deleteMessage(sessionId, messageId);
      updateSession(sessionId, (current) => ({
        ...current,
        messages: current.messages.filter((message) => message.id !== messageId),
        error: null,
      }));
    } catch (error) {
      updateSession(sessionId, (current) => ({ ...current, error: String(error) }));
    }
  }, [sessionId, updateSession]);

  return {
    ...state,
    generationSessionId,
    sendMessage,
    sendMessageForSession,
    stopGeneration,
    retryFromMessage,
    editAndResend,
    deleteMessage,
  };
}
