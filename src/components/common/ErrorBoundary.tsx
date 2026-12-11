import { Component, type ErrorInfo, type ReactNode } from "react";

interface Props {
  children?: ReactNode;
  /** Short name of the panel shown in the fallback, e.g. "Chat" or "message". */
  label?: string;
  /** Compact inline fallback (used for individual chat messages). */
  compact?: boolean;
  /** Changing this value resets the boundary (e.g. a session or message id). */
  resetKey?: unknown;
}

interface State {
  error: Error | null;
  resetKey: unknown;
}

/**
 * Contains render errors to one panel so a single bad message or workspace
 * cannot blank the whole window. "Reload panel" remounts the children.
 */
export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null, resetKey: this.props.resetKey };

  static getDerivedStateFromError(error: unknown): Partial<State> {
    return { error: error instanceof Error ? error : new Error(String(error)) };
  }

  static getDerivedStateFromProps(props: Props, state: State): Partial<State> | null {
    if (props.resetKey !== state.resetKey) return { error: null, resetKey: props.resetKey };
    return null;
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error(`[InferenceBridge] ${this.props.label ?? "Panel"} failed to render`, error, info.componentStack);
  }

  private reset = () => this.setState({ error: null });

  render() {
    const { error } = this.state;
    if (!error) return this.props.children;
    const label = this.props.label ?? "panel";
    const message = (error.message || String(error)).slice(0, 400);
    if (this.props.compact) {
      return (
        <div role="alert" className="my-2 flex items-center gap-3 rounded-lg border border-rose-400/20 bg-rose-950/25 px-3 py-2 text-xs leading-5 text-rose-200">
          <span className="min-w-0 flex-1 break-words">This {label} could not be displayed: {message}</span>
          <button type="button" onClick={this.reset} className="shrink-0 rounded-md border border-rose-300/20 bg-white/5 px-2.5 py-1 font-semibold text-rose-100 transition hover:bg-white/10">
            Reload panel
          </button>
        </div>
      );
    }
    return (
      <div role="alert" className="flex h-full min-h-0 w-full flex-col items-center justify-center gap-3 p-6 text-center">
        <div className="text-sm font-semibold text-[var(--text-0)]">{label} hit an unexpected error</div>
        <pre className="max-h-40 max-w-2xl overflow-auto whitespace-pre-wrap break-words rounded-lg border border-rose-400/20 bg-rose-950/25 px-3 py-2 text-left text-xs text-rose-200">{message}</pre>
        <button type="button" onClick={this.reset} className="ib-button px-3 py-2 text-xs">
          Reload panel
        </button>
      </div>
    );
  }
}
