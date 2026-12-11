import { createRoot } from "react-dom/client";
import { WorkflowTimelinePanel } from "../../src/components/Tools/WorkflowTimelinePanel";

const scenario = new URLSearchParams(location.search).get("scenario")!;
const review = ["cancelled_review", "verified_failure", "selection_race"].includes(scenario);
const run: any = { id: "run-a", session_id: "chat-a", message_id: 1, model: "model-a.gguf", status: review ? "needs_review" : "paused", revision: 7, error: "Interrupted fixture", updated_at: "2026-11-20T12:00:00Z", uncertain_actions: review ? 1 : 0, completed_actions: 1 };
const other = { ...run, id: "run-b", session_id: "chat-b", model: "model-b.gguf", status: "paused", uncertain_actions: 0 };
const runs = scenario === "selection_race" ? [run, other] : [run];
const check = (value: unknown, message: string) => { if (!value) throw new Error(message); };
const later = () => new Promise(resolve => setTimeout(resolve, 40));
async function waitFor(predicate: () => boolean, label: string) {
  for (let index = 0; index < 120; index++) { if (predicate()) return; await later(); }
  throw new Error(`Timed out: ${label}; ${document.body.textContent?.slice(-1800)}`);
}
const button = (label: string) => [...document.querySelectorAll("button")].find(node => node.textContent?.trim() === label) as HTMLButtonElement | undefined;
const select = (model: string) => ([...document.querySelectorAll("button")].find(node => node.textContent?.includes(model)) as HTMLButtonElement).click();
const uncertain = () => [{ turn: 0, ordinal: 0, call: { name: "effect_only_in_a", arguments: { marker: "A" } }, status: "uncertain" }];
let mutations = 0;
let attempts = 0;
let reused = 0;
let confirmations = 0;
const delayed: ((actions: any[]) => void)[] = [];
window.confirm = () => { confirmations++; return false; };
(window as any).__TAURI_INTERNALS__ = { invoke: async (command: string, args: any = {}) => {
  switch (command) {
    case "list_tool_workflows": return runs.map(row => ({ ...row }));
    case "list_request_timelines": return [];
    case "get_request_timeline": return [];
    case "list_workflow_actions":
      if (scenario === "selection_race" && args.id === run.id) return new Promise<any[]>(resolve => delayed.push(resolve));
      return args.id === run.id && run.status === "needs_review" ? uncertain() : [];
    case "review_workflow_action":
      mutations++;
      check(scenario === "verified_failure", "A cancelled review reached the backend");
      check(args.id === run.id && args.revision === 7 && args.notRun === false, "Verified result lost identity or revision");
      check(args.result === "Confirmed partial effect; remote server rejected completion" && args.success === false, "An unchecked success box must record failure");
      run.status = "paused"; run.uncertain_actions = 0; run.completed_actions++; run.revision++; return;
    case "resume_tool_workflow":
      attempts++;
      if (scenario === "stale_resume" && args.revision === 7) {
        run.revision = 8;
        throw new Error("Workflow changed; refresh before resuming");
      }
      check(args.id === run.id && args.revision === 8, "Resume must use the current reviewed/refreshed revision");
      if (scenario === "verified_failure") reused++;
      mutations++; run.status = "completed"; run.revision++; return;
    case "end_tool_workflow": mutations++; throw new Error("Cancelled End reached the backend");
    default: throw new Error(`Unexpected safety IPC ${command}`);
  }
} };
createRoot(document.getElementById("fixture")!).render(<WorkflowTimelinePanel mode="workflows" />);

async function verify() {
  await waitFor(() => !![...document.querySelectorAll("button")].find(node => node.textContent?.includes(run.model)), "workflow list");
  select(run.model);
  if (scenario === "selection_race") {
    await waitFor(() => delayed.length > 0, "delayed first action response");
    select(other.model);
    await waitFor(() => !!button("Resume workflow") && !button("Resume workflow")!.disabled && document.body.textContent?.includes("run-b") === true, "second workflow");
    delayed.splice(0).forEach(resolve => resolve(uncertain()));
    for (let index = 0; index < 4; index++) await later();
    check(!document.body.textContent?.includes("Uncertain outcome: effect_only_in_a"), "Stale action controls crossed workflow identity");
    check(!document.querySelector('[aria-label="Verified action result"]'), "Another workflow's result editor leaked");
    check(mutations === 0, "Selection must not execute work");
  } else if (scenario === "cancelled_review") {
    await waitFor(() => !!button("Verified not run · allow execution"), "review controls");
    check(button("Resume workflow")?.disabled, "Uncertainty must block Resume");
    check(button("Record verified result")?.disabled, "Blank outcomes must not be recorded");
    button("End workflow")!.click();
    button("Verified not run · allow execution")!.click();
    await later();
    check(confirmations === 2 && mutations === 0 && attempts === 0, "Cancelling a prompt must not mutate or execute");
    check(button("Resume workflow")?.disabled && run.status === "needs_review", "Cancelled decisions changed recovery state");
  } else if (scenario === "stale_resume") {
    await waitFor(() => !!button("Resume workflow") && !button("Resume workflow")!.disabled, "paused workflow");
    button("Resume workflow")!.click();
    await waitFor(() => document.querySelector('[role="alert"]')?.textContent?.includes("Workflow changed") === true && !button("Resume workflow")?.disabled, "stale revision error");
    check(!document.body.textContent?.includes("Completed · 1 recorded") && mutations === 0, "Rejected resume was reported as success");
    button("Refresh")!.click();
    await waitFor(() => document.querySelector('[role="status"]')?.textContent === "Refreshed" && !button("Resume workflow")?.disabled, "fresh metadata");
    button("Resume workflow")!.click();
    await waitFor(() => document.body.textContent?.includes("Completed · 1 recorded") === true, "current revision completion");
    check(attempts === 2 && mutations === 1, "Only the current revision may execute");
  } else if (scenario === "verified_failure") {
    await waitFor(() => !!document.querySelector('[aria-label="Verified action result"]'), "result editor");
    check(!(document.querySelector('input[type="checkbox"]') as HTMLInputElement).checked, "Review must default to failure");
    const editor = document.querySelector('[aria-label="Verified action result"]') as HTMLTextAreaElement;
    Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")!.set!.call(editor, "Confirmed partial effect; remote server rejected completion");
    editor.dispatchEvent(new Event("input", { bubbles: true }));
    await waitFor(() => !button("Record verified result")?.disabled, "typed reviewed result");
    button("Record verified result")!.click();
    await waitFor(() => !!button("Resume workflow") && !button("Resume workflow")!.disabled, "reviewed result saved");
    button("Resume workflow")!.click();
    await waitFor(() => document.body.textContent?.includes("Completed · 2 recorded") === true, "recorded result reused");
    check(reused === 1 && mutations === 2 && attempts === 1, "Verified failure should resume using the committed result");
  } else { throw new Error(`Unknown scenario ${scenario}`); }
  document.getElementById("safety-result")!.textContent = JSON.stringify({ passed: true, scenario });
}
verify().catch(error => { document.getElementById("safety-result")!.textContent = JSON.stringify({ passed: false, error: String(error) }); });
