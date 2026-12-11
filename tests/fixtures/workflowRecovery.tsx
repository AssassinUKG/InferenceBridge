import { createRoot } from "react-dom/client";
import { WorkflowTimelinePanel } from "../../src/components/Tools/WorkflowTimelinePanel";

const run: any = { id:"fault-run",session_id:"fault-chat",message_id:1,model:"fixture.gguf",status:"needs_review",revision:7,error:"Application stopped during an action",updated_at:"2026-11-20T12:00:00Z",uncertain_actions:1,completed_actions:1 };
let actionStatus = "uncertain";
let executions = 0;
let reviewed = false;
const events = [{sequence:1,request_id:run.id,kind:"request_started",at:run.updated_at,data:{model:run.model}},{sequence:2,request_id:run.id,kind:"workflow_paused",at:run.updated_at,data:{error:run.error}}];
const check=(value:unknown,message:string)=>{if(!value)throw new Error(message);};
const later=()=>new Promise(resolve=>setTimeout(resolve,40));
async function waitFor(predicate:()=>boolean,label:string){for(let i=0;i<120;i++){if(predicate())return;await later();}throw new Error(`Timed out: ${label}; ${document.body.textContent?.slice(-1800)}`);}
const button=(label:string)=>[...document.querySelectorAll("button")].find(node=>node.textContent?.trim()===label) as HTMLButtonElement|undefined;
window.confirm=()=>true;
(window as any).__TAURI_INTERNALS__={invoke:async(command:string,args:any={})=>{
  switch(command){
    case "list_tool_workflows":return [{...run}];
    case "list_request_timelines":return [{request_id:run.id,started_at:run.updated_at,updated_at:run.updated_at,events:events.length}];
    case "get_request_timeline":return [...events];
    case "list_workflow_actions":return [{turn:0,ordinal:1,call:{name:"append_fixture",arguments:{marker:"TWO"}},status:actionStatus}];
    case "review_workflow_action":
      check(args.id===run.id&&args.revision===7&&args.notRun===true,"review must use the displayed revision and explicit not-run decision");
      check(executions===0,"uncertain action executed before review");reviewed=true;actionStatus="pending";run.status="paused";run.uncertain_actions=0;run.revision++;return;
    case "resume_tool_workflow":
      check(reviewed&&args.revision===run.revision,"resume must follow explicit review with the new revision");
      if (actionStatus === "pending") {
        executions++;run.completed_actions++;run.revision++;actionStatus="completed";
        run.error="The reply reached its output limit";return;
      }
      run.revision++;run.status="completed";run.error=null;
      events.push({sequence:3,request_id:run.id,kind:"workflow_completed",at:run.updated_at,data:{}});return;
    case "export_request_regression":return {schema_version:1,kind:"inferencebridge.regression_case",request:{model:run.model,messages:[{role:"user",content:"fixture"}]},turns:[],assertions:{final_contains:["READY"]}};
    case "replay_request_regression":check(args.case.assertions.final_contains[0]==="READY","fixture must reach replay unchanged");return {passed:true,turns:1,elapsed_ms:10,answer:"READY",real_tools_executed:0};
    default:throw new Error(`Unexpected workflow IPC ${command}`);
  }
}};
createRoot(document.getElementById("fixture")!).render(<WorkflowTimelinePanel mode="workflows" />);
async function verify(){
  await waitFor(()=>!![...document.querySelectorAll("button")].find(node=>node.textContent?.includes("fixture.gguf")),"workflow list");
  ([...document.querySelectorAll("button")].find(node=>node.textContent?.includes("fixture.gguf")) as HTMLButtonElement).click();
  await waitFor(()=>!!button("Verified not run · allow execution"),"uncertainty controls");
  check(button("Resume workflow")?.disabled,"uncertain action must block resume");check(executions===0,"mounting must not resume work");
  button("Verified not run · allow execution")!.click();
  await waitFor(()=>!!button("Resume workflow")&&!button("Resume workflow")!.disabled,"reviewed revision");
  button("Resume workflow")!.click();
  await waitFor(()=>document.body.textContent?.includes("The reply reached its output limit")===true&&!button("Resume workflow")?.disabled,"second pause");
  check(!document.body.textContent?.includes("Workflow finished"),"another cutoff must not show a completion notice");
  button("Resume workflow")!.click();
  await waitFor(()=>document.body.textContent?.includes("Completed · 2 recorded")===true&&!button("Prepare regression case")?.disabled,"completion");
  check(executions===1&&run.completed_actions===2,"only the verified pending action executes; the earlier completed action is retained");
  button("Prepare regression case")!.click();await waitFor(()=>!!button("Replay with simulated tools"),"portable fixture");
  button("Replay with simulated tools")!.click();await waitFor(()=>document.body.textContent?.includes("Regression passed")===true,"regression result");
  check(executions===1,"regression replay must not repeat a real action");
  document.getElementById("workflow-result")!.textContent=JSON.stringify({passed:true,reviewed:true,pendingExecutions:1,completedActions:2});
}
verify().catch(error=>{document.getElementById("workflow-result")!.textContent=JSON.stringify({passed:false,error:String(error)});});
