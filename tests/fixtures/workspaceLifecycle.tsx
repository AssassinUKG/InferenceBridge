import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { RetainedWorkspace } from "../../src/components/common/RetainedWorkspace";

let mounts = 0;
let unmounts = 0;
function Probe() {
  const [count, setCount] = useState(0);
  useEffect(() => { mounts++; return () => { unmounts++; }; }, []);
  return <button id="task-state" onClick={() => setCount(current => current + 1)}>{count}</button>;
}
const root = createRoot(document.getElementById("fixture")!);
const settle = () => new Promise(resolve => setTimeout(resolve, 100));
const render = (active: boolean) => root.render(
  <section hidden={!active}><RetainedWorkspace active={active}><Probe /></RetainedWorkspace></section>,
);
const check = (condition: boolean, message: string) => { if (!condition) throw new Error(message); };
async function verify() {
  render(false);
  await settle();
  check(mounts === 0, "workspace must stay lazy before its first visit");
  render(true);
  await settle();
  document.getElementById("task-state")!.click();
  await settle();
  check(document.getElementById("task-state")!.textContent === "1", "task state must advance");
  render(false);
  await settle();
  check(unmounts === 0, "switching tabs must not unmount running task controls");
  render(true);
  await settle();
  check(document.getElementById("task-state")!.textContent === "1", "returning must retain task state");
  check(mounts === 1 && unmounts === 0, "returning must reuse the same workspace instance");
  return { passed: true, mounts, unmounts, retainedCount: 1 };
}
verify().then(result => {
  document.getElementById("lifecycle-result")!.textContent = JSON.stringify(result);
}).catch(error => {
  document.getElementById("lifecycle-result")!.textContent = JSON.stringify({ passed: false, error: String(error) });
});
