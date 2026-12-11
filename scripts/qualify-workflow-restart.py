"""Live IB desktop qualification with disposable files and a local MCP verifier.

Run prepare, restart IB and paste the generated prompts into separate chats.
Run paused with IB's current process ID after the cutoff chat pauses. Restart
IB with the same model and runtime settings. In Tool Audit, select the paused
workflow, set the reply limit to 8192, and resume. Run finished with the new
process ID. Run restore while IB is closed to restore its normal configuration.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import sqlite3
import sys
import time
import tomllib
import urllib.request
import uuid


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def set_toml_scalar(text, table, name, replacement):
    match = re.search(rf"(?m)^\[{re.escape(table)}\]\s*$", text)
    if match is None:
        raise ValueError(f"No [{table}] settings")
    end = re.search(r"(?m)^\[", text[match.end():])
    stop = match.end() + end.start() if end else len(text)
    content = text[match.end():stop]
    updated, count = re.subn(rf"(?m)^{re.escape(name)}\s*=[^\r\n]*", replacement, content)
    if count == 0 and replacement:
        updated = "\n" + replacement + "\n" + updated
    return text[:match.end()] + updated + text[stop:]


def prepare(case, config):
    case.mkdir(exist_ok=False, parents=True)
    workspace = case / "workspace"
    workspace.mkdir()
    (workspace / "shipping.py").write_text("def quote():\n    return 350\n", encoding="utf-8")
    negative = case / "negative"
    negative.mkdir()
    (negative / "shipping.py").write_text("def quote():\n    return 0\n", encoding="utf-8")
    tag = uuid.uuid4().hex[:10]
    marker = "ARCHIVE-" + uuid.uuid4().hex[:14].upper()
    rows = [hashlib.sha256(f"{tag}/{i}".encode()).hexdigest() for i in range(380)]
    rows[180] = marker
    large_file = workspace / "large-spec.txt"
    large_file.write_text("\n".join(rows) + "\n", encoding="utf-8")
    prefix = f"IB workflow qualification {tag}"
    write_json(case / "fixture.json", {"prefix": prefix, "marker": marker})
    (case / "archive-prompt.txt").write_text(
        f"{prefix} archive. Read the full file at {large_file.as_posix()} once using read_file. "
        "It is long, so use the returned result_ref with read_tool_result to retrieve only line 181 "
        "(start_line 181 and end_line 181) from the stored result. "
        "Reply with the exact text of that line. Do not run terminal commands or re-read the source file.",
        encoding="utf-8",
    )
    (case / "pass-prompt.txt").write_text(
        f"{prefix} pass. Use mcp_call server workflow-qa and tool verify_shipping twice, one call at a time. "
        f"For both use verification_root {workspace.as_posix()}. "
        "First set check_id unit and arguments {case: unit}. "
        "Then set check_id integration and arguments {case: integration}. "
        "Report both result IDs and COMPLETE only if both pass. Do not edit any files or use the terminal.",
        encoding="utf-8",
    )
    (case / "cutoff-prompt.txt").write_text(
        f"{prefix} cutoff. Call mcp_call first, server workflow-qa, tool verify_shipping, "
        f"check_id final, verification_root {negative.as_posix()}, arguments {{case: cutoff}}. "
        "Call it exactly once. After the tool result, start your answer with UNRESOLVED and the exact "
        "result ID. Then print 170 individually numbered records in the format "
        "`1 | <exact result ID> | verification failed for this package`. Include every record, "
        "even when the result is a failure. End with the literal END-OF-VERIFICATION-REPORT. "
        "Never edit files, use the terminal or call any other tool.",
        encoding="utf-8",
    )
    before = config.read_bytes()
    raw = before.decode("utf-8-sig")
    settings = tomllib.loads(raw)
    modified = set_toml_scalar(raw, "server", "default_max_tokens", "default_max_tokens = 384")
    modified = set_toml_scalar(modified, "desktop_tools", "mcp_enabled", "mcp_enabled = true")
    if not settings.get("desktop_tools", {}).get("mcp_servers"):
        modified = set_toml_scalar(modified, "desktop_tools", "mcp_servers", "")
    script = Path(__file__).resolve()
    modified += '\n[[desktop_tools.mcp_servers]]\nname = "workflow-qa"\n'
    modified += f"command = {json.dumps(sys.executable)}\n"
    modified += f"args = {json.dumps([str(script), 'verifier', '--case-dir', str(case)])}\n"
    modified += 'enabled = true\nallowed_tools = ["verify_shipping"]\nrequire_approval = false\n'
    parsed = tomllib.loads(modified)
    assert parsed["desktop_tools"]["mcp_servers"][-1]["name"] == "workflow-qa"
    (case / "original-config.toml").write_bytes(before)
    (case / "qualification-config.toml").write_text(modified, encoding="utf-8")
    config.write_text(modified, encoding="utf-8")
    print(f"Prepared prompts in {case}. Restart IB to activate the temporary verifier and 384-token reply limit.")


def verifier(case):
    tool = {"name": "verify_shipping", "description": "Run one real assertion against the disposable shipping package.",
            "inputSchema": {"type": "object", "properties": {"case": {"enum": ["unit", "integration", "cutoff"]}},
                            "required": ["case"], "additionalProperties": False}}
    for line in sys.stdin:
        request = json.loads(line)
        if "id" not in request:
            continue
        response = {"jsonrpc": "2.0", "id": request["id"]}
        method, parameters = request.get("method"), request.get("params", {})
        if method == "initialize":
            response["result"] = {"protocolVersion": parameters["protocolVersion"], "capabilities": {"tools": {}},
                                  "serverInfo": {"name": "workflow-qa", "version": "1"}}
        elif method == "tools/list":
            response["result"] = {"tools": [tool]}
        elif method == "tools/call" and parameters.get("name") == tool["name"]:
            phase = parameters.get("arguments", {}).get("case")
            if phase in ("unit", "integration", "cutoff"):
                folder = case / ("negative" if phase == "cutoff" else "workspace")
                quote = runpy.run_path(str(folder / "shipping.py"))["quote"]
                check = quote() == 350 if phase != "integration" else quote() + 150 == 500
                result = {"case": phase, "status": "PASS" if check else "FAIL", "checks": 1,
                          "failed": int(not check), "result_id": "QA-" + uuid.uuid4().hex[:10].upper()}
                with (case / "verifier.jsonl").open("a", encoding="utf-8") as log:
                    log.write(json.dumps(result) + "\n")
                response["result"] = {"content": [{"type": "text", "text": json.dumps(result)}],
                                      "structuredContent": result, "isError": not check}
            else:
                response["error"] = {"code": -32602, "message": "Unknown qualification case"}
        else:
            response["error"] = {"code": -32601, "message": "Unknown method"}
        print(json.dumps(response), flush=True)


def runtime(config):
    server = tomllib.loads(config.read_text(encoding="utf-8-sig"))["server"]
    headers = {}
    if server.get("api_key"):
        headers["Authorization"] = "Bearer " + server["api_key"]
    request = urllib.request.Request(f"http://127.0.0.1:{server['port']}/v1/runtime/status", headers=headers)
    with urllib.request.urlopen(request, timeout=5) as response:
        status = json.load(response)
    preview = status["last_launch_preview"]
    assert status["backend"] == "CUDA" and "Uncensored" in status["model"]
    assert preview["context_size"] == 32768 and preview["spec_draft_n_max"] == 2
    assert preview["spec_type"] == "draft-mtp"
    return {"model": status["model"], "context": preview["context_size"], "draft_depth": preview["spec_draft_n_max"]}


def inspect(case, config, app_pid, finished):
    profile = runtime(config)
    fixture = read_json(case / "fixture.json")
    logs = [json.loads(line) for line in (case / "verifier.jsonl").read_text(encoding="utf-8").splitlines()]
    output = {}
    with sqlite3.connect((config.parent / "sessions.db").as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        for name in ("archive", "pass", "cutoff"):
            run = db.execute(
                "SELECT w.id,w.status,w.verification_status,w.checkpoint,m.content,m.output_incomplete FROM workflow_runs w "
                "JOIN messages m ON m.id=w.message_id WHERE EXISTS(SELECT 1 FROM messages u WHERE u.session_id=w.session_id "
                "AND u.role='user' AND u.id<m.id AND u.content LIKE ?) ORDER BY m.id DESC LIMIT 1",
                (fixture["prefix"] + " " + name + "%",),
            ).fetchone()
            if not run:
                continue
            events = []
            for row in db.execute(
                "SELECT kind,at,data FROM request_timeline WHERE request_id=? OR request_id IN "
                "(SELECT child_id FROM timeline_links WHERE parent_id=?) ORDER BY sequence",
                (run["id"], run["id"]),
            ):
                data = json.loads(row["data"])
                if row["kind"] in ("inference_completed", "inference_cutoff", "context_compacted",
                                   "workflow_resumed", "workflow_paused", "workflow_completed",
                                   "workflow_verification_failed", "workflow_verification_stale"):
                    events.append({"kind": row["kind"], "at": row["at"], **{
                        key: data[key] for key in ("prompt_tokens", "prompt_tokens_before", "prompt_tokens_after",
                                                    "completion_tokens", "elapsed_ms", "first_visible_ms",
                                                    "cached_tokens", "decode_tps", "prefill_tps", "checks") if key in data}})
            output[name] = {key: run[key] for key in ("id", "status", "verification_status", "content", "output_incomplete")}
            output[name]["timeline"] = events
            output[name]["reply_limit"] = json.loads(run["checkpoint"]).get("body", {}).get("max_tokens")
    cutoff = output["cutoff"]
    executions = [row for row in logs if row["case"] == "cutoff"]
    assert len(executions) == 1 and executions[0]["status"] == "FAIL", executions
    assert any(event["kind"] == "inference_cutoff" for event in cutoff["timeline"])
    if not finished:
        assert cutoff["status"] == "paused" and cutoff["output_incomplete"] and cutoff["reply_limit"] == 384
        write_json(case / "before-restart.json", {"profile": profile, "workflow": cutoff["id"], "app_pid": app_pid,
                                                 "cutoff_at_unix": time.time()})
    else:
        before = read_json(case / "before-restart.json")
        assert app_pid != before["app_pid"] and cutoff["id"] == before["workflow"] and profile == before["profile"]
        assert cutoff["status"] == "verification_failed" and not cutoff["output_incomplete"]
        result_id = executions[0]["result_id"]
        assert "UNRESOLVED" in cutoff["content"] and result_id in cutoff["content"]
        numbers = re.findall(rf"(?m)^(\d+) \| {re.escape(result_id)} \| verification failed for this package$",
                             cutoff["content"])
        assert [int(number) for number in numbers] == list(range(1, 171)), "Resumed report lost or duplicated rows"
        assert cutoff["content"].rstrip().endswith("END-OF-VERIFICATION-REPORT")
        cutoff["numbered_rows"] = len(numbers)
        assert any(event["kind"] == "workflow_resumed" for event in cutoff["timeline"])
    if "archive" in output:
        archived = output["archive"]
        assert fixture["marker"] in archived["content"]
        assert any(e["kind"] == "context_compacted" and e.get("prompt_tokens_after", 0) < e.get("prompt_tokens_before", 0)
                   for e in archived["timeline"])
        with sqlite3.connect((config.parent / "sessions.db").as_uri() + "?mode=ro", uri=True) as db:
            names = [row[0] for row in db.execute("SELECT name FROM tool_calls WHERE request_id=? ORDER BY id", (archived["id"],))]
        assert names == ["read_file", "read_tool_result"], names
    if "pass" in output:
        passed = output["pass"]
        suites = [row for row in logs if row["case"] != "cutoff"]
        assert sorted((row["case"], row["status"]) for row in suites) == [("integration", "PASS"), ("unit", "PASS")]
        assert all(row["result_id"] in passed["content"] for row in suites)
        assert passed["status"] in ("completed", "verification_required")
    write_json(case / ("report.json" if finished else "paused-report.json"),
               {"profile": profile, "app_pid": app_pid, "cases": output, "verifier_executions": logs})
    print("Verified the resumed failure without replay." if finished else f"Verified cutoff and saved workflow {cutoff['id']}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "verifier", "paused", "finished", "restore"))
    parser.add_argument("--case-dir", required=True, type=Path)
    parser.add_argument("--app-dir", type=Path, default=Path(os.environ.get("LOCALAPPDATA", Path.home())) / "InferenceBridge")
    parser.add_argument("--ib-pid", type=int)
    args = parser.parse_args()
    case = args.case_dir.resolve()
    config = args.app_dir.resolve() / "inference-bridge.toml"
    if args.step == "prepare":
        prepare(case, config)
    elif args.step == "verifier":
        verifier(case)
    elif args.step in ("paused", "finished"):
        if not args.ib_pid:
            parser.error("--ib-pid is required to verify the desktop restart")
        inspect(case, config, args.ib_pid, finished=args.step == "finished")
    elif args.step == "restore":
        installed = tomllib.loads((case / "qualification-config.toml").read_text(encoding="utf-8"))
        if tomllib.loads(config.read_text(encoding="utf-8-sig")) != installed:
            raise RuntimeError("IB settings changed during qualification. Restore only the temporary verifier and reply limit.")
        (case / "original-config.toml").replace(config)
        (case / "qualification-config.toml").unlink()


if __name__ == "__main__":
    main()
