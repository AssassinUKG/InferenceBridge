//! Graders for the advanced benchmark. Generated JavaScript only sees JSON inputs.

use serde::Serialize;
use serde_json::{json, Value};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize)]
pub struct QualityCheck {
    pub name: String,
    pub passed: bool,
}

impl QualityCheck {
    pub fn new(name: &str, passed: bool) -> Self {
        Self {
            name: name.to_owned(),
            passed,
        }
    }
}

struct CodingCase {
    name: &'static str,
    input: Value,
    expected: Value,
}

fn case(name: &'static str, input: Value, expected: Value) -> CodingCase {
    CodingCase {
        name,
        input,
        expected,
    }
}

#[derive(Clone, Copy)]
pub enum CodingTask {
    Calendar,
    Ledger,
    Scheduler,
}

impl CodingTask {
    pub fn from_id(id: &str) -> Option<Self> {
        match id {
            "advanced_calendar" => Some(Self::Calendar),
            "advanced_ledger" => Some(Self::Ledger),
            "advanced_scheduler" => Some(Self::Scheduler),
            _ => None,
        }
    }

    fn cases(self) -> Vec<CodingCase> {
        match self {
            Self::Calendar => vec![
                calendar(
                    "Unsorted intervals across calendars",
                    [0, 60],
                    10,
                    json!([[[20, 28], [0, 10]], [[12, 18]]]),
                    json!([28, 38]),
                ),
                calendar(
                    "Touching intervals and earliest exact fit",
                    [0, 60],
                    10,
                    json!([[[10, 20], [20, 30]]]),
                    json!([0, 10]),
                ),
                calendar(
                    "Clip intervals at both ends",
                    [10, 40],
                    7,
                    json!([[[0, 12], [36, 66]], [[19, 23]]]),
                    json!([12, 19]),
                ),
                calendar(
                    "Merge chained overlaps",
                    [0, 80],
                    8,
                    json!([[[0, 11], [19, 33]], [[8, 17], [31, 42]]]),
                    json!([42, 50]),
                ),
                calendar(
                    "No qualifying gap",
                    [10, 30],
                    12,
                    json!([[[15, 23]]]),
                    Value::Null,
                ),
                calendar(
                    "Empty calendars fill the window",
                    [11, 24],
                    13,
                    json!([]),
                    json!([11, 24]),
                ),
                calendar(
                    "Last gap ends at the window boundary",
                    [0, 40],
                    11,
                    json!([[[0, 29]]]),
                    json!([29, 40]),
                ),
                calendar(
                    "Ignore outside intervals and merge duplicates",
                    [0, 40],
                    9,
                    json!([[[-20, -1], [40, 60], [8, 19], [8, 19]]]),
                    json!([19, 28]),
                ),
            ],
            Self::Ledger => vec![
                ledger(
                    "Apply transfers in order",
                    json!({"a":10,"b":4,"c":0}),
                    json!([["x", "a", "b", 6], ["y", "b", "c", 8]]),
                    json!({"a":4,"b":2,"c":8}),
                    json!([]),
                ),
                ledger(
                    "Ignore repeated successful ID with changed payload",
                    json!({"a":5,"b":0}),
                    json!([["x", "a", "b", 2], ["x", "a", "b", 3]]),
                    json!({"a":3,"b":2}),
                    json!([]),
                ),
                ledger(
                    "Rejected ID stays consumed after funding",
                    json!({"a":1,"b":9}),
                    json!([["x", "a", "b", 5], ["y", "b", "a", 7], ["x", "a", "b", 5]]),
                    json!({"a":8,"b":2}),
                    json!(["x"]),
                ),
                ledger(
                    "Missing account, self transfer, zero, and negative",
                    json!({"a":7,"b":4}),
                    json!([
                        ["z", "a", "c", 3],
                        ["a", "a", "a", 1],
                        ["y", "b", "a", 0],
                        ["b", "a", "b", -1]
                    ]),
                    json!({"a":7,"b":4}),
                    json!(["z", "a", "y", "b"]),
                ),
                ledger(
                    "Transfer entire balance then reject overdraft",
                    json!({"a":7,"b":0}),
                    json!([["first", "a", "b", 7], ["second", "a", "b", 1]]),
                    json!({"a":0,"b":7}),
                    json!(["second"]),
                ),
                ledger(
                    "No events preserve all accounts",
                    json!({"b":1,"a":0}),
                    json!([]),
                    json!({"a":0,"b":1}),
                    json!([]),
                ),
                ledger(
                    "Allow ordinary keys named like object properties",
                    json!({"constructor":5,"toString":0,"x":1}),
                    json!([
                        ["__proto__", "constructor", "toString", 2],
                        ["x", "x", "missing", 1]
                    ]),
                    json!({"constructor":3,"toString":2,"x":1}),
                    json!(["x"]),
                ),
                ledger(
                    "Keep rejection order and ignore rejected duplicate",
                    json!({"a":0,"b":3}),
                    json!([
                        ["s", "absent", "b", 1],
                        ["q", "a", "b", 1],
                        ["s", "b", "a", 2],
                        ["p", "b", "a", 2],
                        ["r", "a", "b", 1]
                    ]),
                    json!({"a":1,"b":2}),
                    json!(["s", "q"]),
                ),
            ],
            Self::Scheduler => vec![
                schedule(
                    "Diamond dependencies and parallel execution",
                    2,
                    json!([
                        ["d", 1, 0, ["b", "c"]],
                        ["b", 2, 0, ["a"]],
                        ["a", 2, 0, []],
                        ["c", 1, 0, ["a"]]
                    ]),
                    json!([["a", 0, 2], ["b", 2, 4], ["c", 2, 3], ["d", 4, 5]]),
                ),
                schedule(
                    "Pick lexicographically smallest ready IDs",
                    2,
                    json!([["z", 1, 0, []], ["a", 3, 0, []], ["m", 1, 1, []]]),
                    json!([["a", 0, 3], ["z", 0, 1], ["m", 1, 2]]),
                ),
                schedule(
                    "Wake at a release while a worker is busy",
                    2,
                    json!([["a", 10, 0, []], ["c", 1, 3, []], ["b", 2, 3, []]]),
                    json!([["a", 0, 10], ["b", 3, 5], ["c", 5, 6]]),
                ),
                schedule(
                    "Apply all simultaneous completions before choosing",
                    2,
                    json!([
                        ["a", 2, 0, []],
                        ["b", 2, 0, []],
                        ["d", 1, 0, ["a"]],
                        ["c", 1, 0, ["b"]]
                    ]),
                    json!([["a", 0, 2], ["b", 0, 2], ["c", 2, 3], ["d", 2, 3]]),
                ),
                schedule(
                    "Release tie with a newly satisfied dependency",
                    1,
                    json!([["b", 2, 0, []], ["a", 1, 2, []], ["c", 1, 0, ["b"]]]),
                    json!([["b", 0, 2], ["a", 2, 3], ["c", 3, 4]]),
                ),
                schedule(
                    "Detect a cycle despite independent work",
                    2,
                    json!([["a", 1, 0, ["b"]], ["b", 1, 3, ["a"]], ["c", 1, 5, []]]),
                    Value::Null,
                ),
                schedule(
                    "Reject a missing dependency",
                    3,
                    json!([["a", 2, 0, ["missing"]], ["b", 1, 0, []]]),
                    Value::Null,
                ),
                schedule(
                    "Empty workload finishes at time zero",
                    2,
                    json!([]),
                    json!([]),
                ),
            ],
        }
    }
}

fn calendar(
    name: &'static str,
    window: [i32; 2],
    duration: i32,
    busy: Value,
    expected: Value,
) -> CodingCase {
    case(
        name,
        json!({"window":window,"duration":duration,"busy":busy}),
        expected,
    )
}

fn ledger(
    name: &'static str,
    balances: Value,
    events: Value,
    expected_balances: Value,
    rejected: Value,
) -> CodingCase {
    case(
        name,
        json!({"balances":balances,"events":events}),
        json!({"balances":expected_balances,"rejected":rejected}),
    )
}

fn schedule(name: &'static str, workers: u32, jobs: Value, timeline: Value) -> CodingCase {
    let expected = match timeline.as_array() {
        Some(rows) => {
            json!({"finishedAt":rows.iter().filter_map(|row| row[2].as_u64()).max().unwrap_or(0),"timeline":timeline})
        }
        None => Value::Null,
    };
    case(name, json!({"workers":workers,"jobs":jobs}), expected)
}

pub fn visible_response(response: &str) -> &str {
    let response = response.trim();
    if response.starts_with("<think>") {
        response
            .split_once("</think>")
            .map_or("", |(_, text)| text.trim())
    } else {
        response
    }
}

fn javascript(response: &str) -> &str {
    let response = visible_response(response);
    if response.starts_with("```") {
        return response
            .split_once('\n')
            .and_then(|(_, rest)| rest.strip_suffix("```"))
            .map_or("", str::trim);
    }
    response
}

fn run_case(source: &str, fixture: &CodingCase) -> anyhow::Result<bool> {
    let runtime = rquickjs::Runtime::new()?;
    runtime.set_memory_limit(8 * 1024 * 1024);
    runtime.set_max_stack_size(128 * 1024);
    let deadline = Instant::now() + Duration::from_millis(250);
    runtime.set_interrupt_handler(Some(Box::new(move || Instant::now() >= deadline)));
    // No host functions, module loader, or pending asynchronous jobs are enabled.
    let context = rquickjs::Context::full(&runtime)?;
    let input = serde_json::to_vec(&fixture.input)?;
    let result = context.with(|ctx| -> rquickjs::Result<Option<String>> {
        let input = ctx.json_parse(input)?;
        ctx.eval::<(), _>(source)?;
        let solve: rquickjs::Function<'_> = ctx.eval("solve")?;
        let output: rquickjs::Value<'_> = solve.call((input,))?;
        ctx.json_stringify(output)?
            .map(|json| json.to_string())
            .transpose()
    })?;
    Ok(result
        .and_then(|json| serde_json::from_str::<Value>(&json).ok())
        .as_ref()
        == Some(&fixture.expected))
}

pub fn grade_code(task: CodingTask, response: &str) -> Vec<QualityCheck> {
    let source = javascript(response);
    task.cases()
        .into_iter()
        .map(|fixture| {
            let passed = !source.is_empty()
                && source.len() <= 64 * 1024
                && run_case(source, &fixture).unwrap_or(false);
            QualityCheck::new(fixture.name, passed)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_real_code_against_hidden_cases_in_isolation() {
        let answer = "<think>reasoning</think>\n```javascript\nfunction solve({window: [a,b], duration, busy}) { const spans = busy.flat().sort((a,b)=>a[0]-b[0]); for (const [s,e] of spans) { if (s >= b) break; if (s-a >= duration) return [a,a+duration]; a=Math.max(a,e); } return b-a >= duration ? [a,a+duration] : null; }\n```";
        let checks = grade_code(CodingTask::Calendar, answer);
        assert_eq!(checks.len(), 8);
        assert!(checks.iter().all(|check| check.passed));
        assert!(
            !grade_code(CodingTask::Calendar, "function solve() {return null;}")
                .iter()
                .all(|check| check.passed)
        );
    }

    #[test]
    fn has_no_host_access_and_interrupts_infinite_loops() {
        let fixture = case("guard", Value::Null, json!(true));
        assert!(run_case("function solve() { return typeof fetch === 'undefined' && typeof process === 'undefined' && typeof require === 'undefined'; }", &fixture).unwrap());
        assert!(run_case("function solve() { while (true) {} }", &fixture).is_err());
    }
}
