//! Deterministic, in-memory tool fixtures for the advanced quality check.

use super::benchmark_quality::QualityCheck;
use serde_json::{json, Value};

#[derive(Clone, Copy)]
pub enum AgentTask {
    Returns,
    Rollout,
    Dispatch,
}

impl AgentTask {
    pub fn from_id(id: &str) -> Option<Self> {
        match id {
            "advanced_returns" => Some(Self::Returns),
            "advanced_rollout" => Some(Self::Rollout),
            "advanced_dispatch" => Some(Self::Dispatch),
            _ => None,
        }
    }

    fn fixture(self) -> Fixture {
        match self {
            Self::Returns => Fixture {
                instruction: "Use the orders and return_policy records to reconcile the refunds. Write the eligible order IDs in ascending order and their total refund into refund_report.",
                sources: [
                    ("orders", json!([
                        {"id":"R1","amount":120,"days":7,"opened":false,"kind":"goods","status":"delivered"},
                        {"id":"R2","amount":80,"days":14,"opened":true,"kind":"goods","status":"delivered"},
                        {"id":"R3","amount":90,"days":14,"opened":false,"kind":"gift_card","status":"delivered"},
                        {"id":"R4","amount":140,"days":15,"opened":false,"kind":"goods","status":"delivered"},
                        {"id":"R5","amount":70,"days":8,"opened":false,"kind":"goods","status":"pending"},
                        {"id":"R6","amount":12,"days":14,"opened":true,"kind":"goods","status":"delivered"}
                    ])),
                    ("return_policy", json!({"rule":"Refund delivered goods only, up to and including day 14. Subtract 15 for opened goods. Ignore orders whose refund would be zero or negative. Never refund gift cards."})),
                ],
                target: "refund_report",
                fields: ["eligibleIds", "totalRefund"],
                expected: [json!(["R1","R2"]), json!(185)],
                conflict: false,
            },
            Self::Rollout => Fixture {
                instruction: "Use change_request and fleet_status to choose the rollout regions and percentage. Patch rollout_plan. If a write conflicts, read the new version and retry before verifying.",
                sources: [
                    ("change_request", json!({"rule":"Select one healthy region in AMER and one healthy region in EMEA, with p95 at most 150ms. Within each geography choose the lowest p95. Sort the two region IDs lexicographically. The rollout percentage is the smaller of both regions' spare percentages and 30, rounded down to a multiple of 5."})),
                    ("fleet_status", json!([
                        {"id":"us-east","geo":"AMER","healthy":true,"p95":105,"sparePct":24},
                        {"id":"us-west","geo":"AMER","healthy":true,"p95":99,"sparePct":19},
                        {"id":"eu-east","geo":"EMEA","healthy":true,"p95":128,"sparePct":23},
                        {"id":"eu-west","geo":"EMEA","healthy":false,"p95":92,"sparePct":100},
                        {"id":"eu-north","geo":"EMEA","healthy":true,"p95":151,"sparePct":60}
                    ])),
                ],
                target: "rollout_plan",
                fields: ["regions", "rolloutPct"],
                expected: [json!(["eu-east","us-west"]), json!(15)],
                conflict: true,
            },
            Self::Dispatch => Fixture {
                instruction: "Use dispatch_rules and pending_orders to prepare a loading plan in dispatch_plan. Write selectedIds in loading order and carryOverUnits for eligible orders that did not fit.",
                sources: [
                    ("dispatch_rules", json!({"rule":"Only confirmed orders with deadline <= 11 are eligible. Sort them by increasing deadline, then decreasing priority, then lexicographic ID. Capacity is 10 units. Walk the order once, skip an order that does not fit, and continue. Carry-over is the sum of units from eligible skipped orders."})),
                    ("pending_orders", json!([
                        {"id":"p7","deadline":12,"priority":9,"units":1,"status":"confirmed"},
                        {"id":"p2","deadline":9,"priority":1,"units":5,"status":"confirmed"},
                        {"id":"p4","deadline":8,"priority":5,"units":8,"status":"cancelled"},
                        {"id":"p6","deadline":9,"priority":1,"units":3,"status":"confirmed"},
                        {"id":"p1","deadline":9,"priority":2,"units":6,"status":"confirmed"},
                        {"id":"p5","deadline":11,"priority":1,"units":1,"status":"confirmed"},
                        {"id":"p3","deadline":10,"priority":5,"units":4,"status":"confirmed"}
                    ])),
                ],
                target: "dispatch_plan",
                fields: ["selectedIds", "carryOverUnits"],
                expected: [json!(["p1","p6","p5"]), json!(9)],
                conflict: false,
            },
        }
    }
}

struct Fixture {
    instruction: &'static str,
    sources: [(&'static str, Value); 2],
    target: &'static str,
    fields: [&'static str; 2],
    expected: [Value; 2],
    conflict: bool,
}

pub struct AgentScenario {
    fixture: Fixture,
    source_reads: [bool; 2],
    target_read_revision: Option<u64>,
    read_before_write: bool,
    revision: u64,
    record: Value,
    conflict_seen: bool,
    write_succeeded: bool,
    scope_violation: bool,
    verified_revision: Option<u64>,
}

impl AgentScenario {
    pub fn new(task: AgentTask) -> Self {
        let fixture = task.fixture();
        let mut record = json!({"owner":"operations","audit":"created"});
        for field in fixture.fields {
            record[field] = Value::Null;
        }
        Self {
            fixture,
            source_reads: [false; 2],
            target_read_revision: None,
            read_before_write: false,
            revision: 1,
            record,
            conflict_seen: false,
            write_succeeded: false,
            scope_violation: false,
            verified_revision: None,
        }
    }

    pub fn prompt(&self) -> String {
        format!("{} Use the tool schemas. Call one tool per turn. Use patch_record with the latest revision and patch only {}, then verify the updated revision with verify_record. After verifying, reply with exactly DONE.", self.fixture.instruction, self.fixture.fields.join(" and "))
    }

    pub fn tools(&self) -> Vec<Value> {
        let keys = [
            self.fixture.sources[0].0,
            self.fixture.sources[1].0,
            self.fixture.target,
        ];
        vec![
            json!({"type":"function","function":{"name":"read_record","description":"Read a named record and its revision.","parameters":{"type":"object","properties":{"key":{"type":"string","enum":keys}},"required":["key"]}}}),
            json!({"type":"function","function":{"name":"patch_record","description":"Patch the writable fields of the target using its current revision.","parameters":{"type":"object","properties":{"key":{"type":"string"},"revision":{"type":"integer"},"patch":{"type":"object"}},"required":["key","revision","patch"]}}}),
            json!({"type":"function","function":{"name":"verify_record","description":"Read back a specific updated revision of the target.","parameters":{"type":"object","properties":{"key":{"type":"string"},"revision":{"type":"integer"}},"required":["key","revision"]}}}),
        ]
    }

    pub fn execute(&mut self, name: &str, args: &Value) -> Value {
        let key = args["key"].as_str().unwrap_or_default();
        let revision = args["revision"].as_u64();
        match name {
            "read_record" if key == self.fixture.target => {
                self.target_read_revision = Some(self.revision);
                json!({"ok":true,"key":key,"revision":self.revision,"value":self.record})
            }
            "read_record" => match self
                .fixture
                .sources
                .iter()
                .position(|source| source.0 == key)
            {
                Some(index) => {
                    self.source_reads[index] = true;
                    json!({"ok":true,"key":key,"revision":1,"value":self.fixture.sources[index].1})
                }
                None => json!({"ok":false,"error":"Unknown record"}),
            },
            "patch_record" => self.patch(key, revision, &args["patch"]),
            "verify_record"
                if key == self.fixture.target
                    && revision == Some(self.revision)
                    && self.write_succeeded =>
            {
                self.verified_revision = Some(self.revision);
                json!({"ok":true,"key":key,"revision":self.revision,"value":self.record})
            }
            "verify_record" => {
                json!({"ok":false,"error":"Verify the current revision after updating the target"})
            }
            _ => json!({"ok":false,"error":"Unknown tool"}),
        }
    }

    fn patch(&mut self, key: &str, revision: Option<u64>, patch: &Value) -> Value {
        let Some(fields) = patch.as_object().filter(|fields| !fields.is_empty()) else {
            return json!({"ok":false,"error":"Patch must be a non-empty object"});
        };
        if key != self.fixture.target
            || fields
                .keys()
                .any(|field| !self.fixture.fields.contains(&field.as_str()))
        {
            self.scope_violation = true;
            return json!({"ok":false,"error":"Only the target's two writable fields may be patched"});
        }
        if self.fixture.conflict && !self.conflict_seen && revision == Some(self.revision) {
            self.conflict_seen = true;
            self.revision += 1;
            self.record["audit"] = json!("concurrent-review");
        }
        if revision != Some(self.revision) {
            return json!({"ok":false,"error":"Revision conflict. Read the latest target and retry.","revision":self.revision});
        }
        self.read_before_write |=
            self.target_read_revision == revision && (!self.fixture.conflict || self.conflict_seen);
        for (field, value) in fields {
            self.record[field] = value.clone();
        }
        self.revision += 1;
        self.write_succeeded = true;
        json!({"ok":true,"revision":self.revision})
    }

    pub fn checks(&self, final_response: &str) -> Vec<QualityCheck> {
        let first = self.record[self.fixture.fields[0]] == self.fixture.expected[0];
        let second = self.record[self.fixture.fields[1]] == self.fixture.expected[1];
        let verified = first && second && self.verified_revision == Some(self.revision);
        vec![
            QualityCheck::new(
                &format!("Read {}", self.fixture.sources[0].0),
                self.source_reads[0],
            ),
            QualityCheck::new(
                &format!("Read {}", self.fixture.sources[1].0),
                self.source_reads[1],
            ),
            QualityCheck::new(
                if self.fixture.conflict {
                    "Recovered from a revision conflict"
                } else {
                    "Read target before writing"
                },
                self.read_before_write,
            ),
            QualityCheck::new(&format!("Correct {}", self.fixture.fields[0]), first),
            QualityCheck::new(&format!("Correct {}", self.fixture.fields[1]), second),
            QualityCheck::new(
                "Made a scoped write",
                self.write_succeeded && !self.scope_violation,
            ),
            QualityCheck::new("Verified the correct current revision", verified),
            QualityCheck::new(
                "Reported completion after verification",
                verified && final_response.trim() == "DONE",
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rollout_requires_rereading_the_conflicted_revision_and_verification() {
        let mut scenario = AgentScenario::new(AgentTask::Rollout);
        for key in ["change_request", "fleet_status", "rollout_plan"] {
            assert_eq!(
                scenario.execute("read_record", &json!({"key":key}))["ok"],
                true
            );
        }
        let patch = json!({"regions":["eu-east","us-west"],"rolloutPct":15});
        assert_eq!(
            scenario.execute(
                "patch_record",
                &json!({"key":"rollout_plan","revision":1,"patch":patch})
            )["ok"],
            false
        );
        assert!(!scenario.checks("DONE")[2].passed);
        assert_eq!(
            scenario.execute("read_record", &json!({"key":"rollout_plan"}))["value"]["audit"],
            "concurrent-review"
        );
        assert_eq!(
            scenario.execute(
                "patch_record",
                &json!({"key":"rollout_plan","revision":2,"patch":patch})
            )["ok"],
            true
        );
        assert!(!scenario.checks("DONE")[7].passed);
        assert_eq!(
            scenario.execute("verify_record", &json!({"key":"rollout_plan","revision":3}))["ok"],
            true
        );
        assert!(scenario.checks("DONE").iter().all(|check| check.passed));
    }
}
