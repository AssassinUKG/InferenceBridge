import assert from "node:assert/strict";
import test from "node:test";
import { positiveMetric, tokenTimingDetails } from "../src/lib/tokenMetrics.ts";

test("token statistics preserve zero acceptance and reject missing or invalid measurements", () => {
  assert.equal(positiveMetric(NaN), null);
  assert.equal(positiveMetric(Infinity), null);
  assert.equal(positiveMetric(0), null);
  assert.deepEqual(tokenTimingDetails(null), { millisecondsPerToken: null, draftAcceptance: null });
  assert.deepEqual(tokenTimingDetails({ predicted_per_second: 100, draft_n: 200, draft_n_accepted: 150 }), { millisecondsPerToken: 10, draftAcceptance: 0.75 });
  assert.equal(tokenTimingDetails({ draft_n: 10, draft_n_accepted: 0 }).draftAcceptance, 0);
  assert.equal(tokenTimingDetails({ draft_n: 0, draft_n_accepted: 0 }).draftAcceptance, null);
  assert.equal(tokenTimingDetails({ draft_n: 10, draft_n_accepted: 11 }).draftAcceptance, null);
});
