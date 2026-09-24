# InferenceBridge — pre-header cancellation ownership

The HelixClaw incident on 2026-09-12 exposed two independent defects. HelixClaw's prose detector
unnecessarily regenerated an ordinary guild message. InferenceBridge retained a cancelled API
generation as running, despite zero active/queued requests and an idle llama-server slot.

IB's GenerationDropGuard was constructed after awaiting upstream response headers and, for the
native proxy, inside a lazily polled body stream. Early handler cancellation or dropping an
unpolled response therefore had no cleanup owner. The guard is now constructed before the first
upstream await and moved into the returned stream. Native terminal transitions finish before
disarming the guard. Cleanup remains request-scoped and must not cancel a newer generation.

Six fake-backend cancellation tests qualify header-wait cancellation, explicit token cancellation,
unpolled response bodies, midstream drop with a newer sibling, connection failure and both buffered
capture formats. All six pass. Test-only support paths are isolated from live session databases.

The full Rust suite reports 351 passes and five failures outside this cancellation change:

- native_compaction_evicts_whole_oldest_turn
- native_qwen35_body_preserves_structured_messages_and_sampler_precedence
- emits_reasoning_tool_and_visible_events_for_hermes_output
- streaming_parser_waits_for_split_tool_call_boundary
- unknown_event_preserves_unparsed_control_text

These were not weakened or skipped. The full suite is not green. No sampling/model/profile
settings or frontend behavior were changed. Cross-app deployment evidence is kept in
HelixClaw/docs/evidence/hc-ar-086-chat-and-ib-cancellation-2026-09-12.md.

The release backend was rebuilt and restarted on 2026-09-12. A live local request cancelled its
own connection after 150 ms, before headers: request `327b2d07-3dc6-4ca6-8fe9-fb5105078629`
became `disconnected` with zero output, no active generation, and zero active/queued requests.
No global cancel was used. The rebuilt HelixClaw also delivered its isolated guild-message test
with one model call and zero retries, preserving the existing RVN profile.
