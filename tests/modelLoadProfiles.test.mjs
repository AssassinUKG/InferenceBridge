import assert from "node:assert/strict";
import test from "node:test";

import {
  defaultMtpSettings,
  defaultRecommendedLoadPreset,
  describePromptRendering,
  isTessQwenModel,
  matchRecommendedLoadPreset,
  mtpCompanionValidationError,
  mtpLoadMode,
  OFFICIAL_SETTING_OPTIONS,
  officialPresetForDepth,
  readSamplingSettings,
  recommendedContextForModel,
  recommendedLoadPresets,
  replaceSamplingArgs,
  samplingArgsMatch,
  speculationTypeIsEnabled,
  stripStaleThinkingKwargs,
} from "../src/lib/modelLoadProfiles.ts";

const tess = (extra = {}) => ({
  filename: "Tess-4-27B-Q4_K_M.gguf",
  family: "Generic",
  gguf_architecture: "qwen35",
  context_window: 262_144,
  max_context_window: 262_144,
  supports_reasoning: true,
  supports_tools: true,
  supports_parallel_tools: true,
  supports_vision: true,
  has_chat_template: true,
  hf_repo: "migtissera/Tess-4-27B-GGUF",
  ...extra,
});

test("Tess and qwen35 metadata activate the mode-aware profile", () => {
  assert.equal(isTessQwenModel(tess({ gguf_architecture: null })), true);
  assert.equal(isTessQwenModel(tess({ filename: "renamed.gguf" })), true);
  assert.equal(isTessQwenModel(tess({ filename: "llama.gguf", family: "Llama", gguf_architecture: "llama" })), false);
});

test("Qwen3.8 filenames activate the unified recommended profile", () => {
  assert.equal(
    isTessQwenModel(tess({ filename: "Qwen3.8-27B-Q4_K_M.gguf", family: "Qwen3", gguf_architecture: "qwen35" })),
    true,
  );
});

test("fresh Qwen3.8 defaults to the approved serial Agent Stability profile at 35K", () => {
  const profile = defaultRecommendedLoadPreset(tess({ filename: "Qwen3.8-27B-Q4_K_M.gguf" }));
  assert.ok(profile);
  assert.equal(profile.id, "agent-stability");
  assert.equal(profile.reasoningMode, "off");
  assert.equal(profile.contextSize, 35_000);
  assert.equal(profile.parallelSlots, 1);
  assert.deepEqual(profile.sampling, {
    temperature: 0.1,
    topP: 0.95,
    topK: 20,
    minP: 0,
    presencePenalty: 0,
    repeatPenalty: 1,
  });
  assert.equal(recommendedContextForModel(tess(), 262_144), 35_000);
});

test("older unified Qwen and Tess models retain the Direct default", () => {
  assert.equal(defaultRecommendedLoadPreset(tess())?.id, "tools-direct");
  assert.equal(
    defaultRecommendedLoadPreset(tess({ filename: "Qwen3.6-27B-Q4_K_M.gguf" }))?.id,
    "tools-direct",
  );
});

test("all four Tess sampler modes retain their agreed values", () => {
  const profiles = Object.fromEntries(recommendedLoadPresets(tess()).map((item) => [item.id, item]));
  assert.deepEqual(profiles["general-thinking"].sampling, {
    temperature: 1,
    topP: 0.95,
    topK: 20,
    minP: 0,
    presencePenalty: 0,
    repeatPenalty: 1,
  });
  assert.equal(profiles["general-thinking"].reasoningMode, "on");
  assert.deepEqual(profiles["precise-coding"].sampling, {
    temperature: 0.6,
    topP: 0.95,
    topK: 20,
    minP: 0,
    presencePenalty: 0,
    repeatPenalty: 1,
  });
  assert.equal(profiles["precise-coding"].reasoningMode, "on");
  assert.deepEqual(profiles["agent-stability"].sampling, {
    temperature: 0.1,
    topP: 0.95,
    topK: 20,
    minP: 0,
    presencePenalty: 0,
    repeatPenalty: 1,
  });
  assert.equal(profiles["agent-stability"].reasoningMode, "off");
  assert.equal(profiles["agent-stability"].parallelSlots, 1);
});

test("reasoning depth choices map to the intended official profiles", () => {
  assert.deepEqual(
    OFFICIAL_SETTING_OPTIONS.map(({ id, presetId }) => [id, presetId]),
    [
      ["deep", "general-thinking"],
      ["balanced", "precise-coding"],
      ["direct", "tools-direct"],
      ["agent", "agent-stability"],
    ],
  );
  assert.equal(officialPresetForDepth(tess(), "deep")?.reasoningMode, "on");
  assert.equal(officialPresetForDepth(tess(), "direct")?.reasoningMode, "off");
});

test("sampler health recognizes a complete official launch profile", () => {
  const profile = officialPresetForDepth(tess(), "balanced");
  assert.ok(profile);
  const args = replaceSamplingArgs(["--flash-attn"], profile.sampling);
  assert.equal(matchRecommendedLoadPreset(tess(), args, "on")?.id, "precise-coding");
  assert.equal(matchRecommendedLoadPreset(tess(), ["--temp", "0.2"], "on"), null);
});

test("applying a sampler replaces stale sampler flags and preserves unrelated launch args", () => {
  const profile = defaultRecommendedLoadPreset(tess({ filename: "Qwen3.8-27B-Q4_K_M.gguf" }));
  assert.ok(profile);
  const args = replaceSamplingArgs(
    ["--flash-attn", "--temp", "0.2", "--top-p=0.4", "--repeat-penalty", "1.2"],
    profile.sampling,
  );

  assert.equal(args.includes("--flash-attn"), true);
  assert.equal(args.includes("0.2"), false);
  assert.equal(samplingArgsMatch(args, profile.sampling), true);
  assert.deepEqual(readSamplingSettings(args), {
    temperature: 0.1,
    topP: 0.95,
    topK: 20,
    minP: 0,
    presencePenalty: 0,
    repeatPenalty: 1,
  });
});

test("legacy thinking kwargs are removed without discarding unrelated template options", () => {
  assert.deepEqual(
    stripStaleThinkingKwargs('{"enable_thinking":true,"preserve_thinking":false,"custom":"ok"}'),
    { value: '{"preserve_thinking":false,"custom":"ok"}', removed: true },
  );
  assert.deepEqual(stripStaleThinkingKwargs('{"enable_thinking":false}'), { value: "", removed: true });
  assert.deepEqual(stripStaleThinkingKwargs("{invalid"), { value: "{invalid", removed: false });
});

test("explicit speculative decoding sentinels remain disabled", () => {
  assert.equal(speculationTypeIsEnabled("draft-mtp"), true);
  assert.equal(speculationTypeIsEnabled("draft-dflash"), true);
  assert.equal(speculationTypeIsEnabled("disabled"), false);
  assert.equal(speculationTypeIsEnabled("off"), false);
  assert.equal(speculationTypeIsEnabled("none"), false);
  assert.equal(speculationTypeIsEnabled(""), false);
});

test("easy MTP modes distinguish built-in prediction heads from companions", () => {
  assert.equal(mtpLoadMode(false, ""), "off");
  assert.equal(mtpLoadMode(true, ""), "self");
  assert.equal(mtpLoadMode(true, "C:\\models\\mtp-Qwen3.8-27B-Q4_0.gguf"), "companion");
});

test("verified native MTP defaults to safe self-MTP depth two", () => {
  assert.deepEqual(defaultMtpSettings(true), {
    speculativeEnabled: true,
    draftModelPath: "",
    specType: "draft-mtp",
    specDraftNMax: 2,
  });
  assert.deepEqual(defaultMtpSettings(false), {
    speculativeEnabled: false,
    draftModelPath: "",
    specType: "draft-mtp",
    specDraftNMax: 0,
  });
});

test("Qwen3.8 companion validation requires the exact MTP family and size", () => {
  const target = "Qwen3.8-27B-Q4_K_M.gguf";
  assert.equal(
    mtpCompanionValidationError(target, "C:\\models\\mtp-Qwen3.8-27B-Q4_0.gguf"),
    null,
  );
  assert.match(
    mtpCompanionValidationError(target, "C:\\models\\Qwen3.8-27B-Q4_K_M.gguf"),
    /MTP-only companion/,
  );
  assert.match(
    mtpCompanionValidationError(target, "C:\\models\\mtp-Qwen3.6-27B-Q4_0.gguf"),
    /Qwen3.8 requires/,
  );
  assert.match(
    mtpCompanionValidationError(target, "C:\\models\\mtp-Qwen3.8-9B-Q4_0.gguf"),
    /27B/,
  );
});

test("effective prompt rendering identifies the embedded GGUF source truthfully", () => {
  assert.deepEqual(
    describePromptRendering(tess(), {
      templateMode: "builtin",
      templateName: "",
      customTemplatePath: "",
      useJinja: true,
    }),
    { label: "Embedded GGUF Jinja", source: "gguf:embedded-jinja", effective: true },
  );
  assert.equal(
    describePromptRendering(tess(), {
      templateMode: "builtin",
      templateName: "",
      customTemplatePath: "",
      useJinja: false,
    }).effective,
    false,
  );
});
