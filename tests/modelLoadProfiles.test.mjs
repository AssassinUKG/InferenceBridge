import assert from "node:assert/strict";
import test from "node:test";

import {
  automaticModelGenerationPriority,
  defaultMtpSettings,
  defaultRecommendedLoadPreset,
  describePromptRendering,
  isQwen38FlashNextModel,
  isQwen38Model,
  isRvnQwen38UnrestrictedQ4,
  isTessQwenModel,
  matchRecommendedLoadPreset,
  modelPreference,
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

test("3090 unrestricted profile is offered only for the validated RVN Q4 file", () => {
  assert.equal(isRvnQwen38UnrestrictedQ4({ filename: "RVN-Q4_K_M-multilingual-mtp.gguf", hf_repo: "0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF" }), true);
  assert.equal(isRvnQwen38UnrestrictedQ4({ filename: "RVN-Q5_K_M-multilingual-mtp.gguf", hf_repo: null }), false);
  assert.equal(isRvnQwen38UnrestrictedQ4({ filename: "RVN-Q4_K_M-multilingual-mtp.gguf", hf_repo: "another/repo" }), false);
});

test("RVN uses its measured MTP x3 default while other conversions retain x2", () => {
  const rvn = { filename: "RVN-Q4_K_M-multilingual-mtp.gguf", hf_repo: null };
  assert.equal(defaultMtpSettings(true, rvn).specDraftNMax, 3);
  assert.equal(defaultMtpSettings(false, rvn).specDraftNMax, 0);
  assert.equal(defaultMtpSettings(true, { ...rvn, filename: "RVN-Q5_K_M-multilingual-mtp.gguf" }).specDraftNMax, 2);
  assert.equal(defaultMtpSettings(true, { ...rvn, filename: "Qwen3.8-27B-UD-Q4_K_M.gguf" }).specDraftNMax, 2);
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

test("Qwen3.8 27B quality and long-context quants receive VRAM-aware context defaults", () => {
  const quality = tess({
    filename: "Qwen3.8-27B-Uncensored-Q5_K_M.gguf",
    hf_repo: "JonathanColetti/Qwen3.8-27B-Uncensored-GGUF",
  });
  const qualityPerfect = tess({
    filename: "Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q5_K_P.gguf",
    hf_repo: "HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF",
  });
  const longContext = tess({
    filename: "Qwen3.8-27B-Uncensored-IQ4_XS.gguf",
    hf_repo: "JonathanColetti/Qwen3.8-27B-Uncensored-GGUF",
  });

  assert.equal(recommendedContextForModel(quality, 262_144), 16_384);
  assert.equal(defaultRecommendedLoadPreset(quality)?.contextSize, 16_384);
  assert.equal(recommendedContextForModel(qualityPerfect, 262_144), 16_384);
  assert.equal(defaultRecommendedLoadPreset(qualityPerfect)?.contextSize, 16_384);
  assert.equal(recommendedContextForModel(longContext, 262_144), 65_536);
  assert.equal(defaultRecommendedLoadPreset(longContext)?.contextSize, 65_536);
});

test("RVN unrestricted artifacts retain Qwen3.8 agent defaults despite their short filenames", () => {
  const model = tess({
    filename: "RVN-Q4_K_M-multilingual-mtp.gguf",
    hf_repo: "0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF",
  });
  assert.equal(isQwen38Model(model), true);
  assert.equal(defaultRecommendedLoadPreset(model)?.id, "agent-stability");

  const copiedWithoutMetadata = { ...model, hf_repo: null };
  assert.equal(isQwen38Model(copiedWithoutMetadata), true);
  assert.equal(defaultRecommendedLoadPreset(copiedWithoutMetadata)?.id, "agent-stability");
});

test("aligned Unsloth Qwen3.8 is the normal default and RVN stays the unrestricted alternative", () => {
  const unsloth = tess({
    filename: "Qwen3.8-27B-UD-Q4_K_M.gguf",
    hf_repo: "unsloth/Qwen3.8-27B-GGUF",
  });
  const alignedFallback = tess({
    filename: "Qwen3.8-27B-Q4_K_M.gguf",
    hf_repo: "lmstudio-community/Qwen3.8-27B-GGUF",
  });
  const unrestricted = tess({
    filename: "RVN-Q4_K_M-multilingual-mtp.gguf",
    hf_repo: "0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF",
  });

  assert.equal(modelPreference(unsloth).kind, "aligned-default");
  assert.equal(modelPreference(unsloth).label, "Default");
  assert.equal(modelPreference(alignedFallback).kind, "aligned-fallback");
  assert.equal(modelPreference(alignedFallback).label, "Standard");
  assert.doesNotMatch(modelPreference(alignedFallback).detail, /until .*installed/i);
  assert.match(modelPreference(unsloth).detail, /Unsloth UD-Q4_K_M/);
  assert.equal(modelPreference(unrestricted).kind, "unrestricted");
  assert.ok(modelPreference(unsloth).scoreBoost > modelPreference(alignedFallback).scoreBoost);
  assert.ok(modelPreference(alignedFallback).scoreBoost > modelPreference(unrestricted).scoreBoost);
});

test("automatic model selection always prefers Qwen3.8 over older Qwen generations", () => {
  const qwen38 = tess({
    filename: "Qwen3.8-27B-UD-Q4_K_M.gguf",
    hf_repo: "unsloth/Qwen3.8-27B-GGUF",
  });
  const qwen37 = tess({ filename: "Qwen3.7-27B-Q8_0.gguf", hf_repo: null });
  const qwen36 = tess({ filename: "Qwen3.6-27B-Q8_0.gguf", hf_repo: null });

  assert.ok(automaticModelGenerationPriority(qwen38) > automaticModelGenerationPriority(qwen37));
  assert.ok(automaticModelGenerationPriority(qwen38) > automaticModelGenerationPriority(qwen36));
});

test("Flash-Next remains discoverable but never replaces dense Qwen3.8 on a desktop default", () => {
  const dense = tess({
    filename: "Qwen3.8-27B-UD-Q4_K_M.gguf",
    hf_repo: "unsloth/Qwen3.8-27B-GGUF",
  });
  const flashNext = tess({
    filename: "Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf",
    hf_repo: "unsloth/Qwen3.8-Flash-Next-GGUF",
  });

  assert.equal(isQwen38FlashNextModel(flashNext), true);
  assert.equal(isQwen38FlashNextModel(dense), false);
  assert.equal(modelPreference(flashNext).kind, "experimental");
  assert.ok(automaticModelGenerationPriority(dense) > automaticModelGenerationPriority(flashNext));
  assert.ok(automaticModelGenerationPriority(flashNext) > automaticModelGenerationPriority(tess()));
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

test("native MTP defaults on only when prediction heads are verified", () => {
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
