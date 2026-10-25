import assert from "node:assert/strict";
import test from "node:test";

import {
  HUB_DETAIL_MIN_WIDTH,
  HUB_LIST_MIN_WIDTH,
  HUB_SEPARATOR_WIDTH,
  adjustHubListWidthByKeyboard,
  assessQuantFit,
  chooseRecommendedQuant,
  clampHubListWidth,
  defaultHubListWidth,
  isSmallQuant,
  isAuxiliaryQuant,
  localLoadPresetEligible,
  modelHubRecommendationScore,
  quantQualityLabel,
  resizeHubListWidth,
} from "../src/lib/modelHubLayout.ts";

const quant = (name, extra = {}) => ({ quant: name, filename: `${name}.gguf`, ...extra });

test("a generic Q4_K is recommended ahead of Q6_K", () => {
  const q6 = quant("Q6_K");
  const q4 = quant("Q4_K");
  assert.equal(chooseRecommendedQuant([q6, q4]), q4);
});

test("Q4_K_M is the preferred balanced quant", () => {
  const q5 = quant("Q5_K_M");
  const q4 = quant("q4-k-m");
  const q4Generic = quant("Q4_K");
  assert.equal(chooseRecommendedQuant([q5, q4Generic, q4]), q4);
});

test("Flash-Next repositories prefer their published Q4_K_XL over full precision", () => {
  const bf16 = quant("BF16", { size_bytes: 250 * 1024 ** 3 });
  const xl = quant("UD-Q4_K_XL", { size_bytes: 111 * 1024 ** 3 });
  assert.equal(chooseRecommendedQuant([bf16, xl]), xl);
});

test("installation state does not influence the recommendation", () => {
  const installedQ4 = quant("Q4_K_M", { installed: true });
  const availableQ6 = quant("Q6_K", { installed: false });
  assert.equal(chooseRecommendedQuant([availableQ6, installedQ4]), installedQ4);
  assert.equal(chooseRecommendedQuant([]), null);
});

test("draft-only GGUF is not recommended over a main model", () => {
  const draft = { quant: "Q8_0", filename: "OrcaCyber-Nano-1.0-AI-Defense-DFlash2-Q8_0.gguf", size_bytes: 2_056_414_112 };
  const main = { quant: "15.7G", filename: "OrcaCyber-Nano-1.0-AI-Defense-Mix-15.7G.gguf", size_bytes: 15_695_148_832 };
  assert.equal(isAuxiliaryQuant(draft), true);
  assert.equal(isAuxiliaryQuant(main), false);
  assert.equal(chooseRecommendedQuant([draft, main]), main);
  assert.equal(quantQualityLabel(draft), "Speculative draft companion");
  assert.equal(isSmallQuant(draft), false);
});

test("24 GB GPU recommends the larger custom main build; 16 GB the smaller", () => {
  const draft = { quant: "Q8_0", filename: "OrcaCyber-DFlash2-Q8_0.gguf", size_bytes: 2_056_414_112 };
  const smaller = { quant: "13G", filename: "OrcaCyber-Mix-13G.gguf", size_bytes: 12_993_304_352 };
  const larger = { quant: "15.7G", filename: "OrcaCyber-Mix-15.7G.gguf", size_bytes: 15_695_148_832 };
  assert.equal(chooseRecommendedQuant([draft, smaller, larger], 24 * 1024), larger);
  assert.equal(chooseRecommendedQuant([draft, smaller, larger], 16 * 1024), smaller);
});

test("quant guidance explains common quality tiers", () => {
  assert.equal(quantQualityLabel(quant("Q4_K_M")), "Balanced quality and size");
  assert.equal(quantQualityLabel(quant("Q8_0")), "Highest quantized quality");
  assert.equal(quantQualityLabel(quant("IQ2_XXS")), "Minimum memory");
  assert.equal(quantQualityLabel(quant("BF16")), "Maximum fidelity");
  assert.equal(quantQualityLabel(quant("UD-Q4_K_M")), "Balanced quality and size");
});

test("GPU fit guidance keeps headroom for context", () => {
  const comfortable = quant("Q4_K_M", { size_bytes: 4 * 1024 ** 3 });
  const tight = quant("Q8_0", { size_bytes: 21 * 1024 ** 3 });
  const spill = quant("F16", { size_bytes: 28 * 1024 ** 3 });

  assert.equal(assessQuantFit(comfortable, 24 * 1024).label, "Comfortable GPU fit");
  assert.equal(assessQuantFit(tight, 24 * 1024).label, "Tight at large context");
  assert.equal(assessQuantFit(spill, 24 * 1024).label, "RAM spill likely");
});

test("Flash-Next is rejected by the RTX 3090 host-memory fit gate", () => {
  const flashNextQ4 = quant("UD-Q4_K_XL", { size_bytes: 111 * 1024 ** 3 });
  const fit = assessQuantFit(flashNextQ4, 24 * 1024, 64 * 1024);
  assert.equal(fit.label, "Does not fit this PC");
  assert.equal(localLoadPresetEligible(flashNextQ4, 24 * 1024, 64 * 1024), false);
});

test("small-model filtering requires a known file at or below the limit", () => {
  assert.equal(isSmallQuant(quant("Q8_0", { size_bytes: 278 * 1024 ** 2 })), true);
  assert.equal(isSmallQuant(quant("Q4_K_M", { size_gb: 4.01 })), false);
  assert.equal(isSmallQuant(quant("Q4_K_M")), false);
});

test("Hub recommendations prefer established fitting Unsloth chat models over fresh utility repos", () => {
  const unsloth = {
    id: "unsloth/Qwen3.8-27B-GGUF",
    name: "Qwen3.8 27B",
    author: "unsloth",
    downloads: 7_000_000,
    likes: 3_000,
    tags: ["conversational", "text-generation", "agentic-coding"],
    pipeline_tag: "text-generation",
    quants: [quant("UD-Q4_K_M", { size_bytes: 16.5 * 1024 ** 3 })],
  };
  const bootstrap = {
    id: "patdev/k3-a40-bootstrap",
    name: "k3 a40 bootstrap",
    author: "patdev",
    downloads: 870,
    likes: 0,
    tags: ["vllm", "runpod"],
    pipeline_tag: null,
    quants: [quant("Q8_0", { size_bytes: 2.23 * 1024 ** 3 })],
  };

  assert.ok(modelHubRecommendationScore(unsloth, 24 * 1024) > modelHubRecommendationScore(bootstrap, 24 * 1024));
});

test("24 GB recommendations keep dense Qwen3.8 ahead of Flash-Next", () => {
  const dense = {
    id: "unsloth/Qwen3.8-27B-GGUF",
    downloads: 20_000,
    likes: 600,
    tags: ["conversational", "text-generation"],
    pipeline_tag: "text-generation",
    quants: [quant("UD-Q4_K_M", { size_bytes: 16.5 * 1024 ** 3 })],
  };
  const flashNext = {
    id: "unsloth/Qwen3.8-Flash-Next-GGUF",
    downloads: 2_000_000,
    likes: 5_000,
    tags: ["conversational", "text-generation"],
    pipeline_tag: "text-generation",
    quants: [quant("UD-Q4_K_XL", { size_bytes: 111 * 1024 ** 3 })],
  };

  assert.ok(modelHubRecommendationScore(dense, 24 * 1024) > modelHubRecommendationScore(flashNext, 24 * 1024));
});

test("the default split is about 36 percent and respects panel minima", () => {
  assert.equal(defaultHubListWidth(1600), 576);
  assert.equal(defaultHubListWidth(900), 324);
  assert.equal(defaultHubListWidth(700), HUB_LIST_MIN_WIDTH);
});

test("list widths clamp between the list and detail minima", () => {
  const containerWidth = 1200;
  const maximum = containerWidth - HUB_DETAIL_MIN_WIDTH - HUB_SEPARATOR_WIDTH;

  assert.equal(clampHubListWidth(containerWidth, 100), HUB_LIST_MIN_WIDTH);
  assert.equal(clampHubListWidth(containerWidth, 900), maximum);
  assert.equal(clampHubListWidth(containerWidth, 480), 480);
  assert.equal(resizeHubListWidth(480, -1000, containerWidth), HUB_LIST_MIN_WIDTH);
  assert.equal(resizeHubListWidth(480, 1000, containerWidth), maximum);
});

test("keyboard resizing uses fluid steps and the same clamps", () => {
  const containerWidth = 1200;
  const maximum = containerWidth - HUB_DETAIL_MIN_WIDTH - HUB_SEPARATOR_WIDTH;

  assert.equal(adjustHubListWidthByKeyboard(480, "ArrowLeft", containerWidth), 456);
  assert.equal(adjustHubListWidthByKeyboard(480, "ArrowRight", containerWidth), 504);
  assert.equal(adjustHubListWidthByKeyboard(480, "ArrowRight", containerWidth, 7), 487);
  assert.equal(adjustHubListWidthByKeyboard(480, "Home", containerWidth), HUB_LIST_MIN_WIDTH);
  assert.equal(adjustHubListWidthByKeyboard(480, "End", containerWidth), maximum);
  assert.equal(adjustHubListWidthByKeyboard(480, "Escape", containerWidth), 480);
});
