import type { KvCachePrecision, KvCacheType } from "./types";

export const ALLOWED_KV_CACHE_TYPES: readonly KvCacheType[] = [
  "f16",
  "bf16",
  "f8_e4m3",
  "q8_0",
  "q4_0",
];

export const ALLOWED_KV_CACHE_PRECISIONS: readonly KvCachePrecision[] = [
  "auto",
  ...ALLOWED_KV_CACHE_TYPES,
  "custom",
];

export interface KvCacheSelection {
  kvCachePrecision: KvCachePrecision;
  kvCacheTypeK: KvCacheType;
  kvCacheTypeV: KvCacheType;
}

export function isKvCacheType(value: unknown): value is KvCacheType {
  return typeof value === "string"
    && ALLOWED_KV_CACHE_TYPES.includes(value as KvCacheType);
}

export function isKvCachePrecision(value: unknown): value is KvCachePrecision {
  return typeof value === "string"
    && ALLOWED_KV_CACHE_PRECISIONS.includes(value as KvCachePrecision);
}

export function normalizeKvCacheSelection(value: {
  kvCachePrecision?: unknown;
  kvCacheTypeK?: unknown;
  kvCacheTypeV?: unknown;
}): KvCacheSelection {
  return {
    kvCachePrecision: isKvCachePrecision(value.kvCachePrecision)
      ? value.kvCachePrecision
      : "auto",
    kvCacheTypeK: isKvCacheType(value.kvCacheTypeK)
      ? value.kvCacheTypeK
      : "f16",
    kvCacheTypeV: isKvCacheType(value.kvCacheTypeV)
      ? value.kvCacheTypeV
      : "f16",
  };
}

export function isCustomKvCachePrecision(
  precision: KvCachePrecision,
): boolean {
  return precision === "custom";
}

export function stripKvCacheTypeArgs(args: string[]): string[] {
  const stripped: string[] = [];
  for (let index = 0; index < args.length; index += 1) {
    const arg = args[index];
    const flag = arg.split("=", 1)[0];
    if (flag === "--cache-type-k" || flag === "--cache-type-v") {
      if (!arg.includes("=") && index + 1 < args.length) index += 1;
      continue;
    }
    stripped.push(arg);
  }
  return stripped;
}
