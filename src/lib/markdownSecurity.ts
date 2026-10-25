export function safeMarkdownUrl(raw: string | undefined, image = false) {
  if (!raw) return null;
  const value = raw.trim();
  if (image && /^data:image\/(png|jpeg|jpg|gif|webp);base64,/i.test(value)) return value;
  try {
    const parsed = new URL(value);
    if (parsed.protocol !== "https:" && parsed.protocol !== "http:") return null;
    return parsed.toString();
  } catch {
    return value.startsWith("#") ? value : null;
  }
}
