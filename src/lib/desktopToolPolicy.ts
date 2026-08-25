import type { DesktopToolSettings } from "./types";

const CUSTOM_BOOLEAN_TOOLS: Array<keyof DesktopToolSettings> = [
  "read_file",
  "list_directory",
  "search_files",
  "inspect_json",
  "git_tools",
  "fetch_url",
  "write_file",
  "terminal",
];

export function desktopToolFolderBoundaryReady(settings: DesktopToolSettings) {
  return settings.full_access_override
    || settings.allow_outside_roots
    || settings.allowed_roots.some((path) => path.trim().length > 0);
}

export function desktopToolActiveCount(settings: DesktopToolSettings) {
  if (settings.full_access_override) return 9;
  if (settings.mode === "off") return 0;
  if (settings.mode === "read_only") return 6;
  if (settings.mode === "developer") return 9;
  return CUSTOM_BOOLEAN_TOOLS.filter((key) => settings[key] === true).length;
}

export function desktopToolDisplayPath(path: string) {
  if (path.startsWith("\\\\?\\UNC\\")) return `\\\\${path.slice(8)}`;
  if (path.startsWith("\\\\?\\")) return path.slice(4);
  return path;
}

export function desktopToolDisplaySettings(settings: DesktopToolSettings): DesktopToolSettings {
  return {
    ...settings,
    allowed_roots: settings.allowed_roots.map(desktopToolDisplayPath),
  };
}
