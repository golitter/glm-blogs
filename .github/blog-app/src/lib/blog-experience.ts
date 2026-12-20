import { blogTree, markdownCount, recentFiles, type BlogFile, type BlogTreeNode } from "../generated/blog-data";

export const flatten = (node: BlogTreeNode): BlogFile[] => [...node.files, ...node.children.flatMap(flatten)];
export const files = blogTree.flatMap(flatten);
export const nodes: BlogTreeNode[] = [];
function collect(items: BlogTreeNode[]) { for (const n of items) { nodes.push(n); collect(n.children); } }
collect(blogTree);
const normalize = (s: string) => s.normalize("NFKC").toLowerCase().replace(/[\s\u0300-\u036f]/g, "");
// Pinyin matching needs a large dictionary, so it loads on demand and never blocks first paint.
type Entry = {file: BlogFile; text: string; phonetic: string; initials: string};
let pinyinFn: typeof import("pinyin-pro").pinyin | null = null;
let index: Entry[] | null = null;
let warming: Promise<void> | null = null;
function buildIndex() {
  index = files.map(file => {
    const text = `${file.title} ${file.path}`;
    return {file, text: normalize(text), phonetic: normalize(pinyinFn!(text, {toneType: "none"})), initials: normalize(pinyinFn!(text, {pattern: "first", toneType: "none"}))};
  });
}
export function warmSearch(): Promise<void> {
  return warming ??= import("pinyin-pro").then(({pinyin}) => { pinyinFn = pinyin; buildIndex(); });
}
export function searchFiles(query: string) {
  const terms = query.trim().split(/\s+/).map(normalize).filter(Boolean);
  if (!terms.length) return files;
  if (!index) {
    if (pinyinFn) buildIndex();
    else { void warmSearch().catch(() => {}); return files.filter(file => terms.every(q => normalize(`${file.title} ${file.path}`).includes(q))); }
  }
  return index!.filter(item => terms.every(q => item.text.includes(q) || item.phonetic.includes(q) || item.initials.includes(q))).map(item => item.file);
}
// Per-character romanisation repeats heavily across rows and keystrokes; cache it once per char and mode.
const charPartCache = new Map<string, string>();
function charPart(char: string, mode: "text" | "pinyin" | "initials") {
  const key = mode + char;
  let part = charPartCache.get(key);
  if (part === undefined) {
    part = mode === "text" ? normalize(char) : normalize(pinyinFn!(char, {toneType:"none", ...(mode === "initials" ? {pattern:"first" as const} : {})}));
    charPartCache.set(key, part);
  }
  return part;
}
export function highlightedParts(text: string, query: string) {
  const chars = Array.from(text), hits = new Set<number>();
  const terms = query.trim().split(/\s+/).map(normalize).filter(Boolean);
  if (!terms.length) return [{text, hit: false}];
  if (!pinyinFn) return [{text, hit: false}];
  for (const term of terms) {
    for (const mode of ["text", "pinyin", "initials"] as const) {
      const positions: number[] = []; let joined = "";
      chars.forEach((char,i) => {
        const part = charPart(char, mode);
        joined += part;
        // Plain loop instead of spreading a temp array per character; this runs per result per keystroke.
        for (let k = 0; k < part.length; k++) positions.push(i);
      });
      for (let at = joined.indexOf(term); at >= 0; at = joined.indexOf(term, at + term.length)) {
        for (let i = at; i < at + term.length; i++) hits.add(positions[i]);
      }
    }
  }
  // Merge consecutive same-hit characters into runs so the renderer produces one node per segment, not per character.
  const parts: {text: string; hit: boolean}[] = [];
  for (let i = 0; i < chars.length; i++) {
    const hit = hits.has(i), last = parts[parts.length - 1];
    if (last && last.hit === hit) last.text += chars[i];
    else parts.push({text: chars[i], hit});
  }
  return parts;
}
export function suggestions(query: string) {
  const q = normalize(query);
  const score = (node: BlogTreeNode) => {
    const name = normalize(node.path);
    return [...new Set(q)].filter(char => name.includes(char)).length / Math.max(1, new Set(q + name).size);
  };
  return [...nodes].sort((a,b) => score(b) - score(a) || b.count - a.count).slice(0, 3);
}
export type Quality = "high" | "balanced" | "eco";
export function readLocal<T>(key: string, fallback: T): T { try { return JSON.parse(localStorage.getItem(key) ?? "null") ?? fallback; } catch { return fallback; } }
export function writeLocal(key: string, value: unknown) { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* Private storage is optional. */ } }
export function updateInfo(file: BlogFile, now = Date.now()) {
  const age = file.updatedAt ? Math.max(0, now - file.updatedAt) : Infinity;
  const today = new Date(now); today.setHours(0,0,0,0);
  const monday = new Date(today); monday.setDate(today.getDate() - (today.getDay() + 6) % 7);
  const bucket = !file.updatedAt ? "时间未知" : file.updatedAt >= +today ? "今天" : file.updatedAt >= +monday ? "本周" : "更早";
  const days = Math.floor(age / 86400000);
  const relative = !Number.isFinite(age) ? "暂无记录" : age < 3600000 ? "刚刚" : age < 86400000 ? `${Math.floor(age / 3600000)} 小时前` : `${days} 天前`;
  return {bucket, relative, isNew: file.change === "added" && age < 7 * 86400000, age};
}

// Supply the scene with the current catalog without bundling article data into its module graph.
export const catalog = { blogTree, markdownCount, recentFiles, nodes, flatten, searchFiles, updateInfo };
