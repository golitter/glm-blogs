import { createHash } from "node:crypto";

// This release contains just the Vite scene chunk and the Three.js notices.
const commit = "f9a66562afedbc806258b105fb56d10cb5f19017";
const integrity = "sha384-zGZL/QsMl8JxStVctgN5aKyLJZoWiKkaN9Rjjxsf40pHKCf/FtAMatvHJ9I1JpZe";

// Serialized into index.html. Resolve the preload before executing any external code.
// Only time the scene download. Its dependencies have their own loading deadlines.
export function prepareScene({ href, integrity, imports }, timeout) {
  if (!HTMLScriptElement.supports?.("importmap")) return;
  // Vite moves static maps to the first module tag, after our early preloads.
  const map = document.createElement("script");
  map.type = "importmap";
  map.textContent = JSON.stringify({ imports, integrity: { [href]: integrity } });
  document.head.appendChild(map);

  let pending;
  function preload() {
    return new Promise(resolve => {
      const link = document.createElement("link");
      if (!link.relList.supports("modulepreload") || !("integrity" in link)) {
        resolve(false);
        return;
      }
      const timer = setTimeout(() => resolve(false), timeout);
      link.rel = "modulepreload";
      link.fetchPriority = "high";
      link.crossOrigin = "anonymous";
      link.referrerPolicy = "no-referrer";
      link.integrity = integrity;
      link.href = href;
      link.onload = () => { clearTimeout(timer); resolve(true); };
      link.onerror = () => { clearTimeout(timer); resolve(false); };
      document.head.appendChild(link);
    });
  }
  window.__blogScene = async () => {
    try {
      if (await (pending ??= preload())) return await import(href);
    } catch {
      // A CDN import failure must leave the original local module URL usable.
    }
    return null;
  };
  if (!/^#\/?contributions(?:[/?]|$)/.test(location.hash)) pending = preload();
}

export function sceneCdnTags(chunk) {
  // A later build can safely ship before a new scene is published.
  if (!chunk || chunk.fileName !== "assets/immersive-blog-scene-DYgVMO1C.js" ||
      "sha384-" + createHash("sha384").update(chunk.code).digest("base64") !== integrity) return [];

  const base = `https://cdn.jsdelivr.net/gh/golitter/glm-blogs@${commit}/`;
  const href = base + chunk.fileName;
  // The CDN copy shares the site's existing modules, including its Three.js singleton.
  const imports = Object.fromEntries(chunk.imports.map(file => [base + file, "./" + file]));
  return [{
    tag: "script",
    injectTo: "head-prepend",
    children: `(${prepareScene.toString()})(${JSON.stringify({ href, integrity, imports })}, 2400);`,
  }];
}
