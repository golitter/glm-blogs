import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";

// This function runs in the browser, before the room is requested. Keep it self-contained.
export function prepareThree(files, timeout) {
  let pending;
  function preload({ href, integrity }) {
    return new Promise((resolve, reject) => {
      const link = document.createElement("link");
      if (!link.relList.supports("modulepreload") || !("integrity" in link)) return reject();
      link.rel = "modulepreload";
      link.crossOrigin = "anonymous";
      link.integrity = integrity;
      link.referrerPolicy = "no-referrer";
      link.fetchPriority = "high";
      link.onload = resolve;
      link.onerror = reject;
      link.href = href;
      document.head.appendChild(link);
    });
  }

  async function load() {
    let timer;
    try {
      // Both modules must pass integrity checks before any CDN code executes.
      const deadline = new Promise((_, reject) => { timer = setTimeout(reject, timeout); });
      await Promise.race([Promise.all(files.map(preload)), deadline]);
      return await Promise.race([import(files[1].href), deadline]);
    } catch {
      return null;
    } finally {
      clearTimeout(timer);
    }
  }
  window.__blogThree = () => pending ??= load();
  if (!/^#\/?contributions(?:[/?]|$)/.test(location.hash)) window.__blogThree();
}

export function threeCdn() {
  const id = "\0blog-three";
  const build = new URL(".", import.meta.resolve("three"));
  const { version } = JSON.parse(readFileSync(new URL("../package.json", build), "utf8"));
  const files = ["three.core.min.js", "three.module.min.js"].map(name => ({
    href: `https://unpkg.com/three@${version}/build/${name}`,
    integrity: "sha384-" + createHash("sha384").update(readFileSync(new URL(name, build))).digest("base64"),
  }));
  return {
    name: "blog-three-cdn",
    apply: "build",
    enforce: "pre",
    resolveId(source, importer) {
      if (source === "three" && importer !== id) return id;
    },
    async load(moduleId) {
      if (moduleId !== id) return;
      // All addons, including the search notebook, must share one Three instance.
      const names = Object.keys(await import("three"));
      return `const lib = (await window.__blogThree?.()) ?? (await import("three"));
        const get = key => lib[key];
        ${names.map(name => `export const ${name} = /* @__PURE__ */ get("${name}");`).join("\n")}`;
    },
    transformIndexHtml() {
      return [{
        tag: "script",
        injectTo: "head-prepend",
        children: `(${prepareThree.toString()})(${JSON.stringify(files)}, 3200);`,
      }];
    },
  };
}
