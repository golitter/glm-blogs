import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import { build } from "vite";

test("publishing a timestamp or a new article preserves unchanged bundles", async t => {
  const original = process.env.VITE_BUILD_TIME;
  t.after(() => {
    if (original === undefined) delete process.env.VITE_BUILD_TIME;
    else process.env.VITE_BUILD_TIME = original;
  });
  async function release(time, changeCatalog = false) {
    process.env.VITE_BUILD_TIME = time;
    const { output } = await build({
      logLevel: "error",
      build: { write: false },
      plugins: [{
        name: "simulate-article-update",
        enforce: "pre",
        transform(code, id) {
          if (changeCatalog && id.endsWith("/generated/blog-data.ts")) {
            return code.replace(/"title":\s*"/, '"title": "Updated ');
          }
        },
      }],
    });
    const html = output.find(file => file.fileName === "index.html").source;
    assert.ok(html.includes(time));
    assert.ok(!html.includes("unpkg.com"), "the default build stays same-origin");
    const scripts = output.filter(file => file.type === "chunk");
    return new Map(scripts.map(script => [script.name, script.fileName]));
  }
  const first = await release("2026-01-01 12:00:00");
  const rebuilt = await release("2026-01-02 12:00:00");
  assert.deepEqual(rebuilt, first);
  const changed = await release("2026-01-03 12:00:00", true);
  assert.notEqual(changed.get("ImmersiveBlog"), first.get("ImmersiveBlog"));
  for (const name of ["react", "three.module", "immersive-blog-scene", "Contributions"]) {
    assert.ok(first.has(name), name);
    assert.equal(changed.get(name), first.get(name), name);
  }
});

test("the Pages build pins both Three modules and retains a lazy same-origin fallback", async () => {
  const { output } = await build({ mode: "cdn", logLevel: "error", build: { write: false } });
  const html = output.find(file => file.fileName === "index.html").source;
  const fallback = output.find(file => file.type === "chunk" && file.name === "three.module");
  assert.ok(fallback && !html.includes(fallback.fileName));
  assert.ok(output.some(file => file.type === "chunk" && file.dynamicImports.includes(fallback.fileName)));
  const source = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)]
    .find(match => match[1].includes("unpkg.com"))[1];
  const links = [];
  const window = {};
  const document = {
    createElement: () => ({ relList: { supports: () => true }, integrity: "" }),
    head: { appendChild: link => links.push(link) },
  };
  runInNewContext(source, { document, window, location: { hash: "#/contributions" }, setTimeout, clearTimeout });
  assert.equal(links.length, 0);
  const loading = window.__blogThree();
  assert.equal(window.__blogThree(), loading);
  assert.equal(links.length, 2);
  links[0].onerror();
  assert.equal(await loading, null);
  const dir = new URL(".", import.meta.resolve("three"));
  const { version } = JSON.parse(await readFile(new URL("../package.json", dir), "utf8"));
  for (const [index, name] of ["three.core.min.js", "three.module.min.js"].entries()) {
    const bytes = await readFile(new URL(name, dir));
    assert.equal(links[index].href, "https://unpkg.com/three@" + version + "/build/" + name);
    assert.equal(links[index].integrity, "sha384-" + createHash("sha384").update(bytes).digest("base64"));
  }
});

test("only hashed assets in the blog scope may use a stale HTTP cache entry", async () => {
  const scope = "https://example.org/glm-blogs/";
  const calls = [];
  let handle;
  runInNewContext(await readFile(new URL("../public/sw.js", import.meta.url), "utf8"), {
    URL,
    self: { registration: { scope }, addEventListener(type, listener) { if (type === "fetch") handle = listener; } },
    async fetch(request, { cache }) {
      calls.push(cache);
      return { status: request.url.includes("missing") && cache === "force-cache" ? 404 : 200 };
    },
  });
  function request(path, options) {
    let response;
    handle({
      request: { url: new URL(path, scope).href, method: "GET", cache: "default", ...options },
      respondWith(value) { response = value; },
    });
    return response;
  }
  const script = "assets/three.module-1234_abC.js";
  for (const path of ["", "index.html", "directory.html", "contributions.json", "assets/app.js",
    "../" + script, "https://other.example/" + script, script + "?v=1"]) {
    assert.equal(request(path), undefined, path);
  }
  for (const options of [{ mode: "navigate" }, { method: "POST" }, { cache: "reload" }, { cache: "no-store" }]) {
    assert.equal(request(script, options), undefined);
  }
  await request(script);
  await request("assets/style-Abcd1234.css");
  await request("assets/icon-12345678.webp");
  assert.deepEqual(calls, ["force-cache", "force-cache", "force-cache"]);
  assert.equal((await request("assets/missing-12345678.js")).status, 200);
  assert.deepEqual(calls.slice(-2), ["force-cache", "reload"]);
});
