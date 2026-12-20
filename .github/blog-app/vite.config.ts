import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { fileURLToPath, URL } from "node:url";
import { defineConfig, type Plugin } from "vite";
import { sceneCdnTags } from "./scripts/scene-cdn.mjs";
import { threeCdn } from "./scripts/three-cdn.mjs";

// A deployment changes the timestamp, even when the JS is byte-for-byte identical.
function buildStamp(): Plugin {
  let time: string | undefined;
  return {
    name: "blog-build-time",
    configResolved(config) { time = config.env.VITE_BUILD_TIME; },
    transformIndexHtml() {
      if (time) return [{ tag: "meta", attrs: { name: "build-time", content: time } }];
    },
  };
}

// Start the first view's JS downloads with the document. Follow static imports only:
// the search dictionary, search notebook and contributions page stay lazy.
const preloadRoom = (cdn: boolean): Plugin => ({
  name: "preload-blog-room",
  apply: "build",
  transformIndexHtml(_, { bundle }) {
    if (!bundle) return;
    const chunks = Object.values(bundle).filter(chunk => chunk.type === "chunk");
    const room = chunks.filter(chunk =>
      chunk.facadeModuleId?.endsWith("/immersive-blog-scene.ts") ||
      chunk.facadeModuleId?.endsWith("/ImmersiveBlog.tsx")
    );
    const scene = room.find(chunk => chunk.facadeModuleId?.endsWith("/immersive-blog-scene.ts"));
    const tags = cdn ? sceneCdnTags(scene) : [];
    // Vite already adds modulepreloads for static imports of the entry.
    const entryFiles = new Set(chunks.filter(chunk => chunk.isEntry).flatMap(chunk => chunk.imports));
    const roomFiles = new Set(room.flatMap(chunk => [chunk.fileName, ...chunk.imports]));
    if (tags.length && scene) roomFiles.delete(scene.fileName);
    // Let the browser start the large Three.js download before smaller scripts
    // fill the available connections. Keep the React shell in the same request wave.
    const files = chunks
      .filter(chunk => !chunk.isEntry && roomFiles.has(chunk.fileName) && !entryFiles.has(chunk.fileName))
      .sort((a, b) => b.code.length - a.code.length)
      .map(chunk => chunk.fileName);
    if (!files.length) return tags;
    return [...tags, {
      tag: "script",
      injectTo: "head-prepend",
      children: `
        if (!/^#\\/?contributions(?:[/?]|$)/.test(location.hash)) {
          for (const href of ${JSON.stringify(files)}) {
            const link = document.createElement("link");
            link.rel = "modulepreload";
            link.fetchPriority = "high";
            link.href = href;
            document.head.appendChild(link);
          }
        }`,
    }];
  },
});

export default defineConfig(({ mode }) => ({
  base: "./",
  plugins: [react(), tailwindcss(), buildStamp(), preloadRoom(mode === "cdn"), mode === "cdn" && threeCdn()],
  build: {
    rolldownOptions: {
      output: {
        // Keep React independent of the entry's changing import URLs.
        codeSplitting: {
          groups: [
            { name: "react", test: /node_modules[\\/](react|react-dom|scheduler)[\\/]/ },
            { name: "shared", test: /vite\/preload-helper\.js|[\\/]lib[\\/](blog-route|constants)\.ts$/ },
          ],
        },
      },
    },
  },
  resolve: {
    alias: {
      "@": fileURLToPath(new URL("./src", import.meta.url)),
    },
  },
}));
