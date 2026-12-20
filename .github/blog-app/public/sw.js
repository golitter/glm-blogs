// GitHub Pages revalidates even content-hashed files after ten minutes. Reuse the
// browser's HTTP cache for those URLs only, without a second cache or a precache.
const assets = new URL("assets/", self.registration.scope).href;

self.addEventListener("fetch", event => {
  const { request } = event;
  if (request.method !== "GET" || request.mode === "navigate" || request.cache !== "default") return;
  if (!request.url.startsWith(assets)) return;
  const file = request.url.slice(assets.length);
  if (!/^[\w.-]+-[\w-]{8}\.(?:js|css|webp)$/.test(file)) return;

  event.respondWith(fetch(request, { cache: "force-cache" }).then(response =>
    // A transient 404 during deployment must not pin a missing asset.
    response.status === 404 ? fetch(request, { cache: "reload" }) : response
  ));
});
