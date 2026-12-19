// Nour : fonctionnement hors ligne.
// La ligne CACHE est réécrite par build.py à chaque modification : ne pas la changer à la main.
const CACHE = 'nour-7412e0a82a';
const CORE = ['./', './index.html', './quran.json', './manifest.webmanifest', './icon.svg'];

self.addEventListener('install', e => {
  e.waitUntil(
    caches.open(CACHE)
      .then(c => c.addAll(CORE.map(u => new Request(u, { cache: 'reload' }))))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', e => {
  e.waitUntil(
    caches.keys()
      .then(ks => Promise.all(ks.filter(k => k.startsWith('nour-') && k !== CACHE).map(k => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

function put(req, res) {
  if (res && (res.ok || res.type === 'opaque')) { const cp = res.clone(); caches.open(CACHE).then(c => c.put(req, cp)) }
  return res;
}

// Pages HTML : réseau d'abord (pour recevoir les mises à jour), cache si hors ligne.
function networkFirst(req) {
  return new Promise(resolve => {
    let done = false;
    const fallback = () => caches.match(req, { ignoreSearch: true })
      .then(hit => hit || caches.match('./index.html'))
      .then(hit => { if (!done) { done = true; resolve(hit || Response.error()) } });
    const timer = setTimeout(fallback, 4000);
    fetch(req).then(res => { clearTimeout(timer); if (!done) { done = true; resolve(put(req, res)) } })
      .catch(() => { clearTimeout(timer); fallback() });
  });
}

// Données, icône, polices : cache d'abord, mise à jour en arrière-plan.
function cacheFirst(req) {
  return caches.match(req, { ignoreSearch: true }).then(hit => {
    const net = fetch(req).then(res => put(req, res)).catch(() => hit);
    return hit || net;
  });
}

// Traductions : réseau d'abord (4 s), sinon la copie gardée. Cache séparé, conservé entre les versions.
const TRCACHE = 'nourtr-1';
function trFirst(req) {
  return new Promise(resolve => {
    let done = false;
    const fallback = () => caches.open(TRCACHE).then(c => c.match(req))
      .then(hit => { if (!done) { done = true; resolve(hit || Response.error()) } });
    const timer = setTimeout(fallback, 4000);
    fetch(req).then(res => {
      clearTimeout(timer);
      if (res.ok) { const cp = res.clone(); caches.open(TRCACHE).then(c => c.put(req, cp)) }
      if (!done) { done = true; resolve(res) }
    }).catch(() => { clearTimeout(timer); fallback() });
  });
}

const TJCACHE = 'nourtj-1';
function tjFirst(req) {
  return caches.open(TJCACHE).then(c => c.match(req).then(hit => hit || fetch(req).then(res => {
    if (res.ok) c.put(req, res.clone());
    return res;
  })));
}

self.addEventListener('fetch', e => {
  const req = e.request;
  if (req.method !== 'GET') return;
  const u = new URL(req.url);
  if (u.hostname === 'everyayah.com') return;              // audio en direct, non mis en cache
  if (u.hostname === 'quranenc.com') { e.respondWith(trFirst(req)); return }   // traductions : gardées pour le hors-ligne
  const isFont = u.hostname === 'fonts.googleapis.com' || u.hostname === 'fonts.gstatic.com';
  if (u.origin !== location.origin && !isFont) return;
  // moteur d'analyse sur l'appareil : runtime WebAssembly et références phonétiques, gardés entre les versions
  if (u.origin === location.origin && /\/tajwid\/(litert|ref)\//.test(u.pathname)) { e.respondWith(tjFirst(req)); return }
  const isPage = req.mode === 'navigate' || u.pathname.endsWith('.html') || u.pathname.endsWith('/');
  e.respondWith(isPage ? networkFirst(req) : cacheFirst(req));
});
