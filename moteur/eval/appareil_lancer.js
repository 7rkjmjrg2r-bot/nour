// Évalue le moteur SUR L'APPAREIL (tajwid/moteur.js) dans Chromium (Playwright).
// Usage : node appareil_lancer.js taches.json sortie.json [url_du_dossier_modele]
// taches.json : [{"f": fichier audio, "s": sourate, "v": verset, "debut": mot, "id": …}] ; Nour servi sur localhost:8765.
const { chromium } = require('playwright');
const fs = require('fs');
(async () => {
  const jobs = JSON.parse(fs.readFileSync(process.argv[2])), out = [];
  const b = await chromium.launch(); const ctx = await b.newContext();
  await ctx.addInitScript((MODELE) => { if (MODELE) window.NOUR_MODELE_URL = MODELE }, process.argv[4] || '');
  await ctx.route('http://localhost:8765/__audio/**', r => { const k = +r.request().url().split('/').pop(); r.fulfill({ status: 200, body: fs.readFileSync(jobs[k].f) }) });
  const pg = await ctx.newPage();
  await pg.goto('http://localhost:8765/'); await pg.waitForSelector('.w, .vb');
  await pg.evaluate(async () => { window.M = await import('./tajwid/moteur.js'); await M.charger() });
  for (let k = 0; k < jobs.length; k++) {
    const j = jobs[k];
    const r = await pg.evaluate(async ([k, j]) => {
      const blob = await (await fetch('/__audio/' + k)).blob();
      try { return await M.analyser(await M.decoder(blob), j.s, j.v, j.debut || 0, null) } catch (e) { return { erreur: e.message } }
    }, [k, j]);
    out.push({ id: j.id, rapport: r });
    if (k % 20 === 0) process.stderr.write(`${k}/${jobs.length}\n`);
  }
  fs.writeFileSync(process.argv[3], JSON.stringify(out));
  await b.close();
})();
