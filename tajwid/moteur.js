// Moteur d'analyse de récitation SUR L'APPAREIL (aucun audio n'est envoyé).
//
// Modèle : obadx/muaalem-fastconformer-base-v1 (FastConformer, CTC phonèmes, int8, ~120 Mo), exécuté
// par LiteRT.js (WebAssembly). Le découpage en blocs et les caches du modèle reprennent la démo
// officielle « Quran Muaalem — LiteRT Streaming Demo » (obadx, Quran Muaalem License 1.0 : voir
// LICENCE-QML.txt et NOTICE à la racine du dépôt).
// L'analyse (alignement, comparaison, durée des madd, rapport) est un portage de moteur/nour_moteur
// (Python) : mêmes règles, mêmes messages, même format de rapport que l'API du serveur.

import * as core from './litert-core.js';

const ICI = new URL('./', import.meta.url).href;
const DEPOT = globalThis.NOUR_MODELE_URL || 'https://huggingface.co/obadx/muaalem-fastconformer-base-v1/resolve/main/';
const FICHIERS = { proc: 'fastconformer_streaming_processor_f32.tflite', asr: 'fastconformer_streaming_int8.tflite' };
const CACHE = 'nourmod-fc1';    // hors du préfixe « nour- » que le service worker purge à chaque version
const TAILLE_APPROX = 121.4e6;

// géométrie du modèle en flux (identique à la démo officielle)
const FREQ = 16000, HOP = 160, FRONT_PAD = 120, PROC_CHUNK = 8560, PROC_OVERLAP = 240, PROC_SAMPLES = 8680;
const PROC_FRAMES = 55, DROP_START = 2, DROP_END = 1, FIRST = 49, CHUNK = 52, OVERLAP = 5, MODEL_FRAMES = 57;
const WARMUP = 8, ENC_FRAMES = 13, TPS = 25;     // 25 trames de sortie par seconde
const NIVEAUX = ['ghonna', 'hams_or_jahr', 'istitala', 'itbaq', 'phonemes', 'qalqla', 'safeer',
  'shidda_or_rakhawa', 'tafashie', 'tafkheem_or_taqeeq', 'tikraar'];
const I_PH = NIVEAUX.indexOf('phonemes');
// vocabulaire de la tête « phonemes » (vocab.json du modèle) : 0 = blanc, 1 = fin
const VOCAB = ['', '', 'ء', 'ب', 'ت', 'ث', 'ج', 'ح', 'خ', 'د', 'ذ', 'ر', 'ز', 'س', 'ش', 'ص', 'ض', 'ط', 'ظ', 'ع', 'غ',
  'ف', 'ق', 'ك', 'ل', 'م', 'ن', 'ه', 'و', 'ي', 'ا', 'ۦ', 'ۥ', 'َ', 'ُ', 'ِ', '۪', 'ـ', 'ٲ', 'ڇ', 'ں', '۾', 'ۜ', 'ؙ'];
const ID = Object.fromEntries(VOCAB.map((c, i) => [c, i]).filter(([c]) => c));

let proc = null, asr = null, cacheDetails = null, pret = null;

// ------------------------------------------------------------------ chargement
async function octets(nom, progres) {
  const url = DEPOT + nom;
  let c = null;
  try { c = await caches.open(CACHE) } catch (e) {}
  if (c) {
    const r = await c.match(url);
    if (r) return new Uint8Array(await r.arrayBuffer());
  }
  const r = await fetch(url);
  if (!r.ok) throw new Error(`Téléchargement du modèle impossible (HTTP ${r.status}).`);
  const total = Number(r.headers.get('content-length')) || 0;
  const lec = r.body.getReader(), morceaux = [];
  let recu = 0;
  for (;;) {
    const { done, value } = await lec.read();
    if (done) break;
    morceaux.push(value); recu += value.length;
    if (progres) progres(nom, recu, total);
  }
  const b = new Uint8Array(recu);
  let o = 0; for (const m of morceaux) { b.set(m, o); o += m.length }
  if (c) { try { await c.put(url, new Response(b, { headers: { 'content-type': 'application/octet-stream' } })) } catch (e) {} }
  return b;
}

export async function estTelecharge() {
  try {
    const c = await caches.open(CACHE);
    return !!(await c.match(DEPOT + FICHIERS.asr)) && !!(await c.match(DEPOT + FICHIERS.proc));
  } catch (e) { return false }
}
export async function effacer() { try { await caches.delete(CACHE) } catch (e) {} proc = asr = pret = null }
export const tailleModele = TAILLE_APPROX;

export function charger(progres) {
  if (!pret) pret = (async () => {
    if (typeof WebAssembly !== 'object') throw new Error('Ce navigateur ne sait pas exécuter le modèle (WebAssembly absent).');
    await core.loadLiteRt(ICI + 'litert/', { threads: false });
    const bp = await octets(FICHIERS.proc, progres);
    proc = await core.loadAndCompile(bp, { accelerator: 'wasm', cpuOptions: { numThreads: 1 } });
    const ba = await octets(FICHIERS.asr, progres);
    asr = await core.loadAndCompile(ba, { accelerator: 'wasm', cpuOptions: { numThreads: 1 } });
    const d = asr.getInputDetails();
    if (d.length !== 4) throw new Error('Modèle inattendu.');
    cacheDetails = d.slice(1);
    return true;
  })().catch(e => { pret = null; throw e });
  return pret;
}

// ------------------------------------------------------------------ modèle en flux -> log-probabilités
function zeros(det) {
  const n = det.shape.reduce((a, b) => a * b, 1);
  return new core.Tensor(det.dtype === 'int32' ? new Int32Array(n) : new Float32Array(n), Array.from(det.shape));
}

async function logprobs(wav) {
  const n = wav.length, mel = [];
  const nIter = Math.max(1, Math.floor((n - PROC_CHUNK) / (PROC_CHUNK - PROC_OVERLAP)) + 2);
  for (let k = 0; k < nIter; k++) {
    const debut = k * (PROC_CHUNK - PROC_OVERLAP);
    const dispo = Math.max(0, Math.min(PROC_CHUNK, n - debut));
    const entree = new Float32Array(PROC_SAMPLES);
    if (dispo > 0) entree.set(wav.subarray(debut, debut + dispo), FRONT_PAD);
    const ta = new core.Tensor(entree, [1, PROC_SAMPLES]), tl = new core.Tensor(new Int32Array([PROC_SAMPLES]), [1]);
    let outs; try { outs = await proc.run([ta, tl]) } finally { ta.delete(); tl.delete() }
    const data = await outs[0].data();
    const premier = k === 0, dernier = debut + PROC_CHUNK >= n;
    const a = premier ? 0 : DROP_START, b = premier ? PROC_FRAMES - DROP_END : dernier ? PROC_FRAMES : PROC_FRAMES - DROP_END;
    for (let t = a; t < b; t++) {
      const f = new Float32Array(80);
      for (let m = 0; m < 80; m++) f[m] = data[m * PROC_FRAMES + t];
      mel.push(f);
    }
    outs[0].delete(); outs[1].delete();
  }
  const totalTrames = Math.floor((n + FRONT_PAD) / HOP) + 1;
  if (mel.length > totalTrames) mel.length = totalTrames;

  let caches = cacheDetails.map(zeros);
  const lignes = [];
  let V = 0;
  for (let step = 0; ; step++) {
    const off = step === 0 ? 0 : FIRST - OVERLAP + CHUNK * (step - 1);
    if (off >= mel.length) break;
    const w = step === 0 ? WARMUP : 0;
    const x = new Float32Array(80 * MODEL_FRAMES);
    for (let t = 0; t < MODEL_FRAMES; t++) {
      const i = off + (t - w);
      if (t < w || i >= mel.length) continue;
      const f = mel[i];
      for (let m = 0; m < 80; m++) x[m * MODEL_FRAMES + t] = f[m];
    }
    const tm = new core.Tensor(x, [1, 80, MODEL_FRAMES]);
    const anciens = caches;
    let outs; try { outs = await asr.run([tm, ...anciens]) } finally { tm.delete(); for (const c of anciens) c.delete() }
    const lg = outs[I_PH];
    const d = await lg.data();
    V = lg.shape[2];
    for (let t = 0; t < ENC_FRAMES; t++) {
      const row = new Float32Array(V);
      let mx = -Infinity;
      for (let v = 0; v < V; v++) { row[v] = d[t * V + v]; if (row[v] > mx) mx = row[v] }
      let s = 0; for (let v = 0; v < V; v++) s += Math.exp(row[v] - mx);
      const lse = mx + Math.log(s);
      for (let v = 0; v < V; v++) row[v] -= lse;
      lignes.push(row);
    }
    for (let i = 0; i < NIVEAUX.length; i++) outs[i].delete();
    outs[NIVEAUX.length].delete();
    caches = outs.slice(NIVEAUX.length + 1, NIVEAUX.length + 4);
  }
  for (const c of caches) c.delete();
  const valides = Math.floor((Math.floor(totalTrames / 2) + 1) / 2) + 1;
  return lignes.slice(0, Math.min(lignes.length, valides));
}

function glouton(lp) {
  let prec = -1, s = '';
  for (const row of lp) {
    let b = 0; for (let v = 1; v < row.length; v++) if (row[v] > row[b]) b = v;
    if (b !== prec && b > 1) s += VOCAB[b] || '';
    prec = b;
  }
  return s;
}

// ------------------------------------------------------------------ audio
function rms(w, a, b) { let s = 0; for (let i = a; i < b; i++) s += w[i] * w[i]; return Math.sqrt(s / Math.max(1, b - a)) }
const db = x => 20 * Math.log10(Math.max(x, 1e-9));

function preparer(w) {
  const brut = w;
  // qualité
  const duree = w.length / FREQ;
  const trame = 480, nivs = [];
  for (let i = 0; i + trame <= w.length; i += trame) nivs.push(db(rms(w, i, i + trame)));
  const tri = nivs.slice().sort((a, b) => a - b);
  const pct = p => tri.length ? tri[Math.min(tri.length - 1, Math.floor(p * tri.length))] : -120;
  let pic = 0; for (let i = 0; i < w.length; i++) pic = Math.max(pic, Math.abs(w[i]));
  let ecr = 0; for (let i = 0; i < w.length; i++) if (Math.abs(w[i]) > 0.99) ecr++;
  const q = { duree: +duree.toFixed(2), niveau_db: +pct(0.95).toFixed(1), bruit_db: +pct(0.1).toFixed(1),
    rsb_db: +(pct(0.95) - pct(0.1)).toFixed(1), ecretage: +(ecr / Math.max(1, w.length)).toFixed(4), remarques: [] };
  if (duree < 0.6) q.remarques.push('Enregistrement trop court.');
  if (q.niveau_db < -45) q.remarques.push('Son très faible : rapproche-toi du micro.');
  if (q.rsb_db < 10) q.remarques.push('Beaucoup de bruit de fond.');
  q.utilisable = duree >= 0.6 && q.niveau_db >= -45;
  // nettoyage : composante continue, passe-haut 60 Hz, niveau
  let m = 0; for (let i = 0; i < w.length; i++) m += w[i]; m /= Math.max(1, w.length);
  const out = new Float32Array(w.length);
  const rc = 1 / (2 * Math.PI * 60), dt = 1 / FREQ, al = rc / (rc + dt);
  let py = 0, px = 0;
  for (let i = 0; i < w.length; i++) { const x = w[i] - m; py = al * (py + x - px); px = x; out[i] = py }
  let pk = 0; for (let i = 0; i < out.length; i++) pk = Math.max(pk, Math.abs(out[i]));
  if (pk > 0) { const g = 0.89 / pk; for (let i = 0; i < out.length; i++) out[i] *= g }
  // silence du début et de la fin seulement (seuil : niveau fort - 35 dB), marge 0,35 s
  const n2 = [];
  for (let i = 0; i + trame <= out.length; i += trame) n2.push(db(rms(out, i, i + trame)));
  const t2 = n2.slice().sort((a, b) => a - b), seuil = (t2[Math.floor(0.95 * t2.length)] ?? 0) - 35;
  let a = n2.findIndex(x => x > seuil), b = n2.length - 1 - n2.slice().reverse().findIndex(x => x > seuil);
  if (a < 0) { a = 0; b = n2.length - 1 }
  const marge = Math.round(0.35 * FREQ);
  const d = Math.max(0, a * trame - marge), f = Math.min(out.length, (b + 1) * trame + marge);
  return { w: out.subarray(d, f), decalage: d / FREQ, qualite: q, brut };
}

// ------------------------------------------------------------------ texte de référence
const refCache = {};
async function reference(s, v, debut = 0, fin = null) {
  if (!refCache[s]) refCache[s] = fetch(`${ICI}ref/${String(s).padStart(3, '0')}.json`).then(r => {
    if (!r.ok) throw new Error('Référence du verset indisponible (connexion ?).');
    return r.json();
  }).catch(e => { delete refCache[s]; throw e });
  const e = (await refCache[s])[v];
  if (!e) throw new Error(`Verset ${s}:${v} introuvable`);
  const perm = e.g.map((g, i) => (e.l && e.l[i]) ? e.l[i] : (estMadd(g) ? [g.length] : null));
  // partie du verset (mots debut..fin-1) : on garde les groupes de ces mots
  const f = fin === null || fin === undefined ? e.n : Math.min(fin, e.n);
  const garde = e.m.map(m => m >= debut && m < f);
  const groupes = e.g.filter((_, i) => garde[i]);
  if (!groupes.length) throw new Error('Partie de verset vide.');
  return { sourate: s, verset: v, groupes, mot: e.m.filter((_, i) => garde[i]).map(m => m - debut), n: f - debut,
    permises: perm.filter((_, i) => garde[i]), phonemes: groupes.join('') };
}

// ------------------------------------------------------------------ alignement (portage d'alignement.py)
const VOY = '\u064e\u064f\u0650', MADD = 'اۥۦ', NAS = 'نمں۾', QQ = 'ڇ';
const estMadd = g => !!g && [...g].every(c => MADD.includes(c));
const CHUNK_RE = /((?:ء+|ب+|ت+|ث+|ج+|ح+|خ+|د+|ذ+|ر+|ز+|س+|ش+|ص+|ض+|ط+|ظ+|ع+|غ+|ف+|ق+|ك+|ل+|م+|ن+|ه+|و+|ي+|ا+|ۥ+|ۦ+|۾+|ں+|ـ+|ٲ+)[َُِڇؙ۪ۜ]?)/gu;
const decouper = s => s.match(CHUNK_RE) || [];
function decomposer(g) { let c = '', v = ''; for (const x of g) (VOY.includes(x) ? (v += x) : (c += x)); return [c, v] }
const paire = (a, b) => [a, b].sort().join('');
const PROCHES = new Set(['سص', 'تط', 'دض', 'ذظ', 'زظ', 'ذز', 'ثس', 'قك', 'حه', 'عء', 'غخ', 'ضظ', 'دط'].map(p => paire(p[0], p[1])));
const EMPH = new Set(['سص', 'تط', 'دض', 'ذظ', 'زظ', 'قك', 'حه', 'دط'].map(p => paire(p[0], p[1])));
function memeNasale(a, b) {
  a = a.replaceAll(QQ, ''); b = b.replaceAll(QQ, '');
  if (!a || !b || ![...a].every(c => NAS.includes(c)) || ![...b].every(c => NAS.includes(c))) return false;
  const fam = s => new Set([...s].map(c => c === 'ں' ? 'ن' : c === '۾' ? 'م' : c));
  const fa = fam(a), fb = fam(b);
  return fa.size === 1 && fb.size === 1 && [...fa][0] === [...fb][0];
}
function cout(r, h, perm) {
  if (r === h) return 0;
  if (estMadd(r) && estMadd(h)) {
    if (r[0] !== h[0]) return 0.9;
    if (perm && Math.min(...perm.map(p => Math.abs(h.length - p))) <= 1) return 0;
    return 0.35;
  }
  if (estMadd(r) || estMadd(h)) return 1.2;
  const [cr, vr] = decomposer(r), [ch, vh] = decomposer(h);
  if (cr.replaceAll(QQ, '') === ch.replaceAll(QQ, '')) return vr === vh ? 0.4 : 0.6;
  if (memeNasale(cr, ch) && vr === vh) return 0.4;
  if (cr === ch) return 0.5;
  if (cr[0] === ch[0]) return 0.45;
  if (PROCHES.has(paire(cr[0], ch[0]))) return vr === vh ? 0.6 : 0.8;
  return 1.0;
}
function aligner(ref, hyp, perm) {
  const n = ref.length, m = hyp.length, del = g => estMadd(g) ? 0.8 : 1.0;
  const D = Array.from({ length: n + 1 }, () => new Float64Array(m + 1));
  for (let i = 1; i <= n; i++) D[i][0] = D[i - 1][0] + del(ref[i - 1]);
  for (let j = 1; j <= m; j++) D[0][j] = D[0][j - 1] + del(hyp[j - 1]);
  const C = Array.from({ length: n }, (_, i) => Float64Array.from(hyp, h => cout(ref[i], h, perm[i])));
  for (let i = 1; i <= n; i++) for (let j = 1; j <= m; j++)
    D[i][j] = Math.min(D[i - 1][j - 1] + C[i - 1][j - 1], D[i - 1][j] + del(ref[i - 1]), D[i][j - 1] + del(hyp[j - 1]));
  const out = []; let i = n, j = m;
  while (i || j) {
    if (i && j && Math.abs(D[i][j] - D[i - 1][j - 1] - C[i - 1][j - 1]) < 1e-9) { out.push({ r: i - 1, h: j - 1, c: C[i - 1][j - 1] }); i--; j-- }
    else if (i && Math.abs(D[i][j] - D[i - 1][j] - del(ref[i - 1])) < 1e-9) { out.push({ r: i - 1, h: null, c: 1 }); i-- }
    else { out.push({ r: null, h: j - 1, c: 1 }); j-- }
  }
  return out.reverse();
}
function viterbi(lp, cibles) {
  const T = lp.length, L = cibles.length;
  if (!L) return [];
  if (T < L) { const pas = Math.max(T, 1) / L; return cibles.map((_, k) => [Math.floor(k * pas), Math.max(Math.floor(k * pas), Math.floor((k + 1) * pas) - 1)]) }
  const S = 2 * L + 1, NEG = -1e30;
  const blanc = row => { const a = row[0], b = row[1], mx = Math.max(a, b); return mx + Math.log(Math.exp(a - mx) + Math.exp(b - mx)) };
  const etiq = new Int32Array(S); for (let k = 0; k < L; k++) etiq[2 * k + 1] = cibles[k];
  const saut = new Uint8Array(S); for (let s = 3; s < S; s += 2) saut[s] = etiq[s] !== etiq[s - 2] ? 1 : 0;
  const em = (t, s) => s % 2 ? lp[t][etiq[s]] : blanc(lp[t]);
  let al = new Float64Array(S).fill(NEG); al[0] = em(0, 0); al[1] = em(0, 1);
  const ret = new Uint8Array(T * S);
  for (let t = 1; t < T; t++) {
    const nv = new Float64Array(S);
    for (let s = 0; s < S; s++) {
      let best = al[s], c = 0;
      if (s >= 1 && al[s - 1] > best) { best = al[s - 1]; c = 1 }
      if (s >= 2 && saut[s] && al[s - 2] > best) { best = al[s - 2]; c = 2 }
      nv[s] = best + em(t, s); ret[t * S + s] = c;
    }
    al = nv;
  }
  let s = al[S - 1] >= al[S - 2] ? S - 1 : S - 2;
  const chemin = new Int32Array(T);
  for (let t = T - 1; t >= 0; t--) { chemin[t] = s; s -= ret[t * S + s] }
  const pl = cibles.map(() => [-1, -1]);
  for (let t = 0; t < T; t++) { const st = chemin[t]; if (st % 2) { const k = (st - 1) / 2; if (pl[k][0] < 0) pl[k][0] = t; pl[k][1] = t } }
  for (let k = 0; k < L; k++) if (pl[k][0] < 0) { const p = k ? pl[k - 1][1] : 0; pl[k] = [p, p] }
  return pl;
}
function tempsGroupes(groupes, pl, T) {
  const debuts = []; let k = 0;
  for (const g of groupes) { debuts.push(k < pl.length ? pl[k][0] : T - 1); k += [...g].length }
  const out = []; k = 0;
  groupes.forEach((g, i) => {
    const n = [...g].length, d = debuts[i], dernier = pl[Math.min(k + n, pl.length) - 1][1];
    let f = i + 1 < groupes.length ? debuts[i + 1] - 1 : dernier;
    f = Math.max(f, dernier, d);
    out.push([d / TPS, (f + 1) / TPS]); k += n;
  });
  return out;
}

// ------------------------------------------------------------------ comparaison (portage de comparaison.py)
const NOM_V = { '\u064e': 'fatha (a)', '\u064f': 'damma (ou)', '\u0650': 'kasra (i)', '': 'soukoun (sans voyelle)' };
const NOM_M = { 'ا': 'â', 'ۥ': 'oû', 'ۦ': 'î' };
const LN = { 'ن': 'ن', 'ں': 'ن', 'م': 'م', '۾': 'م' };
const niveau = c => c >= 0.75 ? 'élevée' : c >= 0.45 ? 'moyenne' : 'faible';
const rq = (type, message, confiance, source = 'comparaison') => ({ type, message, confiance, source });

function fenetre(lp) {
  return (car, d, f, marge = 1) => {
    const k = ID[car]; if (k === undefined) return 0;
    const a = Math.max(0, Math.floor(d * TPS) - marge), b = Math.min(lp.length, Math.ceil(f * TPS) + marge);
    let mx = -Infinity; for (let t = a; t < b; t++) mx = Math.max(mx, lp[t][k]);
    return b > a ? Math.exp(mx) : 0;
  };
}
function confSubst(p, r, h, d, f) {
  const rs = [...new Set(r)].filter(c => !h.includes(c)), hs = [...new Set(h)].filter(c => !r.includes(c));
  const pr = rs.length ? Math.max(...rs.map(c => p(c, d, f))) : 0;
  const ph = hs.length ? hs.reduce((a, c) => a + p(c, d, f), 0) / hs.length : 0.8;
  return Math.max(0, Math.min(1, ph * (1 - pr)));
}
function decrire(r, h, perm) {
  if (estMadd(r) && estMadd(h) && r[0] === h[0]) {
    const p = (perm || [r.length]).slice().sort((a, b) => a - b), att = p.length === 1 ? `${p[0]}` : `${p[0]} à ${p[p.length - 1]}`;
    return ['madd', `Prolongation « ${NOM_M[r[0]] || r[0]} » : ${att} temps attendus, environ ${h.length} entendus.`];
  }
  if (estMadd(r)) return ['madd', `Voyelle longue « ${NOM_M[r[0]] || r[0]} » attendue, « ${h} » entendu.`];
  const [cr, vr] = decomposer(r), [ch, vh] = decomposer(h);
  if (cr.replaceAll(QQ, '') === ch.replaceAll(QQ, '') && vr === vh)
    return cr.includes(QQ) ? ['qalqala', `Qalqala (rebond) attendue sur « ${cr[0]} ».`] : ['qalqala', `Qalqala ajoutée sur « ${cr[0]} » alors qu'il n'en faut pas.`];
  const nr = cr.replace(/ڇ+$/u, ''), nh = ch.replace(/ڇ+$/u, '');
  if (memeNasale(nr, nh) && vr === vh) {
    const cache = s => /[ں۾]/u.test(s), L = LN[nr[0]] || nr[0];
    if (cache(nr) && !cache(nh)) return ['ghunna', `« ${L} » doit être caché avec ghunna (ikhfa), il a été prononcé clairement.`];
    if (cache(nh) && !cache(nr)) return ['ghunna', `« ${L} » doit être prononcé clairement, sans ikhfa.`];
    if (nr.length > nh.length) return ['ghunna', `Ghunna (nasalisation) trop courte sur « ${L} » : environ ${nr.length} temps attendus.`];
    if (nr.length < nh.length) return ['ghunna', `Ghunna (nasalisation) trop longue ou ajoutée sur « ${L} ».`];
  }
  if (cr === ch) return ['voyelle', `Sur « ${cr[0]} » : ${NOM_V[vr] ?? vr} attendue, ${NOM_V[vh] ?? vh} entendue.`];
  if (cr[0] === ch[0]) return cr.length > ch.length ? ['chadda', `« ${cr[0]} » doit être doublée (chadda).`] : ['chadda', `« ${cr[0]} » a été doublée alors qu'elle est simple.`];
  if (estMadd(h)) return ['lettre', `« ${r} » attendu, voyelle longue entendue.`];
  return [EMPH.has(paire(cr[0], ch[0])) ? 'emphase' : 'lettre', `Lettre « ${cr[0]} » attendue, « ${ch[0]} » entendue.`];
}

function comparer(ref, phon, lp) {
  const hyp = decouper(phon), p = fenetre(lp), T = lp.length;
  const ids = [...phon].map(c => ID[c]).filter(x => x !== undefined);
  const pl = ids.length ? viterbi(lp, ids) : [];
  const ht = hyp.length ? tempsGroupes(hyp, pl, T) : [];
  const groupes = [], ajouts = [];
  for (const x of aligner(ref.groupes, hyp, ref.permises)) {
    if (x.r === null) {
      const [d, f] = ht[x.h], h = hyp[x.h], u = [...new Set(h)];
      const g = { r: -1, attendu: '', entendu: h, h: x.h, debut: d, fin: f, statut: 'ajout', remarques: [] };
      g.remarques.push(rq('ajout', `Son en trop : « ${h} ».`, u.reduce((a, c) => a + p(c, d, f), 0) / u.length));
      ajouts.push([groupes.length ? groupes[groupes.length - 1].r : -1, g]);
      continue;
    }
    const r = ref.groupes[x.r];
    if (x.h === null) { groupes.push({ r: x.r, attendu: r, entendu: '', h: null, debut: -1, fin: -1, statut: 'omis', remarques: [] }); continue }
    const h = hyp[x.h], [d, f] = ht[x.h];
    const g = { r: x.r, attendu: r, entendu: h, h: x.h, debut: d, fin: f, statut: x.c === 0 ? 'ok' : 'ecart', remarques: [] };
    if (x.c > 0) { const [t, m] = decrire(r, h, ref.permises[x.r]); g.remarques.push(rq(t, m, t === 'madd' ? 0.5 : confSubst(p, r, h, d, f))) }
    groupes.push(g);
  }
  groupes.forEach((g, i) => {
    if (g.statut !== 'omis') return;
    let av = 0; for (let k = i - 1; k >= 0; k--) if (groupes[k].fin >= 0) { av = groupes[k].fin; break }
    let ap = T / TPS; for (let k = i + 1; k < groupes.length; k++) if (groupes[k].debut >= 0) { ap = groupes[k].debut; break }
    g.debut = av; g.fin = Math.max(ap, av);
    const pr = Math.max(0, ...[...new Set(g.attendu)].map(c => p(c, av, Math.max(ap, av + 0.04), 2)));
    g.remarques.push(rq('omission', estMadd(g.attendu) ? `Voyelle longue « ${NOM_M[g.attendu[0]] || g.attendu[0]} » non entendue.` : `Son « ${g.attendu} » non entendu.`, 1 - pr));
  });
  const ok = groupes.filter(g => g.statut === 'ok').length;
  return { groupes, ajouts, hyp, ht, score: ok / Math.max(1, ref.groupes.length) };
}

// ------------------------------------------------------------------ détecteurs (portage de detecteurs/)
const VOY_MADD = { 'ا': '\u064e', 'ۥ': '\u064f', 'ۦ': '\u0650' };
function harakat(comp) {
  const idx = new Map(comp.groupes.map(g => [g.r, g])), reste = [];
  for (const [rp, aj] of comp.ajouts) {
    const prec = idx.get(rp);
    if (prec && estMadd(aj.entendu) && !estMadd(prec.attendu)) {
      const [c, v] = decomposer(prec.attendu);
      if (v && VOY_MADD[aj.entendu[0]] === v) {
        prec.remarques.push(rq('voyelle', `Voyelle brève allongée sur « ${c[0]} » : elle doit rester courte (1 temps).`, aj.remarques[0] ? aj.remarques[0].confiance : 0.6, 'harakat'));
        prec.statut = 'ecart'; continue;
      }
    }
    reste.push([rp, aj]);
  }
  comp.ajouts = reste;
}
const TEMPS = [1, 2, 3, 4, 5, 6], COMB = [1.2, 2.4, 4.3, 6.5, 9.5, 13.0];
function interp(x, xs, ys) {
  if (x <= xs[0]) return ys[0];
  for (let i = 1; i < xs.length; i++) if (x <= xs[i]) return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
  return ys[ys.length - 1];
}
const enTemps = r => r > COMB[5] ? 6 + (r - COMB[5]) / 3.5 : r < COMB[0] ? r / COMB[0] : interp(r, COMB, TEMPS);
function unite(comp) {
  const d = [];
  comp.hyp.forEach((g, i) => { const [c, v] = decomposer(g); if (v && [...c].length === 1 && !estMadd(g)) d.push(comp.ht[i][1] - comp.ht[i][0]) });
  if (d.length < 3) return null;
  d.sort((a, b) => a - b); const m = d.length >> 1;
  return d.length % 2 ? d[m] : (d[m - 1] + d[m]) / 2;
}
function madd(ref, comp) {
  const u = unite(comp); if (!u) return;
  const idx = new Map(comp.groupes.map(g => [g.r, g]));
  for (const g of comp.groupes) {
    if (!estMadd(g.attendu) || g.r === 0) continue;
    const prec = idx.get(g.r - 1);
    if (!prec || prec.h === null || estMadd(prec.attendu)) continue;
    const meme = g.h !== null && estMadd(g.entendu) && g.entendu[0] === g.attendu[0];
    if (g.h !== null && !meme) continue;
    const duree = enTemps((prec.fin - prec.debut + (meme ? g.fin - g.debut : 0)) / u), mod = meme ? g.entendu.length : 0;
    const perm = (ref.permises[g.r] || [g.attendu.length]).slice().sort((a, b) => a - b), lo = perm[0], hi = perm[perm.length - 1];
    const est = mod > 0 && mod < 4 ? mod : mod ? Math.max(mod, duree) : duree;
    const nom = NOM_M[g.attendu[0]] || g.attendu[0], att = lo === hi ? `${lo}` : `${lo} à ${hi}`;
    g.remarques = g.remarques.filter(r => r.type !== 'madd' && r.type !== 'omission');
    if (mod < lo && duree < lo - 0.75) {
      let conf;
      if (mod === 0) conf = duree < lo - 1.4 ? 0.6 : duree < lo - 1.1 ? 0.5 : 0.35;
      else conf = duree < lo - 1.25 && mod <= lo - 2 ? 0.75 : duree < lo - 1 ? 0.5 : 0.35;
      g.remarques.push(mod === 0 && lo <= 2
        ? rq('voyelle', `Voyelle longue « ${nom} » raccourcie : elle doit durer au moins 2 temps.`, conf, 'madd')
        : rq('madd', `Prolongation « ${nom} » trop courte : ${att} temps attendus, environ ${Math.max(1, Math.round(est))} entendus.`, conf, 'madd'));
      g.statut = 'ecart';
    } else if (mod > hi && duree > hi + 1.5) {
      g.remarques.push(rq('madd', `Prolongation « ${nom} » trop longue : ${att} temps attendus, environ ${Math.round(est)} entendus.`, duree > hi + 2.5 && mod >= hi + 2 ? 0.75 : 0.5, 'madd'));
      g.statut = 'ecart';
    } else if ((g.statut === 'ecart' || g.statut === 'omis') && !g.remarques.length) {
      g.statut = g.statut === 'ecart' ? 'ok' : 'a_verifier';
    }
  }
}

// ------------------------------------------------------------------ rapport (portage de rapport.py)
const SEUIL = 0.45;
const versDict = r => ({ type: r.type, message: r.message, confiance: niveau(r.confiance), score: Math.round(r.confiance * 100) / 100, source: r.source });
function fusionner(m) {
  let rqs = m.remarques;
  const att = m.phonemes.filter(p => p.attendu), om = att.filter(p => p.statut === 'omis');
  if (att.length && om.length / att.length >= 0.6) {
    const sc = Math.max(0.6, ...rqs.filter(r => r.type === 'omission' || r.type === 'voyelle').map(r => r.score));
    m.remarques = [{ type: 'omission', message: 'Mot non récité (ou non entendu).', confiance: niveau(sc), score: sc, source: 'comparaison' }]
      .concat(rqs.filter(r => !['omission', 'voyelle', 'ajout'].includes(r.type)));
    return;
  }
  for (const [typ, deb] of [['omission', 'Sons non entendus'], ['ajout', 'Sons en trop']]) {
    const grp = rqs.filter(r => r.type === typ);
    if (grp.length >= 2) {
      const sons = grp.map(r => (r.message.match(/« (.*?) »/) || [])[1]).filter(Boolean), sc = Math.max(...grp.map(r => r.score));
      rqs = rqs.filter(r => r.type !== typ).concat([{ type: typ, message: `${deb} : ` + sons.map(x => `« ${x} »`).join(', ') + '.', confiance: niveau(sc), score: sc, source: 'comparaison' }]);
    }
  }
  m.remarques = rqs;
}
function construire(ref, phon, comp, q, decal, temps) {
  const mots = Array.from({ length: ref.n }, (_, k) => ({ index: k, statut: 'ok', debut: null, fin: null, phonemes: [], remarques: [] }));
  const r2 = x => Math.round(x * 100) / 100;
  for (const g of comp.groupes) {
    const m = mots[ref.mot[g.r]], d = g.debut >= 0 ? r2(g.debut + decal) : null, f = g.debut >= 0 ? r2(g.fin + decal) : null;
    if (d !== null && g.statut !== 'omis') { m.debut = m.debut === null ? d : Math.min(m.debut, d); m.fin = m.fin === null ? f : Math.max(m.fin, f) }
    const sc = g.remarques.length ? Math.max(...g.remarques.map(r => r.confiance)) : g.statut === 'ok' ? 0 : 0.2;
    m.phonemes.push({ _k: g.r * 2, attendu: g.attendu, entendu: g.entendu, statut: g.statut, debut: d, fin: f, score: r2(sc) });
    m.remarques.push(...g.remarques.map(versDict));
  }
  for (const [rp, g] of comp.ajouts) {
    const m = mots[rp >= 0 ? ref.mot[rp] : 0];
    m.remarques.push(...g.remarques.map(versDict));
    m.phonemes.push({ _k: rp * 2 + 1, attendu: '', entendu: g.entendu, statut: 'ajout', debut: r2(g.debut + decal), fin: r2(g.fin + decal), score: r2(Math.max(0.2, ...g.remarques.map(r => r.confiance))) });
  }
  let nb = 0;
  for (const m of mots) {
    m.phonemes.sort((a, b) => a._k - b._k); m.phonemes.forEach(p => delete p._k);
    fusionner(m);
    const n = m.phonemes.filter(p => p.attendu).length, om = m.phonemes.filter(p => p.statut === 'omis').length;
    if (n && om / n >= 0.6) m.statut = 'omis';
    else if (m.remarques.some(r => r.score >= SEUIL)) m.statut = 'ecart';
    else if (m.remarques.length) m.statut = 'a_verifier';
    nb += m.statut === 'ecart' || m.statut === 'omis';
    m.remarques.sort((a, b) => b.score - a.score);
  }
  const statut = comp.score < 0.4 ? 'non_reconnu' : !q.utilisable ? 'audio_insuffisant' : nb ? 'ecarts' : 'ok';
  return { verset: `${ref.sourate}:${ref.verset}`, statut, score: Math.round(comp.score * 1000) / 1000, mots,
    attendu: ref.phonemes, entendu: phon, qualite: q, temps, appareil: 'local', modele: 'obadx/muaalem-fastconformer-base-v1' };
}

// ------------------------------------------------------------------ point d'entrée
export async function decoder(blob) {
  const buf = await blob.arrayBuffer();
  const AC = window.AudioContext || window.webkitAudioContext;
  const ac = new AC();
  let ab;
  try { ab = await new Promise((ok, ko) => { const p = ac.decodeAudioData(buf, ok, ko); if (p && p.then) p.then(ok, ko) }) }
  finally { try { ac.close() } catch (e) {} }
  const n = Math.ceil(ab.duration * FREQ);
  const off = new OfflineAudioContext(1, Math.max(1, n), FREQ);
  const src = off.createBufferSource(); src.buffer = ab; src.connect(off.destination); src.start();
  const r = await off.startRendering();
  return r.getChannelData(0).slice();
}

export async function analyser(wav16k, sourate, verset, debut = 0, fin = null) {
  const t0 = performance.now();
  if (wav16k.length / FREQ > 120) throw new Error('Audio trop long (120 s maximum) : un verset à la fois.');
  await charger();
  const ref = await reference(sourate, verset, debut, fin);
  const pr = preparer(wav16k);
  const t1 = performance.now();
  const lp = await logprobs(pr.w);
  const phon = glouton(lp);
  const t2 = performance.now();
  const comp = comparer(ref, phon, lp);
  harakat(comp); madd(ref, comp);
  return construire(ref, phon, comp, pr.qualite, pr.decalage, {
    modele_s: Math.round((t2 - t1) / 10) / 100, total_s: Math.round((performance.now() - t0) / 10) / 100,
    audio_s: Math.round(wav16k.length / FREQ * 100) / 100 });
}
