"""Calibre BRUT et COMB (detecteurs/madd.py) sur qdat_bench : 6 madd annotés par un humain (en temps) par récitation.

Usage : python eval/calibrer_madd.py chemin/train.parquet dossier_cache
(le cache est créé par evaluer_qdat.py --cache)
"""
import hashlib
import os
import pickle
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from nour_moteur import audio, vad  # noqa: E402
from nour_moteur.alignement import decomposer  # noqa: E402
from nour_moteur.comparaison import comparer  # noqa: E402
from nour_moteur.reference import est_madd, reference  # noqa: E402

COLS = ["qalo_alif_len", "qalo_waw_len", "laa_alif_len", "separate_madd", "allam_alif_len", "madd_aared_len"]


def main():
    t = pq.read_table(sys.argv[1])
    cache = sys.argv[2]
    ref = reference(5, 109, 7)
    madd_idx = [i for i, g in enumerate(ref.groupes) if est_madd(g)]
    assert len(madd_idx) == 6
    rapports, mesures, comb = [], [], []
    for i in range(t.num_rows):
        ligne = t.slice(i, 1).to_pylist()[0]
        w, _, _ = vad.rogner(audio.nettoyer(audio.charger(ligne["audio"]["bytes"])))
        f = os.path.join(cache, hashlib.sha1(w.tobytes() + ref.phonemes.encode()).hexdigest() + ".pkl")
        if not os.path.exists(f):
            continue
        s = pickle.load(open(f, "rb"))
        comp = comparer(ref, s)
        cv = [fn - d for g, (d, fn) in zip(comp.hyp_groupes, comp.hyp_temps)
              if (lambda c, v: v and len(c) == 1)(*decomposer(g)) and not est_madd(g)]
        if len(cv) < 3:
            continue
        u = float(np.median(cv))
        for col, ri in zip(COLS, madd_idx):
            g = next((x for x in comp.groupes if x.r == ri), None)
            prec = next((x for x in comp.groupes if x.r == ri - 1), None)
            lab = ligne[col]
            if g is not None and prec is not None and prec.h is not None and lab >= 1:
                # mesure combinée : syllabe porteuse + madd (le madd peut être absent de la transcription)
                meme = g.h is not None and est_madd(g.entendu)
                comb.append((lab, (prec.fin - prec.debut + ((g.fin - g.debut) if meme else 0)) / u))
            if g is None or g.h is None or not est_madd(g.entendu) or lab < 1:
                continue
            d, fn = comp.hyp_temps[g.h]
            rapports.append(((fn - d) / u) / lab)
            mesures.append((col, lab, (fn - d) / u, len(g.entendu)))
    k = float(np.median(rapports))
    print(f"K_TEMPS = {k:.3f}  ({len(rapports)} madd annotés)")
    err_mes = [abs(m / k - lab) for _, lab, m, _ in mesures]
    err_mod = [abs(mod - lab) for _, lab, _, mod in mesures]
    print(f"erreur moyenne (temps) : mesure {np.mean(err_mes):.2f} · modèle {np.mean(err_mod):.2f}")
    brut = {lab: float(np.median([m for _, l2, m, _ in mesures if l2 == lab])) for lab in sorted({x[1] for x in mesures})}
    print("Correspondance durée brute -> temps (à reporter dans detecteurs/madd.py) :")
    print("  BRUT =", [round(brut[l], 2) for l in brut], "\n  TEMPS =", list(brut))
    labs = sorted({lab for lab, _ in comb})
    print("Mesure combinée (syllabe + madd) / unité, médiane par longueur annotée :")
    print("  COMB ~", {lab: round(float(np.median([r for l2, r in comb if l2 == lab])), 2) for lab in labs},
          "(n =", {lab: sum(1 for l2, _ in comb if l2 == lab) for lab in labs}, ")")
    for lab in sorted({x[1] for x in mesures}):
        sel = [(m / k, mod) for _, l2, m, mod in mesures if l2 == lab]
        print(f"  {lab} temps (n={len(sel):3d}) : mesuré médiane {np.median([a for a, _ in sel]):.1f} "
              f"[{np.percentile([a for a, _ in sel], 10):.1f}–{np.percentile([a for a, _ in sel], 90):.1f}] · "
              f"modèle médiane {np.median([b for _, b in sel]):.1f}")


if __name__ == "__main__":
    main()
