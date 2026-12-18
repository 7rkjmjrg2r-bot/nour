"""Évaluation sur qdat_bench (obadx/qdat_bench, Apache-2.0) : 159 récitations de la fin de 5:109,
avec la transcription phonétique HUMAINE de ce qui a vraiment été prononcé.

Vérité : un groupe de phonèmes attendu est « fautif » si la transcription humaine s'en écarte
(au-delà des longueurs de madd permises en Hafs). Prédiction : Nour signale ce groupe (écart ou
omission) avec une confiance au moins égale au seuil.

Usage : python eval/evaluer_qdat.py chemin/train.parquet [--limite N] [--sans-detecteurs] [--sortie res.json]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import pyarrow.parquet as pq  # noqa: E402
import quran_transcript as qt  # noqa: E402

from nour_moteur.alignement import aligner_groupes  # noqa: E402
from nour_moteur.reference import est_madd, reference  # noqa: E402

SOURATE, VERSET, DEBUT = 5, 109, 7
SEUILS = (0.0, 0.45, 0.75)


def categorie(g: str) -> str:
    if est_madd(g):
        return "madd"
    if "ڇ" in g:
        return "qalqala"
    if g[0] in "نںم" and len(g) >= 2 and all(c == g[0] for c in g if c not in "َُِ"):
        return "ghunna"
    return "lettre/voyelle"


def verite(ref, humain: str) -> list[bool]:
    hyp = qt.chunck_phonemes(humain.replace(" ", ""))
    faute = [False] * len(ref.groupes)
    dernier = -1
    for p in aligner_groupes(ref.groupes, hyp, ref.longueurs_permises):
        if p.r is None:
            faute[max(dernier, 0)] = True
        else:
            dernier = p.r
            if p.h is None or p.cout > 0:
                faute[p.r] = True
    return faute


def predictions(rapport: dict) -> list[float]:
    """Score de chaque groupe attendu (0 = rien signalé), dans l'ordre des groupes.
    Un son en trop est imputé au groupe attendu qui le précède."""
    out = []
    for m in rapport["mots"]:
        for ph in m["phonemes"]:
            if not ph["attendu"]:
                if out:
                    out[-1] = max(out[-1], ph["score"])
                continue
            out.append(ph["score"])
    return out


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("parquet")
    a.add_argument("--limite", type=int, default=0)
    a.add_argument("--sans-detecteurs", action="store_true")
    a.add_argument("--sortie", default="")
    a.add_argument("--cache", default="", help="dossier où garder les sorties du modèle (réévaluations rapides)")
    o = a.parse_args()

    from nour_moteur.acoustique import ModeleAcoustique
    from nour_moteur.analyse import Moteur
    modele = ModeleAcoustique()
    if o.cache:
        import hashlib
        import pickle
        os.makedirs(o.cache, exist_ok=True)
        brut = modele.__call__

        def avec_cache(w, ref):
            f = os.path.join(o.cache, hashlib.sha1(w.tobytes() + ref.phonemes.encode()).hexdigest() + ".pkl")
            if os.path.exists(f):
                with open(f, "rb") as fh:
                    return pickle.load(fh)
            s = brut(w, ref)
            with open(f, "wb") as fh:
                pickle.dump(s, fh)
            return s
        modele.__call__ = avec_cache
        modele = type("M", (), {"__call__": lambda self, w, ref: avec_cache(w, ref)})()
    moteur = Moteur(modele)
    ref = reference(SOURATE, VERSET, DEBUT)
    t = pq.read_table(o.parquet)
    n = min(t.num_rows, o.limite or t.num_rows)
    cpt = {s: collections.Counter() for s in SEUILS}
    par_cat = {s: collections.defaultdict(collections.Counter) for s in SEUILS}
    duree_audio = duree_calcul = 0.0
    exact_modele = 0
    details = []
    moteur.analyser(t.slice(0, 1).column("audio").to_pylist()[0]["bytes"], SOURATE, VERSET, debut=DEBUT)   # préchauffage
    for i in range(n):
        ligne = t.slice(i, 1).to_pylist()[0]
        humain = ligne["phonetic_transcript"]
        v = verite(ref, humain)
        t0 = time.time()
        r = moteur.analyser(ligne["audio"]["bytes"], SOURATE, VERSET, debut=DEBUT, detecteurs=not o.sans_detecteurs)
        duree_calcul += time.time() - t0
        duree_audio += r["temps"]["audio_s"]
        exact_modele += r["entendu"] == humain.replace(" ", "")
        p = predictions(r)
        assert len(p) == len(v), (len(p), len(v))
        for s in SEUILS:
            for g, vv, pp in zip(ref.groupes, v, p):
                k = ("VP" if pp > 0 and pp >= s else "FN") if vv else ("FP" if pp > 0 and pp >= s else "VN")
                cpt[s][k] += 1
                par_cat[s][categorie(g)][k] += 1
        details.append({"id": ligne["id"], "humain": humain, "entendu": r["entendu"],
                        "verite": [g for g, x in zip(ref.groupes, v) if x],
                        "signale": [(g, round(x, 2)) for g, x in zip(ref.groupes, p) if x > 0]})
        print(f"\r{i + 1}/{n}", end="", file=sys.stderr)
    print(file=sys.stderr)

    def met(c):
        pr = c["VP"] / max(1, c["VP"] + c["FP"])
        rc = c["VP"] / max(1, c["VP"] + c["FN"])
        f1 = 2 * pr * rc / max(1e-9, pr + rc)
        fpr = c["FP"] / max(1, c["FP"] + c["VN"])
        return {"precision": round(pr, 3), "rappel": round(rc, 3), "f1": round(f1, 3),
                "taux_fausses_alertes": round(fpr, 4), **{k: c[k] for k in ("VP", "FP", "FN", "VN")}}

    res = {
        "echantillons": n,
        "transcription_modele_identique_humain": round(exact_modele / n, 3),
        "temps_moyen_s": round(duree_calcul / n, 2),
        "facteur_temps_reel": round(duree_calcul / max(duree_audio, 1e-9), 2),
        "par_seuil": {f"confiance>={s}": {"global": met(cpt[s]),
                                           **{c: met(x) for c, x in sorted(par_cat[s].items())}} for s in SEUILS},
    }
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if o.sortie:
        with open(o.sortie, "w", encoding="utf-8") as f:
            json.dump({"resultats": res, "details": details}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
