"""Exporte la référence phonétique (Hafs) de chaque verset pour l'analyse SUR L'APPAREIL dans Nour.

Un fichier par sourate : tajwid/ref/SSS.json = {"verset": {"g": [groupes de phonèmes],
"m": [mot de chaque groupe], "n": nombre de mots, "l": {indice: [longueurs de madd permises]}}}.
Seules les longueurs qui diffèrent de la longueur écrite sont gardées.

Usage : python outils/exporter_references.py ../tajwid/ref [--sourates 1,112] [--processus 4]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

def sourate(args) -> tuple[int, int, int]:
    s, dossier = args
    import quran_transcript as qt
    from nour_moteur.reference import reference
    out = {}
    v = 1
    while True:
        try:
            qt.Aya(s, v).get()
        except Exception:
            break
        r = reference(s, v)
        lp = {}
        for i, perm in enumerate(r.longueurs_permises):
            if perm and set(perm) != {len(r.groupes[i])}:
                lp[str(i)] = sorted(perm)
        e = {"g": r.groupes, "m": list(r.mot_du_groupe), "n": len(r.mots)}
        if lp:
            e["l"] = lp
        out[str(v)] = e
        v += 1
    with open(os.path.join(dossier, f"{s:03d}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    return s, v - 1, os.path.getsize(os.path.join(dossier, f"{s:03d}.json"))


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("dossier")
    a.add_argument("--sourates", default="")
    a.add_argument("--processus", type=int, default=os.cpu_count())
    o = a.parse_args()
    os.makedirs(o.dossier, exist_ok=True)
    liste = [int(x) for x in o.sourates.split(",")] if o.sourates else list(range(1, 115))
    with ProcessPoolExecutor(o.processus) as ex:
        for s, n, taille in ex.map(sourate, [(s, o.dossier) for s in liste]):
            print(f"sourate {s:3d} : {n:3d} versets, {taille / 1024:.0f} Ko", flush=True)


if __name__ == "__main__":
    main()
