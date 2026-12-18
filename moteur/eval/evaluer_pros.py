"""Fausses alertes sur des récitations professionnelles (Hafs) : on attend AUCUN écart.

Fichiers nommés à la manière d'EveryAyah : <récitant>_SSSVVV.mp3 (ex. Husary_128kbps_001001.mp3).
Les enregistrements ne sont pas fournis (droits des récitants) ; téléchargez-les depuis everyayah.com.

Mesures : part des versets signalés « avec écarts », nombre de remarques affichées (confiance >= 0,45)
par verset et par détecteur, temps de calcul.

Usage : python eval/evaluer_pros.py dossier/ [--sortie res.json]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from nour_moteur.analyse import Moteur  # noqa: E402
from nour_moteur.rapport import SEUIL_AFFICHAGE  # noqa: E402

NOM = re.compile(r"^(?P<recitant>.+)_(?P<s>\d{3})(?P<v>\d{3})\.(mp3|wav|ogg|flac)$")


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("dossier")
    a.add_argument("--sortie", default="")
    o = a.parse_args()

    fichiers = sorted(f for f in os.listdir(o.dossier) if NOM.match(f))
    moteur = Moteur()
    par_recitant = collections.defaultdict(lambda: {"versets": 0, "signales": 0, "remarques": 0})
    par_type = collections.Counter()
    exemples, temps, rtf = [], [], []
    for f in fichiers:
        m = NOM.match(f)
        rec = m["recitant"]
        r = moteur.analyser(os.path.join(o.dossier, f), int(m["s"]), int(m["v"]))
        temps.append(r["temps"]["total_s"])
        rtf.append(r["temps"]["total_s"] / max(r["temps"]["audio_s"], 0.1))
        aff = [(mot["texte"], q) for mot in r["mots"] for q in mot["remarques"] if q["score"] >= SEUIL_AFFICHAGE]
        p = par_recitant[rec]
        p["versets"] += 1
        p["signales"] += r["statut"] != "ok"
        p["remarques"] += len(aff)
        for mot, q in aff:
            par_type[f'{q["source"]}/{q["type"]}'] += 1
            exemples.append({"fichier": f, "mot": mot, "message": q["message"], "confiance": q["confiance"]})
        print(f"{f:45s} {r['statut']:10s} score={r['score']:.2f} remarques={len(aff)} {r['temps']['total_s']:.1f}s",
              file=sys.stderr)

    n = len(fichiers)
    res = {
        "versets": n,
        "versets_signales": sum(p["signales"] for p in par_recitant.values()),
        "remarques_par_verset": round(sum(p["remarques"] for p in par_recitant.values()) / max(n, 1), 3),
        "par_recitant": par_recitant,
        "par_detecteur": dict(par_type.most_common()),
        "temps_moyen_s": round(sum(temps) / max(n, 1), 2),
        "temps_max_s": round(max(temps, default=0), 2),
        "facteur_temps_reel": round(sum(rtf) / max(n, 1), 2),
        "exemples": exemples,
    }
    texte = json.dumps(res, ensure_ascii=False, indent=1)
    if o.sortie:
        with open(o.sortie, "w", encoding="utf-8") as fh:
            fh.write(texte)
    print(texte)


if __name__ == "__main__":
    main()
