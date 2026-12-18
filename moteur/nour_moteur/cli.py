"""Ligne de commande : python -m nour_moteur.cli enregistrement.wav --sourate 1 --verset 2"""
from __future__ import annotations

import argparse
import json
import sys

COULEUR = {"ok": "\033[32m", "ecart": "\033[31m", "omis": "\033[33m", "a_verifier": "\033[36m"}


def afficher(r: dict) -> None:
    q = r["qualite"]
    print(f"Verset {r['verset']} · {r['statut']} · score {r['score']:.0%} · {q['duree']} s, signal/bruit {q['rsb_db']} dB")
    for rq in q["remarques"]:
        print("  ⚠", rq)
    for m in r["mots"]:
        c = COULEUR.get(m["statut"], "")
        t = f"{m['debut']:.2f}–{m['fin']:.2f} s" if m["debut"] is not None else "—"
        print(f"  {c}{m['texte']}\033[0m  [{m['statut']}] {t}")
        for rq in m["remarques"]:
            print(f"      · {rq['message']}  (confiance {rq['confiance']}, {rq['score']})")
    tp = r["temps"]
    print(f"temps : analyse {tp['total_s']} s pour {tp['audio_s']} s d'audio (modèle {tp['modele_s']} s)")
    print(r["avis_ia"]["fr"])
    print(r["avis_ia"]["ar"])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="nour-analyse", description="Analyse la récitation d'un verset (écarts probables).")
    p.add_argument("audio", nargs="+", help="fichier(s) audio (wav, mp3, m4a, webm…)")
    p.add_argument("--sourate", "-s", type=int, required=True)
    p.add_argument("--verset", "-v", type=int, required=True, help="verset du premier fichier (les suivants : versets suivants)")
    p.add_argument("--json", action="store_true", help="sortie JSON")
    p.add_argument("--sans-detecteurs", action="store_true")
    a = p.parse_args(argv)

    from .analyse import Moteur
    m = Moteur()
    for k, f in enumerate(a.audio):
        r = m.analyser(f, a.sourate, a.verset + k, detecteurs=not a.sans_detecteurs)
        if a.json:
            json.dump(r, sys.stdout, ensure_ascii=False, indent=2)
            print()
        else:
            afficher(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
