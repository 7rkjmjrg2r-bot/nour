"""Ligne de commande : python -m nour_moteur.cli enregistrement.wav --sourate 1 --verset 2"""
from __future__ import annotations

import argparse
import json
import sys
import time


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="nour-analyse", description="Analyse la récitation d'un verset (écarts probables).")
    p.add_argument("audio", help="fichier audio (wav, mp3, m4a, webm…)")
    p.add_argument("--sourate", "-s", type=int, required=True)
    p.add_argument("--verset", "-v", type=int, required=True)
    p.add_argument("--json", action="store_true", help="sortie JSON brute")
    a = p.parse_args(argv)

    from . import audio, vad
    from .acoustique import ModeleAcoustique
    from .reference import reference

    t0 = time.time()
    brut = audio.charger(a.audio)
    q = audio.mesurer(brut)
    w, decal, segs = vad.rogner(audio.nettoyer(brut))
    ref = reference(a.sourate, a.verset)
    m = ModeleAcoustique()
    s = m(w, ref)
    import quran_transcript as qt
    ecarts = qt.explain_error(ref.uthmani, ref.phonemes, s.phonemes, ref.mappings)
    res = {
        "verset": f"{a.sourate}:{a.verset}",
        "qualite": q.__dict__,
        "parole": [(round(x.debut, 2), round(x.fin, 2)) for x in segs],
        "attendu": ref.phonemes,
        "entendu": s.phonemes,
        "identique": ref.phonemes == s.phonemes,
        "ecarts_bruts": [{"type": e.error_type, "operation": e.speech_error_type,
                          "attendu": e.expected_ph, "entendu": e.preditected_ph,
                          "mots": ref.mots_de_plage(*e.ph_pos)} for e in ecarts],
        "temps": {"chargement_modele_s": m.chargement_s, "calcul_s": s.calcul_s, "total_s": round(time.time() - t0, 2)},
    }
    if a.json:
        json.dump(res, sys.stdout, ensure_ascii=False, indent=2)
        print()
    else:
        print(f"Verset {res['verset']} · {q.duree} s · signal/bruit {q.rsb_db} dB " + " ".join(q.remarques))
        print("attendu :", ref.phonemes)
        print("entendu :", s.phonemes)
        if not ecarts:
            print("Aucun écart détecté.")
        for e in res["ecarts_bruts"]:
            mots = " ".join(ref.mots[i] for i in e["mots"])
            print(f"  · {e['type']} ({e['operation']}) « {e['attendu']} » → « {e['entendu']} »  [{mots}]")
        print(f"temps : modèle chargé en {m.chargement_s} s, analyse {s.calcul_s} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
