"""Détecteur 3 : voyelles courtes (harakat).

Reclasse les écarts trouvés par la comparaison en erreurs de voyelle lisibles :
  - voyelle courte allongée (un madd ajouté après une syllabe brève : « عِلْمَ » -> « عِلْمَا ») ;
  - voyelle longue raccourcie (madd attendu mais non entendu) ;
  - voyelle remplacée (fatha / damma / kasra / soukoun) : déjà décrite, la confiance vient de la
    comparaison des probabilités des deux voyelles dans la fenêtre du son.
"""
from __future__ import annotations

from ..alignement import decomposer
from ..comparaison import NOM_MADD, Remarque
from ..reference import est_madd

VOYELLE_DU_MADD = {"ا": "\u064e", "ۥ": "\u064f", "ۦ": "\u0650"}


def appliquer(ref, sortie, comp) -> None:
    index = {g.r: g for g in comp.groupes}
    # 1. madd ajouté juste après une syllabe brève de même timbre
    reste = []
    for r_prec, aj in comp.ajouts:
        prec = index.get(r_prec)
        if prec is not None and est_madd(aj.entendu) and not est_madd(prec.attendu):
            c, v = decomposer(prec.attendu)
            if v and VOYELLE_DU_MADD.get(aj.entendu[0]) == v:
                conf = aj.remarques[0].confiance if aj.remarques else 0.6
                prec.remarques.append(Remarque(
                    "voyelle", f"Voyelle brève allongée sur « {c[0]} » : elle doit rester courte (1 temps).",
                    conf, "harakat"))
                prec.statut = "ecart"
                continue
        reste.append((r_prec, aj))
    comp.ajouts[:] = reste
    # 2. madd attendu mais non entendu : traité par le détecteur madd, qui vérifie la durée réelle
    #    (le modèle « rate » souvent un madd bien prononcé ; la durée de la syllabe tranche)
