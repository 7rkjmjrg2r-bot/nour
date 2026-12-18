"""Détecteur 1 : durée des prolongations (madd), mesurée sur l'audio et rapportée au rythme du récitant.

Unité (1 temps / haraka) : estimée à partir des syllabes courtes (consonne + voyelle brève) du même
enregistrement, car chacun récite à son propre tempo. On combine deux indices indépendants :
  - la durée mesurée (alignement temporel) convertie en temps ;
  - le nombre de temps « écrit » par le modèle (répétition du symbole de madd).
Une remarque n'a une confiance élevée que si les deux indices concordent.
"""
from __future__ import annotations

import numpy as np

from ..alignement import decomposer
from ..comparaison import NOM_MADD, Remarque
from ..reference import est_madd

# Correspondance durée -> temps, calibrée sur qdat_bench (908 madd annotés par des humains,
# voir eval/calibrer_madd.py). BRUT = durée du madd / durée médiane d'une syllabe brève du même
# enregistrement. La relation n'est pas linéaire : les madd longs s'étirent davantage.
BRUT = [1.25, 1.6, 3.78, 5.8, 9.2, 12.82]
TEMPS = [1, 2, 3, 4, 5, 6]


def unite(comp) -> float | None:
    """Durée médiane d'une syllabe brève (consonne + voyelle courte) dans cet enregistrement."""
    durees = []
    for g, (d, f) in zip(comp.hyp_groupes, comp.hyp_temps):
        c, v = decomposer(g)
        if v and len(c) == 1 and not est_madd(g):
            durees.append(f - d)
    if len(durees) < 3:
        return None
    return float(np.median(durees))


def en_temps(rapport: float) -> float:
    if rapport > BRUT[-1]:
        return TEMPS[-1] + (rapport - BRUT[-1]) / 3.6
    return float(np.interp(rapport, BRUT, TEMPS))


# Mesure combinée (syllabe porteuse + madd) / unité : robuste quand le modèle ne « voit » pas le madd
# (il le fond alors dans la syllabe précédente). Médianes observées sur qdat_bench selon la longueur
# annotée par un humain : 2 temps -> 2,4 ; 3 -> 4,3 ; 4 -> 6,5 (eval/calibrer_madd.py).
COMB = [1.2, 2.4, 4.3, 6.5, 9.5, 13.0]


def en_temps_comb(rapport: float) -> float:
    if rapport > COMB[-1]:
        return TEMPS[-1] + (rapport - COMB[-1]) / 3.5
    if rapport < COMB[0]:
        return rapport / COMB[0]
    return float(np.interp(rapport, COMB, TEMPS))


def mesures(ref, comp) -> list[dict]:
    """Pour chaque madd attendu : temps mesurés (syllabe + madd), temps écrits par le modèle, longueurs permises."""
    u = unite(comp)
    out = []
    if not u:
        return out
    index = {g.r: g for g in comp.groupes}
    for g in comp.groupes:
        if not est_madd(g.attendu) or g.r == 0:
            continue
        prec = index.get(g.r - 1)
        if prec is None or prec.h is None or est_madd(prec.attendu):
            continue
        meme = g.h is not None and est_madd(g.entendu) and g.entendu[0] == g.attendu[0]
        if g.h is not None and not meme:
            continue  # madd remplacé par autre chose : décrit par la comparaison
        d = prec.fin - prec.debut + ((g.fin - g.debut) if meme else 0)
        out.append({"groupe": g, "mesure": en_temps_comb(d / u), "modele": len(g.entendu) if meme else 0,
                    "permises": sorted(ref.longueurs_permises[g.r] or {len(g.attendu)})})
    return out


def appliquer(ref, sortie, comp) -> None:
    for m in mesures(ref, comp):
        g, duree, mod, perm = m["groupe"], m["mesure"], m["modele"], m["permises"]
        lo, hi = perm[0], perm[-1]
        # le compte du modèle est précis jusqu'à 4 temps (erreur moyenne 0,15) puis plafonne :
        # au-delà, c'est la durée mesurée qui départage 4, 5 et 6 temps
        est = mod if 0 < mod < 4 else max(mod, duree) if mod else duree
        nom = NOM_MADD.get(g.attendu[0], g.attendu[0])
        att = f"{lo}" if lo == hi else f"{lo} à {hi}"
        g.remarques = [r for r in g.remarques if r.type not in ("madd", "omission")]
        court = mod < lo and duree < lo - 0.75
        long_ = mod > hi and duree > hi + 1.5
        if court:
            # deux indices concordants et nets -> confiance moyenne/élevée ; sinon faible
            if mod == 0:
                # madd non transcrit : seule la durée parle, et le modèle en rate beaucoup
                conf = 0.6 if duree < lo - 1.4 else 0.5 if duree < lo - 1.1 else 0.35
            else:
                fort = duree < lo - 1.25 and mod <= lo - 2
                conf = 0.75 if fort else 0.5 if duree < lo - 1 else 0.35
            if mod == 0 and lo <= 2:
                msg = f"Voyelle longue « {nom} » raccourcie : elle doit durer au moins 2 temps."
                typ = "voyelle"
            else:
                msg = (f"Prolongation « {nom} » trop courte : {att} temps attendus, "
                       f"environ {max(1, round(est))} entendus.")
                typ = "madd"
            g.remarques.append(Remarque(typ, msg, conf, "madd"))
            g.statut = "ecart"
        elif long_:
            conf = 0.75 if duree > hi + 2.5 and mod >= hi + 2 else 0.5
            g.remarques.append(Remarque("madd", f"Prolongation « {nom} » trop longue : {att} temps attendus, "
                                        f"environ {round(est)} entendus.", conf, "madd"))
            g.statut = "ecart"
        elif g.statut in ("ecart", "omis") and not g.remarques:
            # le modèle n'a pas transcrit ce madd, mais la durée mesurée est compatible : on ne signale rien
            g.statut = "ok" if g.statut == "ecart" else "a_verifier"
