"""Détecteur 2 : lettres emphatiques (tafkhim) / légères (tarqiq).

Le modèle prédit pour chaque son la caractéristique « tafkhim ou tarqiq » (avec une probabilité).
On la compare à la valeur attendue d'après le texte (sifat de référence). On ne traite que les
consonnes : la couleur d'un alif suit celle de la lettre qui le précède et serait comptée deux fois.
"""
from __future__ import annotations

from ..comparaison import Remarque
from ..reference import est_madd

LOURDES = set("صضطظقغخ")
SEUIL = 0.80           # probabilité minimale de la prédiction contraire


def _tafkhim(sifa):
    x = getattr(sifa, "tafkheem_or_taqeeq", None)
    if x is None:
        return None, 0.0
    if isinstance(x, str):
        return x, 1.0
    return x.text, float(x.prob)


def appliquer(ref, sortie, comp) -> None:
    for g in comp.groupes:
        if g.h is None or est_madd(g.attendu) or g.h >= len(sortie.sifat):
            continue
        attendu, _ = _tafkhim(ref.sifat[g.r])
        predit, p = _tafkhim(sortie.sifat[g.h])
        if attendu is None or predit is None:
            continue
        lourd_att = attendu in ("mofakham", "low_mofakham")
        lourd_pred = predit in ("mofakham", "low_mofakham")
        lettre = g.attendu[0]
        # renforce une substitution emphatique déjà trouvée (ص -> س…) si la sifa concorde
        for r in g.remarques:
            if r.type == "emphase" and lourd_att != lourd_pred:
                r.confiance = max(r.confiance, min(0.95, 0.5 + 0.5 * p))
        if lourd_att == lourd_pred or p < SEUIL:
            continue
        if g.entendu and g.entendu[0] != lettre and any(r.type == "emphase" for r in g.remarques):
            continue                                          # déjà signalé comme substitution
        if lourd_att:
            msg = f"« {lettre} » doit être prononcée emphatique (lourde, tafkhim)."
        elif lettre in "رل":
            msg = f"« {lettre} » doit rester légère ici (tarqiq)."
        else:
            msg = f"« {lettre} » est une lettre légère : ne pas l'alourdir (tarqiq)."
        g.remarques.append(Remarque("emphase", msg, min(0.9, (p - SEUIL) / (1 - SEUIL) * 0.4 + 0.45), "emphatiques"))
        g.statut = "ecart"
