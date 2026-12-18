"""Retour structuré (JSON) : verset -> mots -> phonèmes, remarques avec niveau de confiance."""
from __future__ import annotations

from .comparaison import Comparaison, niveau
from .reference import Reference

# Avertissement obligatoire (Quran Muaalem License 1.0, §2.1) : traductions officielles, mot pour mot.
AVIS_IA = {
    "fr": ("Cet Enseignant du Coran est un modèle d'intelligence artificielle qui peut commettre des erreurs. "
           "Il n'est destiné qu'à l'assistance et ne doit pas être considéré comme fiable. Il ne remplace pas "
           "un enseignant compétent et dûment autorisé, car le Coran n'est reçu que par transmission orale "
           "(mushafahah)."),
    "ar": ("هذا المعلّم القرآني نموذج ذكاء اصطناعي قد يخطئ؛ فهو للإعانة فقط ولا يُعتمد عليه، وليس بديلاً عن "
           "معلّمٍ مُتقِنٍ مُجاز؛ لأنّ القرآن لا يُؤخذ إلا بالمشافهة."),
}
AVERTISSEMENT = ("Analyse automatique : les remarques signalent des écarts PROBABLES. " + AVIS_IA["fr"])
SEUIL_AFFICHAGE = 0.45            # en dessous : remarque « à vérifier » seulement


def _fusionner(m: dict) -> None:
    """Regroupe les remarques d'un même mot : mot entier omis, sons omis, sons en trop."""
    rq = m["remarques"]
    attendus = [p for p in m["phonemes"] if p["attendu"]]
    omis = [p for p in attendus if p["statut"] == "omis"]
    if attendus and len(omis) / len(attendus) >= 0.6:
        sc = max((r["score"] for r in rq if r["type"] in ("omission", "voyelle")), default=0.6)
        autres = [r for r in rq if r["type"] not in ("omission", "voyelle", "ajout")]
        m["remarques"] = [{"type": "omission", "message": "Mot non récité (ou non entendu).", "confiance": niveau(sc),
                           "score": round(sc, 2), "source": "comparaison"}] + autres
        return
    for typ, debut in (("omission", "Sons non entendus"), ("ajout", "Sons en trop")):
        grp = [r for r in rq if r["type"] == typ]
        if len(grp) >= 2:
            sons = [r["message"].split("« ", 1)[1].split(" »", 1)[0] for r in grp if "« " in r["message"]]
            sc = max(r["score"] for r in grp)
            rq = [r for r in rq if r["type"] != typ] + [{
                "type": typ, "message": f"{debut} : " + ", ".join(f"« {x} »" for x in sons) + ".",
                "confiance": niveau(sc), "score": round(sc, 2), "source": "comparaison"}]
    m["remarques"] = rq


def construire(ref: Reference, s, comp: Comparaison, qualite, decalage: float, temps: dict) -> dict:
    mots = [{"index": k, "texte": m, "statut": "ok", "debut": None, "fin": None,
             "phonemes": [], "remarques": []} for k, m in enumerate(ref.mots)]
    for g in comp.groupes:
        m = mots[ref.mot_du_groupe[g.r]]
        d, f = (round(g.debut + decalage, 2), round(g.fin + decalage, 2)) if g.debut >= 0 else (None, None)
        if d is not None and g.statut != "omis":
            m["debut"] = d if m["debut"] is None else min(m["debut"], d)
            m["fin"] = f if m["fin"] is None else max(m["fin"], f)
        sc = max((r.confiance for r in g.remarques), default=0.0 if g.statut == "ok" else 0.2)
        m["phonemes"].append({"_cle": (g.r, 0), "attendu": g.attendu, "entendu": g.entendu, "statut": g.statut, "debut": d, "fin": f,
                              "score": round(sc, 2)})
        m["remarques"] += [r.dict() for r in g.remarques]
    for r_prec, g in comp.ajouts:
        k = ref.mot_du_groupe[r_prec] if r_prec >= 0 else 0
        mots[k]["remarques"] += [r.dict() for r in g.remarques]
        mots[k]["phonemes"].append({"_cle": (r_prec, 1), "attendu": "", "entendu": g.entendu, "statut": "ajout",
                                    "debut": round(g.debut + decalage, 2), "fin": round(g.fin + decalage, 2),
                                    "score": round(max((r.confiance for r in g.remarques), default=0.2), 2)})

    for m in mots:
        m["phonemes"].sort(key=lambda p: p["_cle"])
        for p in m["phonemes"]:
            del p["_cle"]
        _fusionner(m)
    nb_ecarts = 0
    for m in mots:
        n = sum(1 for p in m["phonemes"] if p["attendu"])
        omis = sum(1 for p in m["phonemes"] if p["statut"] == "omis")
        fortes = [r for r in m["remarques"] if r["score"] >= SEUIL_AFFICHAGE]
        if n and omis / n >= 0.6:
            m["statut"] = "omis"
        elif fortes:
            m["statut"] = "ecart"
        elif m["remarques"]:
            m["statut"] = "a_verifier"
        nb_ecarts += m["statut"] in ("ecart", "omis")
        m["remarques"].sort(key=lambda r: -r["score"])

    if comp.score < 0.4:
        statut = "non_reconnu"
    elif not qualite.utilisable:
        statut = "audio_insuffisant"
    else:
        statut = "ok" if nb_ecarts == 0 else "ecarts"
    return {
        "verset": f"{ref.sourate}:{ref.verset}",
        "statut": statut,
        "score": round(comp.score, 3),
        "mots": mots,
        "attendu": ref.phonemes,
        "entendu": s.phonemes,
        "qualite": {**qualite.__dict__, "utilisable": qualite.utilisable},
        "temps": temps,
        "avertissement": AVERTISSEMENT,
        "avis_ia": AVIS_IA,
    }
