"""Étape 2 : comparaison phonème par phonème et retour structuré, avec niveau de confiance."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import quran_transcript as qt

from .acoustique import Sortie
from .alignement import PROCHES, aligner_groupes, decomposer, meme_nasale, temps_des_groupes, viterbi_ctc
from .config import TRAMES_PAR_SEC
from .reference import Reference, est_madd

NOM_VOYELLE = {"\u064e": "fatha (a)", "\u064f": "damma (ou)", "\u0650": "kasra (i)", "": "soukoun (sans voyelle)"}
NOM_MADD = {"ا": "â", "ۥ": "oû", "ۦ": "î"}
EMPHATIQUES = {frozenset(p) for p in ["سص", "تط", "دض", "ذظ", "زظ", "قك", "حه", "دط"]}
QALQALA = "ڇ"
NASALES = set("نمں۾")
CACHES = set("ں۾")                      # noon / mîm cachés (ikhfa)
LETTRE_NASALE = {"ن": "ن", "ں": "ن", "م": "م", "۾": "م"}


def niveau(c: float) -> str:
    return "élevée" if c >= 0.75 else "moyenne" if c >= 0.45 else "faible"


@dataclass
class Remarque:
    type: str                 # voyelle | lettre | emphase | chadda | madd | omission | ajout | tafkhim
    message: str
    confiance: float          # 0–1
    source: str = "comparaison"

    def dict(self) -> dict:
        return {"type": self.type, "message": self.message, "confiance": niveau(self.confiance),
                "score": round(self.confiance, 2), "source": self.source}


@dataclass
class Groupe:
    r: int                    # index du groupe attendu
    attendu: str
    entendu: str              # "" si omis
    h: int | None
    debut: float              # secondes (dans l'audio analysé)
    fin: float
    statut: str               # ok | ecart | omis
    remarques: list[Remarque] = field(default_factory=list)


@dataclass
class Comparaison:
    groupes: list[Groupe]
    ajouts: list[tuple[int, Groupe]]     # (index du groupe attendu qui précède, groupe ajouté)
    hyp_groupes: list[str]
    hyp_temps: list[tuple[float, float]]
    plages_car: list[tuple[int, int]]
    score: float


class Fenetre:
    """Probabilité maximale d'un phonème dans une fenêtre de trames (le CTC produit des pics)."""

    def __init__(self, s: Sortie):
        self.lp = s.logprobs["phonemes"]
        self.id = {v: k for k, v in s.vocab["phonemes"].items()}

    def p(self, car: str, debut: float, fin: float, marge: int = 1) -> float:
        k = self.id.get(car)
        if k is None:
            return 0.0
        a = max(0, int(debut * TRAMES_PAR_SEC) - marge)
        b = min(len(self.lp), int(np.ceil(fin * TRAMES_PAR_SEC)) + marge)
        if b <= a:
            return 0.0
        return float(np.exp(self.lp[a:b, k].max()))


def _confiance_substitution(fe: Fenetre, r: str, h: str, d: float, f: float) -> float:
    r_seul = [c for c in set(r) if c not in h]
    h_seul = [c for c in set(h) if c not in r]
    p_ref = max((fe.p(c, d, f) for c in r_seul), default=0.0)
    p_hyp = float(np.mean([fe.p(c, d, f) for c in h_seul])) if h_seul else 0.8
    return max(0.0, min(1.0, p_hyp * (1 - p_ref)))


def _decrire(r: str, h: str, permises: set | None) -> tuple[str, str]:
    if est_madd(r) and est_madd(h) and r[0] == h[0]:
        p = sorted(permises or {len(r)})
        att = f"{p[0]}" if len(p) == 1 else f"{p[0]} à {p[-1]}"
        return "madd", f"Prolongation « {NOM_MADD.get(r[0], r[0])} » : {att} temps attendus, environ {len(h)} entendus."
    if est_madd(r):
        return "madd", f"Voyelle longue « {NOM_MADD.get(r[0], r[0])} » attendue, « {h} » entendu."
    cr, vr = decomposer(r)
    ch, vh = decomposer(h)
    if cr.replace(QALQALA, "") == ch.replace(QALQALA, "") and vr == vh:
        if QALQALA in cr:
            return "qalqala", f"Qalqala (rebond) attendue sur « {cr[0]} »."
        return "qalqala", f"Qalqala ajoutée sur « {cr[0]} » alors qu'il n'en faut pas."
    nas_r, nas_h = cr.rstrip(QALQALA), ch.rstrip(QALQALA)
    if meme_nasale(nas_r, nas_h) and vr == vh:
        if CACHES & set(nas_r) and not CACHES & set(nas_h):
            return "ghunna", f"« {LETTRE_NASALE.get(nas_r[0], nas_r[0])} » doit être caché avec ghunna (ikhfa), il a été prononcé clairement."
        if CACHES & set(nas_h) and not CACHES & set(nas_r):
            return "ghunna", f"« {LETTRE_NASALE.get(nas_r[0], nas_r[0])} » doit être prononcé clairement, sans ikhfa."
        if len(nas_r) > len(nas_h):
            return "ghunna", f"Ghunna (nasalisation) trop courte sur « {LETTRE_NASALE.get(nas_r[0], nas_r[0])} » : environ {len(nas_r)} temps attendus."
        if len(nas_r) < len(nas_h):
            return "ghunna", f"Ghunna (nasalisation) trop longue ou ajoutée sur « {LETTRE_NASALE.get(nas_r[0], nas_r[0])} »."
    if cr == ch:
        return "voyelle", f"Sur « {cr[0]} » : {NOM_VOYELLE.get(vr, vr)} attendue, {NOM_VOYELLE.get(vh, vh)} entendue."
    if cr[0] == ch[0]:
        if len(cr) > len(ch):
            return "chadda", f"« {cr[0]} » doit être doublée (chadda)."
        return "chadda", f"« {cr[0]} » a été doublée alors qu'elle est simple."
    if est_madd(h):
        return "lettre", f"« {r} » attendu, voyelle longue entendue."
    t = "emphase" if frozenset((cr[0], ch[0])) in EMPHATIQUES else "lettre"
    return t, f"Lettre « {cr[0]} » attendue, « {ch[0]} » entendue."


def comparer(ref: Reference, s: Sortie) -> Comparaison:
    hyp = qt.chunck_phonemes(s.phonemes)
    fe = Fenetre(s)
    T = len(fe.lp)
    ids = [fe.id[c] for c in s.phonemes if c in fe.id]
    plages = viterbi_ctc(fe.lp, ids) if ids else []
    htemps = temps_des_groupes(hyp, plages, T) if hyp else []
    paires = aligner_groupes(ref.groupes, hyp, ref.longueurs_permises)

    groupes: list[Groupe] = []
    ajouts: list[tuple[int, Groupe]] = []
    for p in paires:
        if p.r is None:
            d, f = htemps[p.h]
            g = Groupe(-1, "", hyp[p.h], p.h, d, f, "ajout")
            conf = float(np.mean([fe.p(c, d, f) for c in set(hyp[p.h])]))
            g.remarques.append(Remarque("ajout", f"Son en trop : « {hyp[p.h]} ».", conf))
            ajouts.append((groupes[-1].r if groupes else -1, g))
            continue
        r = ref.groupes[p.r]
        if p.h is None:
            groupes.append(Groupe(p.r, r, "", None, -1.0, -1.0, "omis"))
            continue
        h = hyp[p.h]
        d, f = htemps[p.h]
        g = Groupe(p.r, r, h, p.h, d, f, "ok" if p.cout == 0 else "ecart")
        if p.cout > 0:
            typ, msg = _decrire(r, h, ref.longueurs_permises[p.r])
            conf = 0.5 if typ == "madd" else _confiance_substitution(fe, r, h, d, f)
            g.remarques.append(Remarque(typ, msg, conf))
        groupes.append(g)

    # temps et confiance des groupes omis : entre les voisins entendus
    for i, g in enumerate(groupes):
        if g.statut != "omis":
            continue
        avant = next((x.fin for x in reversed(groupes[:i]) if x.fin >= 0), 0.0)
        apres = next((x.debut for x in groupes[i + 1:] if x.debut >= 0), T / TRAMES_PAR_SEC)
        g.debut, g.fin = avant, max(apres, avant)
        p_ref = max((fe.p(c, avant, max(apres, avant + 0.04), marge=2) for c in set(g.attendu)), default=0.0)
        if est_madd(g.attendu):
            msg = f"Voyelle longue « {NOM_MADD.get(g.attendu[0], g.attendu[0])} » non entendue."
        else:
            msg = f"Son « {g.attendu} » non entendu."
        g.remarques.append(Remarque("omission", msg, 1 - p_ref))

    ok = sum(1 for g in groupes if g.statut == "ok")
    return Comparaison(groupes, ajouts, hyp, htemps, plages, ok / max(1, len(ref.groupes)))
