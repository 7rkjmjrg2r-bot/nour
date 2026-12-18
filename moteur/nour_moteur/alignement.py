"""Étape 2 : alignement de ce qui a été prononcé sur le texte attendu.

1. Alignement des GROUPES de phonèmes (consonne + voyelle, suite de madd…) par programmation dynamique
   pondérée : une voyelle différente coûte moins qu'une lettre différente, et un madd dont la longueur
   est permise (ou à 1 temps près) ne coûte rien.
2. Alignement TEMPOREL (Viterbi CTC) des phonèmes reconnus sur les trames du modèle : début et fin
   de chaque phonème, en secondes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import TRAMES_PAR_SEC
from .reference import est_madd

VOYELLES = "\u064e\u064f\u0650"       # fatha, damma, kasra (écriture phonétique)
NAS = set("نمں۾")
FAMILLE_NASALE = str.maketrans("ں۾", "نم")


def meme_nasale(a: str, b: str) -> bool:
    """Même lettre nasale (ن / ں caché, ou م / ۾ caché), répétée un nombre quelconque de fois."""
    a, b = a.replace("ڇ", ""), b.replace("ڇ", "")
    if not a or not b or not set(a) <= NAS or not set(b) <= NAS:
        return False
    fa, fb = set(a.translate(FAMILLE_NASALE)), set(b.translate(FAMILLE_NASALE))
    return len(fa) == 1 and fa == fb
PROCHES = {frozenset(p) for p in ["سص", "تط", "دض", "ذظ", "زظ", "ذز", "ثس", "قك", "حه", "عء", "غخ", "ضظ", "دط"]}


def decomposer(g: str) -> tuple[str, str]:
    """Groupe -> (consonnes, voyelle). Ex. 'للَ' -> ('لل', 'َ') ; 'ن' -> ('ن', '') ; 'اا' -> ('اا', '')."""
    v = "".join(c for c in g if c in VOYELLES)
    return "".join(c for c in g if c not in VOYELLES), v


def cout(r: str, h: str, permises: set | None) -> float:
    if r == h:
        return 0.0
    if est_madd(r) and est_madd(h):
        if r[0] != h[0]:
            return 0.9
        if permises and min(abs(len(h) - p) for p in permises) <= 1:
            return 0.0
        return 0.35
    if est_madd(r) or est_madd(h):
        return 1.2
    cr, vr = decomposer(r)
    ch, vh = decomposer(h)
    if cr.replace("ڇ", "") == ch.replace("ڇ", ""):
        return 0.4 if vr == vh else 0.6                 # qalqala en plus ou en moins
    if meme_nasale(cr, ch) and vr == vh:
        return 0.4                                      # ghunna / ikhfa (longueur ou noon caché)
    if cr == ch:
        return 0.5                                      # même lettre, voyelle différente
    if cr[0] == ch[0]:
        return 0.45                                     # chadda (doublement) en plus ou en moins
    if frozenset((cr[0], ch[0])) in PROCHES:
        return 0.6 if vr == vh else 0.8
    return 1.0


@dataclass
class Paire:
    r: int | None          # index du groupe attendu (None = son ajouté)
    h: int | None          # index du groupe entendu (None = son omis)
    cout: float


def aligner_groupes(ref: list[str], hyp: list[str], permises: list) -> list[Paire]:
    n, m = len(ref), len(hyp)
    D = np.zeros((n + 1, m + 1))
    D[1:, 0] = np.cumsum([0.8 if est_madd(g) else 1.0 for g in ref])
    D[0, 1:] = np.cumsum([0.8 if est_madd(g) else 1.0 for g in hyp])
    C = np.zeros((n, m))
    for i in range(n):
        for j in range(m):
            C[i, j] = cout(ref[i], hyp[j], permises[i])
    for i in range(1, n + 1):
        di = 0.8 if est_madd(ref[i - 1]) else 1.0
        for j in range(1, m + 1):
            dj = 0.8 if est_madd(hyp[j - 1]) else 1.0
            D[i, j] = min(D[i - 1, j - 1] + C[i - 1, j - 1], D[i - 1, j] + di, D[i, j - 1] + dj)
    out, i, j = [], n, m
    while i or j:
        if i and j and abs(D[i, j] - D[i - 1, j - 1] - C[i - 1, j - 1]) < 1e-9:
            out.append(Paire(i - 1, j - 1, float(C[i - 1, j - 1])))
            i, j = i - 1, j - 1
        elif i and abs(D[i, j] - D[i - 1, j] - (0.8 if est_madd(ref[i - 1]) else 1.0)) < 1e-9:
            out.append(Paire(i - 1, None, 1.0))
            i -= 1
        else:
            out.append(Paire(None, j - 1, 1.0))
            j -= 1
    return out[::-1]


def viterbi_ctc(logp: np.ndarray, cibles: list[int], blanc: int = 0) -> list[tuple[int, int]]:
    """Alignement forcé CTC. logp : (T, V) log-probabilités ; cibles : ids des phonèmes.

    Renvoie pour chaque cible (trame de début, trame de fin incluse). Si l'audio est trop court pour
    la séquence, renvoie des plages approximatives réparties uniformément.
    """
    T, L = logp.shape[0], len(cibles)
    if L == 0:
        return []
    S = 2 * L + 1
    etiq = np.full(S, blanc)
    etiq[1::2] = cibles
    saut = np.zeros(S, bool)                          # passage autorisé s-2 -> s
    for s in range(3, S, 2):
        saut[s] = etiq[s] != etiq[s - 2]
    if T < L:
        pas = max(T, 1) / L
        return [(int(k * pas), max(int(k * pas), int((k + 1) * pas) - 1)) for k in range(L)]
    NEG = -1e30
    alpha = np.full(S, NEG)
    alpha[0] = logp[0, etiq[0]]
    alpha[1] = logp[0, etiq[1]]
    retour = np.zeros((T, S), np.int8)                # 0 : reste, 1 : depuis s-1, 2 : depuis s-2
    for t in range(1, T):
        a0 = alpha
        a1 = np.concatenate(([NEG], alpha[:-1]))
        a2 = np.where(saut, np.concatenate(([NEG, NEG], alpha[:-2])), NEG)
        pile = np.stack([a0, a1, a2])
        choix = pile.argmax(axis=0)
        alpha = pile[choix, np.arange(S)] + logp[t, etiq]
        retour[t] = choix
    s = S - 1 if alpha[S - 1] >= alpha[S - 2] else S - 2
    chemin = np.empty(T, int)
    for t in range(T - 1, -1, -1):
        chemin[t] = s
        s -= int(retour[t, s])
    plages = [[-1, -1] for _ in range(L)]
    for t, s in enumerate(chemin):
        if s % 2 == 1:
            k = s // 2
            if plages[k][0] < 0:
                plages[k][0] = t
            plages[k][1] = t
    # cibles sans trame propre (ne devrait pas arriver) : on comble avec les voisines
    for k in range(L):
        if plages[k][0] < 0:
            p = plages[k - 1][1] if k else 0
            plages[k] = [p, p]
    return [tuple(p) for p in plages]


def temps_des_groupes(groupes: list[str], plages_car: list[tuple[int, int]], logp_len: int) -> list[tuple[float, float]]:
    """Début / fin (secondes) de chaque groupe, à partir des plages de ses caractères.

    La fin d'un groupe s'étend jusqu'au début du suivant (les trames « blanches » du CTC entre deux
    sons appartiennent au son qui se prolonge) : indispensable pour mesurer la durée des madd.
    """
    out, k = [], 0
    debuts = []
    for g in groupes:
        debuts.append(plages_car[k][0] if k < len(plages_car) else logp_len - 1)
        k += len(g)
    k = 0
    for i, g in enumerate(groupes):
        d = debuts[i]
        f = (debuts[i + 1] - 1) if i + 1 < len(groupes) else plages_car[min(k + len(g), len(plages_car)) - 1][1]
        f = max(f, plages_car[min(k + len(g), len(plages_car)) - 1][1], d)
        out.append((d / TRAMES_PAR_SEC, (f + 1) / TRAMES_PAR_SEC))
        k += len(g)
    return out
