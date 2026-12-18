"""Chaîne complète : audio -> nettoyage -> modèle -> alignement -> comparaison -> détecteurs -> rapport."""
from __future__ import annotations

import time

import numpy as np

from . import audio, vad
from .acoustique import ModeleAcoustique
from .comparaison import comparer
from .config import DUREE_MAX, FREQ
from .rapport import construire
from .reference import reference


class Moteur:
    def __init__(self, modele: ModeleAcoustique | None = None):
        self.modele = modele or ModeleAcoustique()

    def analyser(self, source: str | bytes | np.ndarray, sourate: int, verset: int, detecteurs: bool = True,
                 debut: int = 0, fin: int | None = None) -> dict:
        t0 = time.time()
        brut = source if isinstance(source, np.ndarray) else audio.charger(source)
        q = audio.mesurer(brut)
        if q.duree > DUREE_MAX:
            raise ValueError(f"Audio trop long ({q.duree:.0f} s, maximum {DUREE_MAX:.0f} s) : envoie un verset à la fois.")
        w, decal, _ = vad.rogner(audio.nettoyer(brut))
        ref = reference(sourate, verset, debut, fin)
        s = self.modele(w, ref)
        comp = comparer(ref, s)
        if detecteurs:
            from .detecteurs import appliquer
            appliquer(ref, s, comp)
        return construire(ref, s, comp, q, decal, {
            "modele_s": s.calcul_s, "total_s": round(time.time() - t0, 2), "audio_s": round(len(brut) / FREQ, 2)})
