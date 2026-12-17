"""Étape 1 : détection de la parole.

Silero VAD manque parfois les longues notes mélodiques d'un récitant : on prend donc l'UNION de Silero
et d'un détecteur d'énergie, et on ne coupe jamais l'intérieur de la récitation, seulement le silence
au début et à la fin (avec une marge).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import FREQ

_silero = None


@dataclass
class Segment:
    debut: float   # secondes
    fin: float


def _par_energie(w: np.ndarray, freq: int, seuil_db: float = 14.0) -> list[Segment]:
    n = freq // 100                                   # trames de 10 ms
    m = len(w) // n
    if m == 0:
        return []
    db = 20 * np.log10(np.sqrt((w[: m * n].reshape(m, n) ** 2).mean(axis=1)) + 1e-9)
    actif = db > np.percentile(db, 10) + seuil_db
    segs, i = [], 0
    while i < m:
        if actif[i]:
            j = i
            while j < m and (actif[j] or (j + 25 < m and actif[j:j + 25].any())):   # bouche les trous < 250 ms
                j += 1
            if j - i >= 8:                                                       # ignore les clics < 80 ms
                segs.append(Segment(i / 100, j / 100))
            i = j
        else:
            i += 1
    return segs


def _par_silero(w: np.ndarray, freq: int) -> list[Segment]:
    global _silero
    try:
        import torch
        from silero_vad import get_speech_timestamps, load_silero_vad
        if _silero is None:
            _silero = load_silero_vad(onnx=True)
        ts = get_speech_timestamps(torch.from_numpy(w), _silero, sampling_rate=freq, min_silence_duration_ms=250)
        return [Segment(t["start"] / freq, t["end"] / freq) for t in ts]
    except Exception:  # noqa: BLE001  (Silero absent : l'énergie suffit)
        return []


def segments(w: np.ndarray, freq: int = FREQ, silero: bool = True) -> list[Segment]:
    tous = sorted(_par_energie(w, freq) + (_par_silero(w, freq) if silero else []), key=lambda s: s.debut)
    out: list[Segment] = []
    for s in tous:
        if out and s.debut <= out[-1].fin + 0.25:
            out[-1].fin = max(out[-1].fin, s.fin)
        else:
            out.append(Segment(s.debut, s.fin))
    return out


def rogner(w: np.ndarray, freq: int = FREQ, marge: float = 0.35, silero: bool = True) -> tuple[np.ndarray, float, list[Segment]]:
    """Retire seulement le VRAI silence du début et de la fin. Renvoie (signal, décalage en s, segments de parole).

    Prudence : une récitation professionnelle n'a presque pas de silence et ses fins de verset sont
    souvent douces ; couper trop tôt ferait « oublier » la fin du verset au modèle. On ne retire donc
    que ce qui est à plus de 35 dB sous les crêtes de la voix, et jamais ce que Silero ou l'énergie
    considèrent comme de la parole.
    """
    segs = segments(w, freq, silero)
    n = freq // 100
    m = len(w) // n
    if m < 10:
        return w, 0.0, segs
    db = 20 * np.log10(np.sqrt((w[: m * n].reshape(m, n) ** 2).mean(axis=1)) + 1e-9)
    actif = np.where(db > np.percentile(db, 95) - 35)[0]
    if not len(actif):
        return w, 0.0, segs
    debut, fin = actif[0] / 100, (actif[-1] + 1) / 100
    if segs:
        debut, fin = min(debut, segs[0].debut), max(fin, segs[-1].fin)
    a = max(0, int((debut - marge) * freq))
    b = min(len(w), int((fin + marge) * freq))
    return w[a:b], a / freq, segs
