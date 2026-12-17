"""Étape 1 : chargement et nettoyage du signal (16 kHz, mono, float32)."""
from __future__ import annotations

import io
import shutil
import subprocess
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .config import FREQ


class AudioIllisible(ValueError):
    pass


def charger(source: str | bytes, freq: int = FREQ) -> np.ndarray:
    """Charge un fichier (chemin) ou des octets (WAV, MP3, M4A, OGG, WebM…) en mono `freq` Hz.

    ffmpeg est utilisé s'il est installé (tous formats) ; sinon soundfile (WAV/FLAC/OGG) + rééchantillonnage.
    """
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-v", "error", "-i", "pipe:0" if isinstance(source, bytes) else source,
               "-ac", "1", "-ar", str(freq), "-f", "f32le", "pipe:1"]
        r = subprocess.run(cmd, input=source if isinstance(source, bytes) else None, capture_output=True)
        if r.returncode != 0 or not r.stdout:
            raise AudioIllisible(r.stderr.decode(errors="ignore").strip()[:300] or "audio vide")
        return np.frombuffer(r.stdout, np.float32).copy()
    import soundfile as sf
    try:
        w, f = sf.read(io.BytesIO(source) if isinstance(source, bytes) else source, dtype="float32", always_2d=True)
    except Exception as e:  # noqa: BLE001
        raise AudioIllisible(str(e)) from e
    w = w.mean(axis=1)
    if f != freq:
        from scipy.signal import resample_poly
        g = np.gcd(int(f), freq)
        w = resample_poly(w, freq // g, int(f) // g).astype(np.float32)
    return w


@dataclass
class Qualite:
    duree: float          # secondes
    niveau_db: float      # niveau RMS de la parole (dBFS)
    ecretage: float       # part d'échantillons saturés (0–1)
    bruit_db: float       # niveau du bruit de fond (dBFS, 10 % des trames les plus calmes)
    rsb_db: float         # rapport signal/bruit estimé (dB)
    remarques: list[str]

    @property
    def utilisable(self) -> bool:
        return self.duree >= 0.4 and self.rsb_db >= 6 and self.niveau_db > -50


def _rms_db(x: np.ndarray, n: int = 400) -> np.ndarray:
    """Niveau RMS par trame de 25 ms (en dBFS)."""
    m = len(x) // n
    if m == 0:
        return np.array([-120.0])
    t = x[: m * n].reshape(m, n)
    return 20 * np.log10(np.sqrt((t ** 2).mean(axis=1)) + 1e-9)


def mesurer(w: np.ndarray, freq: int = FREQ) -> Qualite:
    db = _rms_db(w)
    bruit = float(np.percentile(db, 10))
    parole = float(np.percentile(db, 90))
    ecr = float(np.mean(np.abs(w) > 0.985)) if len(w) else 0.0
    q = Qualite(round(len(w) / freq, 2), round(parole, 1), round(ecr, 4), round(bruit, 1), round(parole - bruit, 1), [])
    if q.duree < 0.4:
        q.remarques.append("Enregistrement trop court.")
    if parole < -45:
        q.remarques.append("Voix très faible : rapproche le téléphone.")
    if ecr > 0.01:
        q.remarques.append("Son saturé : éloigne un peu le téléphone.")
    if q.rsb_db < 12:
        q.remarques.append("Beaucoup de bruit de fond : les remarques seront moins fiables.")
    return q


def nettoyer(w: np.ndarray, freq: int = FREQ) -> np.ndarray:
    """Retire la composante continue et les graves parasites (< 60 Hz), normalise le niveau.

    Volontairement léger : un débruitage agressif abîmerait les indices utiles au tajwid
    (souffle du hams, nasalisation de la ghunna).
    """
    if len(w) == 0:
        return w
    w = w.astype(np.float32) - float(np.mean(w))
    if len(w) > freq // 10:
        sos = butter(2, 60, btype="highpass", fs=freq, output="sos")
        w = sosfiltfilt(sos, w).astype(np.float32)
    crete = float(np.max(np.abs(w)))
    if crete > 1e-4:
        w = w * (0.89 / crete)          # crête à −1 dBFS
    return w.astype(np.float32)
