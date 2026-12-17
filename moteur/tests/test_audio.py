import numpy as np

from nour_moteur import audio, vad

F = 16000


def ton(sec, amp=0.3, f=220):
    t = np.arange(int(sec * F)) / F
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def silence(sec, amp=1e-4):
    return (np.random.default_rng(0).normal(0, amp, int(sec * F))).astype(np.float32)


def test_nettoyer_retire_continu_et_normalise():
    w = ton(1.0) + 0.2
    x = audio.nettoyer(w)
    assert abs(float(x.mean())) < 1e-3
    assert 0.85 < float(np.abs(x).max()) < 0.9


def test_mesurer_signale_trop_court_et_faible():
    q = audio.mesurer(ton(0.2, amp=0.001))
    assert not q.utilisable
    assert any("court" in r for r in q.remarques)


def test_rogner_garde_toute_la_parole_et_retire_le_silence():
    w = np.concatenate([silence(1.5), ton(2.0), ton(1.0, amp=0.02), silence(1.5)])   # fin douce, -24 dB
    x, decal, _ = vad.rogner(w, silero=False)
    assert 1.0 <= decal <= 1.3                       # silence de début retiré (avec marge)
    assert len(x) / F >= 3.0                         # la fin douce n'est pas coupée
    assert len(x) / F <= 3.8


def test_charger_wav(tmp_path):
    import soundfile as sf
    p = tmp_path / "a.wav"
    t = np.arange(int(0.5 * 44100)) / 44100
    sf.write(p, (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), 44100)
    w = audio.charger(str(p))
    assert abs(len(w) / F - 0.5) < 0.02
