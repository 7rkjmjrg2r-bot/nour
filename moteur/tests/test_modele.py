"""Tests avec le vrai modèle (ignorés si le modèle ou l'audio de test ne sont pas disponibles).

Audio de test : NOUR_AUDIO_TEST=dossier contenant Husary_128kbps_001002.mp3 (everyayah.com).
"""
import os

import pytest

DOSSIER = os.environ.get("NOUR_AUDIO_TEST", "")
FICHIER = os.path.join(DOSSIER, "Husary_128kbps_001002.mp3")


@pytest.mark.skipif(not os.path.exists(FICHIER), reason="audio de test absent")
def test_husary_fatiha_2_reconnu_exactement():
    from nour_moteur import audio, vad
    from nour_moteur.acoustique import ModeleAcoustique
    from nour_moteur.reference import reference

    r = reference(1, 2)
    o = ModeleAcoustique()(vad.rogner(audio.nettoyer(audio.charger(FICHIER)))[0], r)
    assert o.phonemes == r.phonemes
    assert o.logprobs["phonemes"].shape[1] == 43
