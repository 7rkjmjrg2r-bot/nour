from nour_moteur.reference import VersetInconnu, reference
import pytest


def groupes(r):
    g = {}
    for ch, k in zip(r.phonemes, r.mot_du_caractere):
        g[k] = g.get(k, "") + ch
    return g


def test_fatiha_1_mots_et_phonemes():
    r = reference(1, 1)
    assert len(r.mots) == 4
    assert len(r.mot_du_caractere) == len(r.phonemes)
    g = groupes(r)
    assert list(g) == [0, 1, 2, 3]
    assert g[0].startswith("بِسم")


def test_long_verset_couvre_tous_les_mots():
    r = reference(2, 282)
    assert set(r.mot_du_caractere) == set(range(len(r.mots)))
    assert r.mot_du_caractere == sorted(r.mot_du_caractere)


def test_verset_inconnu():
    with pytest.raises(VersetInconnu):
        reference(1, 99)
