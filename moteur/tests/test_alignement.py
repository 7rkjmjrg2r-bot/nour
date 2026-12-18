import numpy as np

from nour_moteur.alignement import aligner_groupes, cout, viterbi_ctc


def test_madd_de_longueur_permise_gratuit():
    assert cout("اااا", "اa"[:1] * 2, {2, 3, 4, 5}) == 0.0          # munfasil 2 temps : permis
    assert cout("اااااا", "اا", {6}) > 0                            # lazim raccourci : écart


def test_voyelle_coute_moins_que_lettre():
    assert cout("مَ", "مِ", None) < cout("مَ", "نَ", None)


def test_qalqala_et_ghunna_reconnues():
    assert cout("بڇ", "ب", None) < 0.5
    assert cout("ننننَ", "ننَ", None) < 0.5
    assert cout("ںںں", "ننن", None) < 0.5


def test_alignement_omission_et_ajout():
    ref = ["قَ", "اا", "لُ", "ۥۥ"]
    hyp = ["قَ", "لُ", "ۥۥ", "نَ"]
    p = aligner_groupes(ref, hyp, [None, {2}, None, {2}])
    assert [(x.r, x.h) for x in p] == [(0, 0), (1, None), (2, 1), (3, 2), (None, 3)]


def test_viterbi_ctc_suit_les_pics():
    T, V = 20, 4
    lp = np.full((T, V), -8.0)
    lp[:, 0] = -0.1                       # blanc partout…
    for t, k in [(3, 1), (4, 1), (10, 2), (15, 3), (16, 3)]:
        lp[t, k] = -0.05                  # …sauf aux pics des phonèmes 1, 2, 3
        lp[t, 0] = -6.0
    pl = viterbi_ctc(lp, [1, 2, 3])
    assert pl[0][0] == 3 and pl[1][0] == 10 and pl[2][0] == 15


def test_viterbi_ctc_repetition_exige_un_blanc():
    T = 12
    lp = np.full((T, 3), -6.0)
    lp[:, 0] = -0.2
    for t in (2, 6):
        lp[t, 1] = -0.05
        lp[t, 0] = -5.0
    pl = viterbi_ctc(lp, [1, 1])          # « اا » : deux symboles identiques
    assert pl[0][1] < pl[1][0]


def test_mim_et_noun_sont_des_lettres_differentes():
    assert cout("مَ", "نَ", None) >= 0.8


def test_viterbi_longue_sequence():
    # plus de 63 cibles : l'indice d'état dépasse la capacité d'un int8 (régression)
    import numpy as np
    from nour_moteur.alignement import viterbi_ctc
    L, V = 80, 5
    cibles = [1 + k % (V - 1) for k in range(L)]
    T = 3 * L
    lp = np.full((T, V), -10.0)
    for k, c in enumerate(cibles):
        lp[3 * k:3 * k + 2, c] = 0.0
        lp[3 * k + 2, 0] = 0.0
    pl = viterbi_ctc(lp, cibles)
    assert len(pl) == L and pl[0][0] == 0 and pl[-1][0] == 3 * (L - 1)
