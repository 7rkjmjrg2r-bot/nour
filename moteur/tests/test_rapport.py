from nour_moteur.rapport import _fusionner


def rq(t, msg, sc):
    return {"type": t, "message": msg, "confiance": "élevée", "score": sc, "source": "x"}


def test_mot_entier_omis_une_seule_remarque():
    m = {"phonemes": [{"attendu": "بِ", "statut": "omis"}, {"attendu": "س", "statut": "omis"}, {"attendu": "مِ", "statut": "omis"}],
         "remarques": [rq("omission", "Son « بِ » non entendu.", 0.9), rq("omission", "Son « س » non entendu.", 0.8)]}
    _fusionner(m)
    assert len(m["remarques"]) == 1 and "Mot non récité" in m["remarques"][0]["message"]


def test_sons_en_trop_regroupes():
    m = {"phonemes": [{"attendu": "رَ", "statut": "ok"}],
         "remarques": [rq("ajout", "Son en trop : « ء ».", 0.7), rq("ajout", "Son en trop : « ح ».", 0.9)]}
    _fusionner(m)
    assert len(m["remarques"]) == 1
    assert m["remarques"][0]["message"] == "Sons en trop : « ء », « ح »."
    assert m["remarques"][0]["score"] == 0.9
