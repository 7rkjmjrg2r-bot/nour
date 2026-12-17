"""Étape 1-2 : texte attendu d'un verset -> écriture phonétique coranique (Hafs) + lien phonème <-> mot.

Le texte uthmani vient de la bibliothèque `quran-transcript` (son propre codage, celui sur lequel
le modèle a été entraîné), pas de quran.json de Nour, dont le codage des signes diffère (soukoun).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import quran_transcript as qt

from .config import MOSHAF


VOYELLES = {qt.alphabet.phonetics.fatha, qt.alphabet.phonetics.dama, qt.alphabet.phonetics.kasra}


@lru_cache(maxsize=1)
def moshaf() -> qt.MoshafAttributes:
    return qt.MoshafAttributes(**MOSHAF)


@dataclass
class Reference:
    sourate: int
    verset: int
    uthmani: str                  # texte uthmani du verset (codage quran-transcript)
    mots: list[str]               # mots uthmani
    phonemes: str                 # écriture phonétique attendue (sans espaces)
    sifat: list                   # une SifaOutput par groupe de phonèmes
    mappings: object              # caractère uthmani -> plage dans `phonemes`
    mot_du_caractere: list[int]   # pour chaque caractère de `phonemes` : index du mot (-1 si aucun)

    def mots_de_plage(self, debut: int, fin: int) -> list[int]:
        """Index des mots couverts par les caractères phonétiques [debut, fin)."""
        vus = {self.mot_du_caractere[i] for i in range(max(0, debut), min(fin, len(self.mot_du_caractere)))}
        if not vus and 0 <= debut < len(self.mot_du_caractere):
            vus = {self.mot_du_caractere[debut]}
        return sorted(v for v in vus if v >= 0)


def _mots_par_caractere(phonemes: str, mots: list[str], sourate: int) -> list[int]:
    """Attribue chaque caractère phonétique du verset à un mot.

    Les règles de liaison (idgham, wasl…) traversent les mots, et les positions fournies par la
    bibliothèque ne sont pas fiables sur les longs versets : on phonétise chaque mot seul, puis on
    aligne la suite obtenue sur la phonétique du verset entier.
    """
    import Levenshtein

    seul, proprio = "", []
    for k, m in enumerate(mots):
        try:
            ph = qt.quran_phonetizer(m, moshaf(), remove_spaces=True, sura_idx=sourate).phonemes
        except Exception:  # noqa: BLE001
            ph = ""
        seul += ph
        proprio += [k] * len(ph)
    res = [-1] * len(phonemes)
    for op, i1, i2, j1, j2 in Levenshtein.opcodes(seul, phonemes):
        if op in ("equal", "replace"):
            for d in range(j2 - j1):
                res[j1 + d] = proprio[min(i1 + d, i2 - 1)] if i2 > i1 else -1
    # caractères insérés : mot du voisin de gauche (ou de droite au début)
    for j in range(len(res)):
        if res[j] == -1 and j:
            res[j] = res[j - 1]
    for j in range(len(res) - 1, -1, -1):
        if res[j] == -1:
            res[j] = res[j + 1] if j + 1 < len(res) else 0
    # un mot ne commence jamais par une voyelle : la voyelle de liaison revient au mot précédent
    for j in range(1, len(res)):
        if phonemes[j] in VOYELLES and res[j] != res[j - 1] and res[j] > 0:
            res[j] = res[j - 1]
    return res


class VersetInconnu(ValueError):
    pass


@lru_cache(maxsize=512)
def reference(sourate: int, verset: int) -> Reference:
    try:
        aya = qt.Aya(sourate, verset).get()
    except Exception as e:  # noqa: BLE001
        raise VersetInconnu(f"Verset {sourate}:{verset} introuvable") from e
    uth = aya.uthmani
    out = qt.quran_phonetizer(uth, moshaf(), remove_spaces=True, sura_idx=sourate)
    mots = uth.split(" ")
    return Reference(sourate, verset, uth, mots, out.phonemes, list(out.sifat), out.mappings,
                     _mots_par_caractere(out.phonemes, mots, sourate))
