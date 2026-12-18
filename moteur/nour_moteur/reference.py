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
    groupes: list[str] = None     # phonèmes regroupés (consonne + voyelle, suite de madd…), 1 par sifa
    debut_groupe: list[int] = None    # position de chaque groupe dans `phonemes`
    mot_du_groupe: list[int] = None
    longueurs_permises: list[set] = None   # pour un groupe de madd : longueurs permises en Hafs (sinon None)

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
def reference(sourate: int, verset: int, debut: int = 0, fin: int | None = None) -> Reference:
    """Référence d'un verset entier, ou des mots [debut, fin) du verset (récitation partielle)."""
    try:
        aya = qt.Aya(sourate, verset).get()
    except Exception as e:  # noqa: BLE001
        raise VersetInconnu(f"Verset {sourate}:{verset} introuvable") from e
    tous = aya.uthmani.split(" ")
    if debut or fin is not None:
        if not (0 <= debut < (fin if fin is not None else len(tous)) <= len(tous)):
            raise VersetInconnu(f"Mots {debut}–{fin} hors du verset {sourate}:{verset} ({len(tous)} mots)")
    uth = " ".join(tous[debut:fin])
    out = qt.quran_phonetizer(uth, moshaf(), remove_spaces=True, sura_idx=sourate)
    mots = uth.split(" ")
    mot_car = _mots_par_caractere(out.phonemes, mots, sourate)
    groupes = qt.chunck_phonemes(out.phonemes)
    debuts, pos = [], 0
    for g in groupes:
        debuts.append(pos)
        pos += len(g)
    return Reference(sourate, verset, uth, mots, out.phonemes, list(out.sifat), out.mappings, mot_car,
                     groupes, debuts, [mot_car[d] for d in debuts],
                     _longueurs_permises(uth, sourate, groupes))


MADD = {qt.alphabet.phonetics.alif, qt.alphabet.phonetics.waw_madd, qt.alphabet.phonetics.yaa_madd}
VARIANTES = {   # longueurs permises en Hafs (bibliothèque quran-transcript)
    "madd_monfasel_len": (2, 3, 4, 5),
    "madd_mottasel_len": (4, 5, 6),
    "madd_mottasel_waqf": (4, 5, 6),
    "madd_aared_len": (2, 4, 6),
    "madd_alleen_len": (2, 4, 6),
}


def est_madd(g: str) -> bool:
    return bool(g) and all(c in MADD for c in g)


def _longueurs_permises(uth: str, sourate: int, groupes: list[str]) -> list[set | None]:
    """Pour chaque groupe de madd, l'ensemble des longueurs (en temps) permises par les variantes de Hafs."""
    perm = [({len(g)} if est_madd(g) else None) for g in groupes]
    for champ, valeurs in VARIANTES.items():
        for v in valeurs:
            try:
                alt = qt.quran_phonetizer(uth, qt.MoshafAttributes(**{**MOSHAF, champ: v}), remove_spaces=True, sura_idx=sourate)
            except Exception:  # noqa: BLE001
                continue
            ga = qt.chunck_phonemes(alt.phonemes)
            if len(ga) != len(groupes):
                continue
            for i, (g0, g1) in enumerate(zip(groupes, ga)):
                if perm[i] is not None and est_madd(g1) and g1[0] == g0[0]:
                    perm[i].add(len(g1))
    return perm
