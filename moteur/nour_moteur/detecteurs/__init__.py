"""Étape 3 : détecteurs ciblés (complètent ou corrigent les remarques de la comparaison)."""
from . import emphatiques, harakat, madd


def appliquer(ref, sortie, comp) -> None:
    harakat.appliquer(ref, sortie, comp)
    madd.appliquer(ref, sortie, comp)
    emphatiques.appliquer(ref, sortie, comp)
