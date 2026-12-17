"""Réglages du moteur, modifiables par variables d'environnement."""
import os

FREQ = 16000                                     # fréquence d'échantillonnage attendue par le modèle
TRAMES_PAR_SEC = 25                              # sortie du modèle : 1 trame = 40 ms
MODELE = os.environ.get("NOUR_MODELE", "obadx/muaalem-model-v3_2")
FILS = int(os.environ.get("NOUR_FILS", "0")) or None   # nombre de fils de calcul (None = automatique)
DUREE_MAX = float(os.environ.get("NOUR_DUREE_MAX", "120"))   # secondes d'audio acceptées par analyse

# Lecture Hafs ; longueurs (en temps) utilisées pour la référence phonétique.
# Les madd « libres » (munfasil, ʿarid) acceptent plusieurs longueurs : la référence en prend une,
# les détecteurs tiennent compte de la plage permise.
MOSHAF = dict(
    rewaya="hafs",
    madd_monfasel_len=4,
    madd_mottasel_len=4,
    madd_mottasel_waqf=4,
    madd_aared_len=4,
)
