# Moteur d'analyse de récitation · Nour

Analyse l'audio d'un verset récité et le compare au texte attendu, au niveau des **phonèmes**
(lettres, voyelles courtes, longueurs des madd, ghunna…), et pas seulement des mots.
Il signale des **écarts probables** : il ne remplace pas un professeur.

## État d'avancement

| Étape | Contenu | État |
|---|---|---|
| 1 | Chargement audio, nettoyage, détection de parole, modèle acoustique | ✅ |
| 2 | Alignement temporel et comparaison au texte attendu (JSON par mot / phonème) | à venir |
| 3 | Détecteurs : lettres emphatiques, durée des madd, voyelles courtes | à venir |
| 4 | Script d'évaluation (précision, fausses alertes, temps de réponse) | à venir |
| 5 | API, hébergement gratuit, branchement dans Nour | à venir |

## Fonctionnement (étape 1)

1. `audio.py` : décode n'importe quel format (ffmpeg) en 16 kHz mono, retire la composante continue
   et les graves < 60 Hz, normalise le niveau, mesure la qualité (signal/bruit, saturation).
   Pas de débruitage agressif : il effacerait le souffle du hams ou la nasalisation de la ghunna.
2. `vad.py` : retire seulement le vrai silence du début et de la fin. Silero VAD et l'énergie ne
   coupent jamais l'intérieur : une récitation n'a presque pas de silence et ses fins sont douces.
3. `reference.py` : verset → écriture phonétique coranique attendue (lecture Hafs, bibliothèque
   `quran-transcript`), avec pour chaque phonème le mot auquel il appartient.
4. `acoustique.py` : modèle **Muaalem** (`obadx/muaalem-model-v3_2`, Wav2Vec2-BERT 600 M,
   licence MIT) : phonèmes + caractéristiques des lettres (sifat), 25 trames par seconde.

## Installation

```bash
python3 -m venv venv && . venv/bin/activate
pip install -r requirements.txt
pip install --no-deps quran-muaalem==0.4.6
```

Le modèle (2,3 Go) est téléchargé depuis Hugging Face au premier lancement. ffmpeg est conseillé.

## Utilisation

```bash
python -m nour_moteur.cli enregistrement.mp3 --sourate 1 --verset 2
python -m nour_moteur.cli enregistrement.mp3 -s 1 -v 2 --json
pytest                     # tests ; NOUR_AUDIO_TEST=dossier pour inclure le test avec le modèle
```

## Premières mesures (étape 1, processeur 4 cœurs, sans GPU)

Al-Fatiha (7 versets) et Al-Ikhlas (4 versets), quatre récitants d'everyayah.com :

| Récitant | Versets reconnus à l'identique | Écart de phonèmes |
|---|---|---|
| Al-Husary | 11 / 11 | 0,0 % |
| Al-Afasy | 10 / 11 | 0,6 % |
| Al-Minshawi | 4 / 11 | 4,1 % |
| Abdul-Basit | 4 / 11 | 4,1 % |

Tous les écarts de Minshawi et Abdul-Basit sont le **madd ʿarid de fin de verset tenu 2 temps**
au lieu des 4 de la référence : c'est permis. L'étape 2 accepte donc toutes les longueurs permises
des madd « libres ». Avec un bruit ajouté à 5 dB, Al-Husary reste à 10 / 11.

Temps de calcul : environ 0,65 × la durée de l'audio (un verset de 6 s ≈ 4 s), modèle déjà chargé.

## Limites connues

- Lecture Hafs uniquement pour l'instant.
- Un enregistrement = un verset ; 120 s au maximum (`NOUR_DUREE_MAX`).
- La position caractère → phonème fournie par `quran-transcript` est fausse sur les longs versets :
  le lien phonème → mot est donc recalculé par Nour (phonétisation mot par mot + alignement).
- Les licences des jeux de données d'évaluation seront vérifiées une par une ; aucun audio n'est
  inclus dans ce dépôt.
