---
title: Nour moteur
emoji: 🌙
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
python_version: "3.12"
pinned: false
license: other
license_name: qml-1.0
license_link: LICENCE-QML.txt
short_description: Analyse de récitation coranique pour l'application Nour
---

# Moteur d'analyse de récitation · Nour

Analyse l'audio d'un verset récité et le compare au texte attendu, au niveau des **phonèmes**
(lettres, voyelles courtes, longueurs des madd, ghunna, qalqala, emphase), et pas seulement des mots.
Il signale des **écarts probables**, avec un niveau de confiance : **il ne remplace pas un professeur**
(voir [eval/LIMITES.md](eval/LIMITES.md)).

> **Avertissement (obligatoire, Quran Muaalem License 1.0 §2.1)**
>
> Cet Enseignant du Coran est un modèle d'intelligence artificielle qui peut commettre des erreurs.
> Il n'est destiné qu'à l'assistance et ne doit pas être considéré comme fiable. Il ne remplace pas un
> enseignant compétent et dûment autorisé, car le Coran n'est reçu que par transmission orale (mushafahah).
>
> هذا المعلّم القرآني نموذج ذكاء اصطناعي قد يخطئ؛ فهو للإعانة فقط ولا يُعتمد عليه، وليس بديلاً عن معلّمٍ مُتقِنٍ مُجاز؛ لأنّ القرآن لا يُؤخذ إلا بالمشافهة.

## État d'avancement

| Étape | Contenu | État |
|---|---|---|
| 1 | Chargement audio, nettoyage, détection de parole, modèle acoustique | ✅ |
| 2 | Alignement temporel et comparaison au texte attendu (JSON par mot / phonème) | ✅ |
| 3 | Détecteurs : durée des madd, lettres emphatiques (tafkhim/tarqiq), voyelles courtes | ✅ |
| 4 | Évaluation : précision, fausses alertes, temps de réponse (qdat_bench + récitants pros) | ✅ |
| 5 | API (FastAPI ou Gradio), Space Hugging Face ZeroGPU gratuit, bouton « Tajwid » dans Nour | ✅ |

## Fonctionnement

1. `audio.py` : décode tout format (ffmpeg) en 16 kHz mono, retire la composante continue et les
   graves < 60 Hz, normalise, mesure la qualité (signal/bruit, saturation). Pas de débruitage
   agressif : il effacerait le souffle du hams ou la nasalisation de la ghunna.
2. `vad.py` : retire seulement le silence du début et de la fin (Silero VAD + énergie).
3. `reference.py` : verset → écriture phonétique coranique attendue (Hafs, `quran-transcript`),
   avec le mot de chaque phonème et les **longueurs permises** de chaque madd (ex. madd ʿarid : 2, 4 ou 6).
4. `acoustique.py` : modèle **Muaalem** (`obadx/muaalem-model-v3_2`, Wav2Vec2-BERT 600 M, MIT) :
   phonèmes + 10 caractéristiques des lettres (sifat), 25 trames par seconde.
5. `alignement.py` : alignement pondéré attendu ↔ entendu (un madd de longueur permise ne coûte rien,
   une confusion de voyelle coûte moins qu'une confusion de lettre…) et **alignement forcé CTC**
   (Viterbi) pour dater chaque phonème.
6. `comparaison.py` : écarts par phonème, message en français, confiance tirée des probabilités du
   modèle dans la fenêtre du son (son attendu peu probable **et** son entendu très probable).
7. `detecteurs/` :
   - `madd.py` : durée réelle d'un madd rapportée au tempo du récitant (durée médiane de ses syllabes
     brèves), croisée avec le nombre de temps transcrit par le modèle. Calibré sur 908 madd annotés.
   - `emphatiques.py` : tafkhim attendu / prédit par la tête « tafkheem_or_taqeeq » du modèle.
   - `harakat.py` : voyelle brève allongée, voyelle remplacée.
8. `rapport.py` : JSON par mot (statut, début/fin en secondes, phonèmes, remarques), score, qualité
   audio, temps de calcul, avertissement. Confiance : **élevée** ≥ 0,75, **moyenne** ≥ 0,45, sinon
   **faible** (les remarques faibles ne sont pas affichées dans Nour).

## Installation

```bash
python3 -m venv venv && . venv/bin/activate
pip install -r requirements.txt
pip install --no-deps quran-transcript==0.11.0 quran-muaalem==0.4.6
```

Le modèle (2,3 Go) est téléchargé depuis Hugging Face au premier lancement. ffmpeg est conseillé.

## Utilisation

```bash
python -m nour_moteur.cli enregistrement.mp3 --sourate 1 --verset 2        # rapport lisible
python -m nour_moteur.cli enregistrement.mp3 -s 1 -v 2 --json             # JSON complet
uvicorn nour_moteur.api:app --port 7860                                    # API locale (FastAPI)
pip install "gradio>=5,<6" && python app.py                                # ou interface + API Gradio
curl -F audio=@enregistrement.mp3 -F sourate=1 -F verset=2 localhost:7860/analyse
pytest                     # tests ; NOUR_AUDIO_TEST=dossier pour inclure le test avec le modèle
```

API : `GET /sante` (modèle chargé ?), `POST /analyse` (multipart : `audio`, `sourate`, `verset`,
optionnellement `debut`/`fin` = indices de mots). Origines autorisées : variable `NOUR_ORIGINES`.

## Analyse sur l'appareil (par défaut dans Nour, sans serveur)

Sans adresse de moteur dans les réglages, Nour analyse la récitation **sur le téléphone** :
`tajwid/moteur.js` exécute le modèle `obadx/muaalem-fastconformer-base-v1` (120 Mo, téléchargé une
fois depuis Hugging Face puis gardé sur l'appareil) avec LiteRT.js, puis applique les mêmes règles que
ce moteur (portage JavaScript de l'alignement, de la comparaison, des détecteurs madd et voyelles, du
rapport). Les références phonétiques des 6 236 versets (`tajwid/ref/`) sont produites par
`outils/exporter_references.py`. Aucun audio ne quitte l'appareil. Mesures : `eval/LIMITES.md` §3.
Le moteur serveur ci-dessous reste utile pour le détecteur d'emphase et un modèle plus grand.

## Hébergement gratuit (Space Hugging Face « ZeroGPU ») et branchement dans Nour

Depuis mi-2026, Hugging Face réserve les Spaces Docker et Gradio sur processeur aux comptes payants.
Un **compte personnel gratuit** peut encore héberger **2 Spaces Gradio sur ZeroGPU** s'il a un
e-mail vérifié et **plus de 30 jours d'ancienneté**. `app.py` est fait pour ça : seule la passe avant
du réseau tourne sur GPU (< 1 s par verset), et chaque visiteur dispose de son propre quota quotidien
(2 min de GPU sans compte, soit plus d'une centaine de versets).

1. Sur huggingface.co (compte de plus de 30 jours, e-mail vérifié) : **New Space** → SDK **Gradio**,
   matériel **ZeroGPU**, visibilité **Public**. Le nom choisi donne l'adresse
   `https://compte-nom.hf.space`.
2. Envoyer le contenu du dossier `moteur/` dans le Space, au choix :
   - automatiquement : créer un jeton (Settings → Access Tokens, droit *write*), puis dans le dépôt
     GitHub, Settings → Secrets and variables → Actions : secret `HF_TOKEN` et variable `HF_SPACE`
     (`compte/nom`) ; lancer le workflow « moteur-space » (onglet Actions → Run workflow) ;
   - à la main : onglet *Files* du Space → *Upload files* (tout le contenu de `moteur/`).
3. Attendre « Running » (premier démarrage : 5 à 15 min, téléchargement du modèle de 2,3 Go).
4. Dans Nour → Réglages → « Analyse du tajwid », coller l'adresse du Space (celle de la page
   `huggingface.co/spaces/compte/nom` convient aussi), puis « Vérifier le moteur ».

Le Space se met en veille après une période sans visite : la première analyse suivante attend son
réveil (1 à 3 min). Autres hébergements : `docker build -f docker/Dockerfile -t nour-moteur .` (FastAPI, port 7860)
pour toute machine avec 4 Go de mémoire libre ; voir aussi `python app.py` sur un ordinateur personnel.

## Mesures (processeur 4 cœurs, sans GPU)

**Récitants professionnels** (`eval/evaluer_pros.py`, 44 versets d'Al-Fatiha et Al-Ikhlas par
Al-Husary, Al-Afasy, Al-Minshawi, Abdul-Basit, où l'on attend zéro écart) :
**43 / 44 versets sans aucune remarque**, 1 fausse alerte en tout (hamza initiale de « ٱللَّهُ » non
entendue chez Al-Afasy, 112:2). Temps moyen 3,0 s par verset (0,5 × la durée de l'audio), 10,7 s au
plus (1:7, 20 s d'audio).

**qdat_bench** (`eval/evaluer_qdat.py`, 159 récitations non professionnelles de la fin de 5:109,
transcrites phonème par phonème par des humains, Apache-2.0). Un groupe de phonèmes est « fautif »
si la transcription humaine s'en écarte au-delà des longueurs permises. Remarques affichées
(confiance ≥ 0,45) :

| Catégorie | Précision | Rappel | Fausses alertes (par groupe correct) | Vraies fautes |
|---|---|---|---|---|
| Ghunna (durée, ikhfa) | 0,90 | 0,57 | 1,4 % | 144 |
| Qalqala | 0,89 | 0,81 | 6,0 % | 59 |
| Madd (longueur) | 0,15 | 0,40 | 2,4 % | 10 |
| Lettres / voyelles | 0,06 | 0,80 | 2,8 % | 5 |
| **Global** | **0,57** | **0,63** | **2,6 %** | 218 |

À confiance élevée (≥ 0,75) : précision globale 0,64, fausses alertes 1,6 %, ghunna 0,93.
La précision « madd » et « lettres » est faible car ces fautes sont **très rares** dans ce corpus
(10 et 5 sur ~4 600 groupes) : même un faible taux de fausses alertes l'emporte alors. Le modèle ne
reproduit à l'identique la transcription humaine que sur 21 % des enregistrements : les désaccords
modèle/humain sur des voix d'amateurs et d'enfants sont la principale source d'erreur.
Détails, méthode et limites : [eval/LIMITES.md](eval/LIMITES.md).

## Sources et licences

- **Modèle Muaalem** (`obadx/muaalem-model-v3_2`) et bibliothèque **quran-muaalem** : obadx et
  contributeurs, **Quran Muaalem License 1.0** (Apache 2.0 + conditions), texte intégral dans
  [LICENCE-QML.txt](LICENCE-QML.txt). `nour_moteur/acoustique.py` en reprend le décodage.
  Toute interface construite sur ce moteur ou son API doit : afficher l'avertissement ci-dessus
  (langue de l'interface + arabe) avant la première utilisation puis le garder accessible ; n'afficher
  aucune publicité ; offrir un accès gratuit à ceux qui ne peuvent pas payer si l'accès est payant.
  Voir [NOTICE](NOTICE). L'API renvoie le texte de l'avertissement (`avis_ia`) dans chaque réponse.
- **quran-transcript** : Quran Muaalem Team, MIT.
- **qdat_bench** : obadx, Apache-2.0 (non inclus ; téléchargé pour l'évaluation).
- Audio de test : everyayah.com (non inclus dans ce dépôt).
