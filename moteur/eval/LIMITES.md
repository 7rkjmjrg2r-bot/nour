# Évaluation et limites du moteur d'analyse

> Le moteur signale des **écarts probables** entre ce qu'il entend et la lecture Hafs attendue.
> Il peut se tromper dans les deux sens (fausse alerte, faute non vue). **Il ne remplace pas un
> enseignant compétent et dûment autorisé** : le Coran se reçoit par transmission orale (mushafahah).

## Comment lire la confiance

Chaque remarque porte une confiance tirée des probabilités du modèle dans la fenêtre du son
(et, pour les madd, de l'accord entre la durée mesurée et le nombre de temps transcrit) :

| Niveau | Score | Sens pratique (mesuré sur qdat_bench) |
|---|---|---|
| élevée | ≥ 0,75 | ~64 % des remarques correspondent à une vraie faute (ghunna, qalqala : > 90 %) |
| moyenne | 0,45 – 0,75 | probable ; à réécouter |
| faible | < 0,45 | non affichée dans Nour (le mot passe seulement « à vérifier ») |

Ce score n'est **pas** une probabilité calibrée : il classe les remarques, du plus sûr au moins sûr.

## Ce qui a été mesuré

### 1. Fausses alertes sur des récitants professionnels — `evaluer_pros.py`

44 versets (Al-Fatiha, Al-Ikhlas) d'Al-Husary, Al-Afasy, Al-Minshawi et Abdul-Basit (everyayah.com).
On n'attend aucune remarque.

- 43 / 44 versets sans aucune remarque affichée ; **1 fausse alerte** au total (0,02 par verset) :
  hamza initiale de « ٱللَّهُ » non entendue chez Al-Afasy (112:2).
- Détecteur d'emphase (tafkhim/tarqiq) et de madd : 0 fausse alerte sur ces 44 versets.
- Temps : 3,0 s en moyenne par verset, 10,7 s au plus (20 s d'audio) ; 0,5 × la durée de l'audio
  sur 4 cœurs sans GPU, modèle déjà chargé. Le premier appel après démarrage est plus lent.

### 2. Détection de vraies fautes — `evaluer_qdat.py`

qdat_bench (obadx, Apache-2.0) : 159 récitations non professionnelles (adultes, enfants, qualités
d'enregistrement variées) de « قَالُوا۟ لَا عِلْمَ لَنَآ إِنَّكَ أَنتَ عَلَّـٰمُ ٱلْغُيُوبِ » (5:109),
chacune transcrite phonème par phonème par des humains. 27 groupes de phonèmes par récitation
(4 293 au total), dont 218 fautifs selon les annotateurs.

Résultats au seuil d'affichage (confiance ≥ 0,45) :

| Catégorie | Précision | Rappel | Fausses alertes | Fautes réelles |
|---|---|---|---|---|
| Ghunna (durée, ikhfa) | 0,90 | 0,57 | 1,4 % | 144 |
| Qalqala | 0,89 | 0,81 | 6,0 % | 59 |
| Madd (longueur) | 0,15 | 0,40 | 2,4 % | 10 |
| Lettres / voyelles | 0,06 | 0,80 | 2,8 % | 5 |
| **Global** | **0,57** | **0,63** | **2,6 %** | 218 |

Précision = part des remarques qui sont de vraies fautes ; rappel = part des fautes trouvées ;
fausses alertes = part des groupes corrects signalés à tort. À confiance élevée (≥ 0,75) : précision
globale 0,64, rappel 0,53, fausses alertes 1,6 %.

**Pourquoi la précision « madd » et « lettres » est faible** : ces fautes sont très rares dans ce
corpus (10 et 5 sur 4 293 groupes). Avec si peu de vraies fautes, quelques dizaines de fausses
alertes suffisent à faire chuter la précision. Ces chiffres reposent sur trop peu d'exemples pour
être fiables ; ils ne disent pas grand-chose de l'efficacité sur des élèves qui font souvent ces fautes.

### 3. Moteur sur l'appareil (Nour, sans serveur) — `appareil_lancer.js` + `appareil_qdat.py`

Modèle `obadx/muaalem-fastconformer-base-v1` (FastConformer int8, 120 Mo) exécuté dans le navigateur
par LiteRT.js, avec le même alignement, les mêmes règles et les mêmes seuils (portage en JavaScript,
`tajwid/moteur.js`). Pas de détecteur d'emphase : les têtes « sifat » de ce modèle ne sont pas entraînées.

| Test | Résultat |
|---|---|
| Récitants professionnels (44 versets) | 42 sans remarque, 2 fausses alertes de confiance moyenne |
| qdat_bench, confiance ≥ 0,45 | précision 0,63, rappel 0,65, fausses alertes 2,0 % |
| qdat_bench, ghunna / qalqala | précision 0,92 / 0,86 |
| qdat_bench, confiance ≥ 0,75 | précision 0,70, rappel 0,52, fausses alertes 1,2 % |
| Vitesse (ordinateur, 1 cœur) | 0,15 × la durée de l'audio ; plus lent sur téléphone |

L'auteur du modèle publie ses propres résultats sur qdat_bench : ce corpus lui sert de test, mais
nous ne pouvons pas vérifier qu'aucun enregistrement n'a servi à l'entraînement.

## Limites connues

1. **Désaccord modèle / humain.** Sur qdat_bench, la transcription du modèle n'est identique à celle
   des annotateurs que pour 21 % des enregistrements. Voix d'enfants, micro de téléphone, bruit,
   récitation très rapide : les erreurs augmentent.
2. **Madd.** Le modèle compte bien les temps jusqu'à 4 (erreur moyenne 0,15 temps) puis plafonne ;
   au-delà, la durée mesurée départage 4, 5 et 6 temps, mais elle n'est précise qu'à ±1 temps
   (trames de 40 ms, tempo estimé sur les syllabes brèves du même enregistrement). Un madd que le
   modèle ne transcrit pas n'est signalé que si la syllabe est vraiment brève. Les longueurs libres
   (madd ʿarid 2/4/6, munfasil 2 à 5, muttasil 4 à 6) sont toutes acceptées.
3. **Emphase (tafkhim / tarqiq).** Aucun jeu de données public annoté n'a été trouvé : le détecteur
   a seulement été vérifié pour ses fausses alertes (zéro sur les récitants professionnels), pas
   pour sa capacité à trouver de vraies fautes.
4. **Jeux de données.** Les étiquettes de test d'IqraEval (QuranMB) ne sont pas publiques : elles
   n'ont pas pu servir. qdat_bench ne couvre qu'un seul passage ; les seuils y ont été réglés, ce qui
   rend ses chiffres un peu optimistes.
5. **Périmètre.** Lecture Hafs uniquement ; un enregistrement = un verset (ou une partie de verset),
   120 s au maximum. Le début de récitation (istiʿadha, basmala hors 1:1) doit être exclu de
   l'enregistrement.
6. **Ce que le moteur ne juge pas** : la beauté de la voix, le maqam, le rythme général, la
   justesse des arrêts et reprises (waqf / ibtida'), les lettres dont il entend mal la différence
   dans un audio de mauvaise qualité.

## Reproduire

```bash
# moteur sur l'appareil (Nour servi sur localhost:8765, Playwright installé)
node eval/appareil_lancer.js taches.json rapports.json && python eval/appareil_qdat.py rapports.json train.parquet
# récitants professionnels (fichiers everyayah.com nommés Recitant_SSSVVV.mp3)
python eval/evaluer_pros.py dossier_audio/ --sortie pros.json
# qdat_bench (télécharger train.parquet depuis huggingface.co/datasets/obadx/qdat_bench)
python eval/evaluer_qdat.py train.parquet --cache cache/ --sortie qdat.json
python eval/evaluer_qdat.py train.parquet --cache cache/ --sans-detecteurs   # modèle seul
# calibration des madd sur les longueurs annotées
python eval/calibrer_madd.py train.parquet cache/
```
