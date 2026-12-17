# Nour · Récitation et mémorisation du Coran (gratuite)

Nour est une application web gratuite, sans publicité et sans compte, pour réciter et
mémoriser le Coran. On récite à voix haute (ou on tape au clavier arabe) et chaque mot
est vérifié.

## Fonctions

- **Vérification mot à mot** : mots corrects, erreurs, oublis et corrections surlignés en direct.
- **Phonétique et traduction sous chaque verset** (boutons « Phonétique » et « Traduction ») :
  la phonétique, à la française (« Al-ḥamdou lillâhi rabbi l-‘âlamîn »), est générée par Nour à partir
  du texte arabe et marche hors connexion. La traduction française du sens (Rachid Maach ou Noor
  International Center, au choix dans les réglages) est chargée depuis QuranEnc.com à la première
  ouverture de chaque sourate, puis gardée sur le téléphone. En mémorisation, la phonétique reste
  floutée tant que le verset n'est pas récité.
- **Signal d'erreur** : une vibration courte pour un mot faux, deux pour un mot oublié, dès que le mot
  suivant est entendu. Sur Android : vibreur classique. Sur iPhone : retour haptique d'iOS 18 ou plus
  récent (sinon, activer « Petit son à chaque erreur » dans les réglages). Bouton « Tester la vibration ».
- **Détection fine** : mauvaise personne du verbe (يعملون / تعملون), terminaison (مؤمنون / مؤمنين),
  pronom (عليكم / عليك), mot remplacé, oublié ou ajouté ; tolérance aux fautes d'orthographe de la
  reconnaissance vocale. Les erreurs de voyelles (harakat) et de tajwid ne peuvent pas être entendues
  par la reconnaissance vocale du téléphone.
- **Mode mémorisation** : les mots sont masqués et apparaissent au fil de la récitation.
  Bouton « Indice » pour dévoiler le mot suivant, option « 1er mot de chaque verset visible ».
- **Bilan** à la fin du passage : précision, liste des erreurs (mot attendu / mot entendu),
  « Reprendre au verset X » et « Passage suivant ».
- **Recherche de verset** : récite ou tape quelques mots, Nour retrouve la sourate et le verset
  (accepte aussi une référence du type `2:255`).
- **Progrès** : série de jours, objectif quotidien, 7 derniers jours, mémorisation par sourate,
  sauvegarde/restauration par code à copier.
- **Retour micro fiable** : état clair (Écoute active, Voix détectée, Reconnexion…, Micro indisponible,
  Accès refusé), vu-mètre en temps réel (AnalyserNode) et halo autour du bouton micro, aide automatique
  si aucun son n'arrive ou si l'accès est refusé, avec passage au clavier en un geste.
- **Suivi en direct** : ligne « Entendu » (texte validé + aperçu en italique), mot attendu surligné,
  aperçu provisoire en pointillés, repère « le suivi n'avance plus » si une voix est captée sans progrès.
- **Toucher un mot** : reprendre à cet endroit, dévoiler, marquer juste / marquer une erreur, écouter le verset,
  sans couper le micro.
- **Défilement automatique** fluide qui garde le mot récité (ou le verset écouté) dans le haut de l'écran,
  et qui se met en pause quelques secondes si tu fais défiler toi-même.
- **Écoute et répétition** : 9 récitateurs (dont Al-Husary enseignement et deux versions légères pour économiser
  les données), vitesse 0,5× à 1,5×, répéter chaque verset 1 à 10 fois ou en boucle, pause entre versets,
  boucle sur le passage, commandes sur l'écran verrouillé.
- **Thèmes** Auto, Clair, Sépia (Mushaf) et Sombre ; polices Amiri Quran, Scheherazade New ou Naskh.
- **Écran maintenu allumé** pendant la récitation et l'écoute.
- **Hors ligne** : une fois installée, le texte, le mode clavier et les progrès marchent sans internet.
- La isti'adha et la basmala récitées avant la sourate sont ignorées automatiquement.

## Fichiers

| Fichier | Rôle |
|---|---|
| `index.html` | l'application |
| `quran.json` | texte uthmani complet (114 sourates, 6 236 versets) |
| `manifest.webmanifest`, `icon.svg`, `sw.js` | installation sur l'écran d'accueil + hors ligne |
| `nour-autonome.html` | version en **un seul fichier** (texte inclus), à partager tel quel |
| `build.py` | synchronise tout après une modification (voir ci-dessous) |

## Après chaque modification : `python3 build.py`

Le script calcule une version à partir du contenu, l'écrit dans `index.html` et dans le nom du cache de
`sw.js` (les téléphones reçoivent ainsi la mise à jour), puis régénère `nour-autonome.html`.
`python3 build.py --verifier` contrôle que les trois fichiers sont bien synchronisés (code de sortie 1 sinon).

## La mettre en ligne gratuitement (5 minutes)

**GitHub Pages** (recommandé) :
1. Créer un compte gratuit sur github.com, puis un dépôt public (ex. `nour`).
2. Y déposer tous les fichiers de ce dossier (bouton « Add file › Upload files »).
3. Settings › Pages › Source : « Deploy from a branch », branche `main`, dossier `/ (root)`.
4. L'adresse `https://<ton-pseudo>.github.io/nour/` est prête à partager.

**Netlify** : glisser-déposer le dossier sur app.netlify.com/drop.

Sur téléphone, ouvrir le lien puis « Ajouter à l'écran d'accueil » : Nour s'installe comme une application.

## Bon à savoir

- La reconnaissance vocale utilise le service intégré au navigateur. Elle marche le mieux dans
  **Chrome (Android, ordinateur)** et **Edge**, et aussi dans Safari récent (iPhone). Elle a besoin
  d'internet, et le son est traité par le service du navigateur (Google pour Chrome, Apple pour Safari).
  Firefox ne la propose pas : le mode **Clavier** reste disponible partout.
- **Android** : la reconnaissance tourne phrase par phrase et redémarre seule. Le vu-mètre y est *estimé*
  par défaut, car ouvrir le micro une seconde fois peut bloquer la reconnaissance sur certains téléphones.
  Réglages › Vu-mètre › « Toujours le vrai vu-mètre » pour l'essayer.
- **iPhone** : utiliser Safari, avec la dictée activée (Réglages › Général › Clavier). Si iOS coupe le micro,
  Nour passe « En pause » : un toucher sur le micro reprend au même endroit.
- Sur les autres appareils, si le vu-mètre gêne la reconnaissance, Nour le détecte, le coupe et s'en souvient.
- Le micro ne fonctionne que sur une adresse `https://` (GitHub Pages et Netlify le sont).
  Ouvert directement depuis un fichier (`nour-autonome.html`), le mode clavier fonctionne mais le
  micro dépend du navigateur.
- La vérification porte sur les mots. Elle ne juge pas les règles fines du tajwid (madd, ghunna,
  makharij) : elle ne remplace pas un professeur.
- Les progrès sont enregistrés uniquement sur l'appareil (pensez au code de sauvegarde).

## Crédits

Texte coranique uthmani : The Noble Qur'an Encyclopedia (quranenc.com), via le paquet
[quran-json](https://github.com/risan/quran-json) (licence CC BY 4.0). Polices Amiri Quran et
Readex Pro (Google Fonts, licence OFL). Audio : everyayah.com.
Traductions françaises du sens : QuranEnc.com (Rachid Maach ; Noor International Center), chargées
à la demande et non incluses dans les fichiers de Nour. Phonétique : générée par Nour.
