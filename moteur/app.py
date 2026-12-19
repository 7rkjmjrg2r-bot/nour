"""Space Hugging Face « Gradio + ZeroGPU » (gratuit pour un compte personnel) : interface et API.

Les comptes gratuits ne peuvent plus créer de Space Docker ; ils peuvent héberger 2 Spaces Gradio sur
ZeroGPU. Seule la passe avant du réseau tourne sur GPU (fonction décorée @spaces.GPU) : le quota
quotidien de chaque visiteur n'est consommé que pendant ce calcul (< 1 s par verset).

API utilisée par Nour (protocole Gradio, voir gradio_api/info) :
  - « analyser » : (audio, sourate, verset, debut, fin) -> rapport JSON
  - « sante »    : () -> état du moteur
En local : python app.py (processeur), puis http://127.0.0.1:7860
"""
from __future__ import annotations

import os
import subprocess
import sys

# quran-transcript et quran-muaalem s'installent sans leurs dépendances (voir requirements.txt)
try:
    import quran_muaalem  # noqa: F401
    import quran_transcript  # noqa: F401
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-deps",
                           "quran-transcript==0.11.0", "quran-muaalem==0.4.6"])

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # pas de statistiques envoyées à Gradio
import gradio as gr  # noqa: E402
import torch  # noqa: E402

try:
    import spaces  # noqa: E402
except ImportError:  # hors Hugging Face
    spaces = None

from nour_moteur import __version__  # noqa: E402
from nour_moteur.acoustique import ModeleAcoustique  # noqa: E402
from nour_moteur.analyse import Moteur  # noqa: E402
from nour_moteur.audio import AudioIllisible  # noqa: E402
from nour_moteur.config import MODELE  # noqa: E402
from nour_moteur.rapport import AVIS_IA  # noqa: E402
from nour_moteur.reference import VersetInconnu  # noqa: E402

ZEROGPU = os.environ.get("ACCELERATOR") == "zero" or os.environ.get("SPACES_ZERO_GPU") is not None
APPAREIL = "cuda" if (ZEROGPU or torch.cuda.is_available()) else "cpu"

# sur ZeroGPU, le modèle est placé sur « cuda » au chargement du module (émulation hors @spaces.GPU)
acoustique = ModeleAcoustique(appareil=APPAREIL, fils=None if APPAREIL == "cuda" else os.cpu_count())

if spaces is not None and APPAREIL == "cuda":
    @spaces.GPU(duration=20)
    def _passe_avant_gpu(feats):
        return acoustique.passe_avant(feats)

    acoustique.reseau = _passe_avant_gpu

moteur = Moteur(acoustique)
compteur = {"analyses": 0}


def _entier(x, defaut=None):
    if x is None or x == "":
        return defaut
    return int(float(x))


def analyser(audio, sourate, verset, debut=0, fin=None) -> dict:
    """Analyse la récitation d'un verset : rapport par mot et par phonème (écarts PROBABLES)."""
    # erreurs attendues renvoyées dans le JSON ({"erreur": …}) : le protocole d'appel de Gradio
    # ne transmet pas le message d'une exception au client
    if not audio:
        return {"erreur": "Aucun audio reçu."}
    chemin = audio if isinstance(audio, str) else audio.get("path")
    try:
        r = moteur.analyser(chemin, _entier(sourate), _entier(verset), debut=_entier(debut, 0) or 0,
                            fin=_entier(fin))
    except (AudioIllisible, VersetInconnu, ValueError) as e:
        return {"erreur": str(e)}
    compteur["analyses"] += 1
    return r


def sante() -> dict:
    """État du moteur (même format que GET /sante de l'API FastAPI)."""
    return {"ok": True, "chargement": False, "erreur": None, "modele": MODELE, "version": __version__,
            "analyses": compteur["analyses"], "appareil": APPAREIL,
            "licence": "Quran Muaalem License 1.0 (modèle et quran-muaalem) : afficher avis_ia à l'utilisateur",
            "avis_ia": AVIS_IA}


with gr.Blocks(title="Nour · analyse de récitation") as demo:
    gr.Markdown("# Nour · analyse de récitation\nEnregistre ou dépose UN verset, choisis sa sourate et son "
                "numéro : le moteur signale les écarts probables (voyelles, lettres, madd, ghunna, qalqala, emphase).")
    gr.Markdown(f"**Avertissement**\n\n{AVIS_IA['fr']}\n\n<div dir=\"rtl\" lang=\"ar\">{AVIS_IA['ar']}</div>")
    with gr.Row():
        e_audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Récitation (un verset)")
        with gr.Column():
            e_s = gr.Number(value=1, precision=0, minimum=1, maximum=114, label="Sourate")
            e_v = gr.Number(value=1, precision=0, minimum=1, maximum=286, label="Verset")
            e_d = gr.Number(value=0, precision=0, minimum=0, label="Premier mot (0 = début)")
            e_f = gr.Number(value=None, precision=0, label="Dernier mot exclu (vide = fin)")
    b = gr.Button("Analyser", variant="primary")
    s_json = gr.JSON(label="Rapport")
    b.click(analyser, [e_audio, e_s, e_v, e_d, e_f], s_json, api_name="analyser")
    gr.api(sante, api_name="sante")

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch(show_error=True, server_name=os.environ.get("NOUR_HOTE", "0.0.0.0"),
                                                   server_port=int(os.environ.get("PORT", 7860)))
