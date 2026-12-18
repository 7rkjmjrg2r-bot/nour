"""API du moteur : uvicorn nour_moteur.api:app --host 0.0.0.0 --port 7860

GET  /sante                      -> état du service
POST /analyse (multipart)        -> rapport JSON
     champs : audio (fichier), sourate, verset, [debut, fin] (mots, pour une récitation partielle)
"""
from __future__ import annotations

import os
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from . import __version__
from .audio import AudioIllisible
from .config import MODELE
from .rapport import AVIS_IA
from .reference import VersetInconnu

TAILLE_MAX = 15 * 1024 * 1024          # 15 Mo : bien plus qu'un verset compressé
ORIGINES = [o.strip() for o in os.environ.get(
    "NOUR_ORIGINES", "https://7rkjmjrg2r-bot.github.io,http://localhost:8765,http://127.0.0.1:8765").split(",") if o.strip()]

etat = {"moteur": None, "erreur": None, "pret_depuis": None, "analyses": 0}
verrou = threading.Lock()              # une analyse à la fois : le calcul utilise déjà tous les cœurs


def _charger():
    try:
        from .analyse import Moteur
        etat["moteur"] = Moteur()
        etat["pret_depuis"] = time.time()
    except Exception as e:  # noqa: BLE001
        etat["erreur"] = str(e)


@asynccontextmanager
async def cycle(app: FastAPI):
    threading.Thread(target=_charger, daemon=True).start()     # le service répond pendant le chargement
    yield


app = FastAPI(title="Nour · moteur d'analyse de récitation", version=__version__, lifespan=cycle)
app.add_middleware(CORSMiddleware, allow_origins=ORIGINES, allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/sante")
def sante():
    return {"ok": etat["moteur"] is not None, "chargement": etat["moteur"] is None and not etat["erreur"],
            "erreur": etat["erreur"], "modele": MODELE, "version": __version__, "analyses": etat["analyses"],
            "licence": "Quran Muaalem License 1.0 (modèle et quran-muaalem) : afficher avis_ia à l'utilisateur",
            "avis_ia": AVIS_IA}


@app.post("/analyse")
def analyse(audio: UploadFile = File(...), sourate: int = Form(...), verset: int = Form(...),
            debut: int = Form(0), fin: int | None = Form(None)):
    if etat["moteur"] is None:
        raise HTTPException(503, etat["erreur"] or "Le modèle se charge, réessaie dans une minute.")
    donnees = audio.file.read(TAILLE_MAX + 1)
    if len(donnees) > TAILLE_MAX:
        raise HTTPException(413, "Fichier trop gros : envoie un verset à la fois.")
    if not donnees:
        raise HTTPException(400, "Audio vide.")
    try:
        with verrou:
            r = etat["moteur"].analyser(donnees, sourate, verset, debut=debut, fin=fin)
    except (AudioIllisible, VersetInconnu, ValueError) as e:
        raise HTTPException(400, str(e)) from e
    etat["analyses"] += 1
    return r
