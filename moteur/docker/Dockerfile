# Image du moteur Nour (API FastAPI, port 7860) pour un serveur ou un ordinateur : docker build -f docker/Dockerfile .
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 nour
USER nour
ENV HOME=/home/nour PATH=/home/nour/.local/bin:$PATH HF_HOME=/home/nour/hf PYTHONUNBUFFERED=1
WORKDIR /home/nour/app

# PyTorch « processeur seul » (bien plus léger que la version GPU)
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu
COPY --chown=nour requirements.txt ./
RUN grep -v "^torch==" requirements.txt > req.txt && pip install --no-cache-dir --user -r req.txt && \
    pip install --no-cache-dir --user --no-deps quran-transcript==0.11.0 quran-muaalem==0.4.6
# Téléchargement du modèle à la construction : le premier démarrage est plus rapide
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('obadx/muaalem-model-v3_2')"

COPY --chown=nour nour_moteur ./nour_moteur
COPY --chown=nour LICENCE-QML.txt NOTICE README.md ./
EXPOSE 7860
CMD ["uvicorn", "nour_moteur.api:app", "--host", "0.0.0.0", "--port", "7860"]
