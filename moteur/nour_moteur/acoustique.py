"""Étape 1 : modèle acoustique Muaalem (Wav2Vec2-BERT, CTC multi-niveaux : phonèmes + sifat).

On garde, en plus de la transcription, les log-probabilités par trame (25 par seconde) :
l'alignement temporel et la mesure des durées (madd) en ont besoin.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from .config import FILS, FREQ, MODELE
from .reference import Reference


@dataclass
class Sortie:
    phonemes: str                       # écriture phonétique reconnue
    confiance: list[float]              # probabilité de chaque phonème reconnu
    sifat: list                         # une Sifa par groupe de phonèmes reconnu
    logprobs: dict[str, np.ndarray]     # niveau -> (trames, vocabulaire) log-probabilités
    vocab: dict[str, dict[int, str]]    # niveau -> id -> symbole
    calcul_s: float


class ModeleAcoustique:
    def __init__(self, modele: str = MODELE, fils: int | None = FILS, appareil: str = "cpu"):
        from quran_muaalem.modeling.modeling_multi_level_ctc import Wav2Vec2BertForMultilevelCTC
        from quran_muaalem.modeling.multi_level_tokenizer import MultiLevelTokenizer
        from transformers import AutoFeatureExtractor

        if fils:
            torch.set_num_threads(fils)
        t = time.time()
        self.appareil = appareil
        self.modele = Wav2Vec2BertForMultilevelCTC.from_pretrained(modele).eval().to(appareil)
        self.tok = MultiLevelTokenizer(modele)
        self.extracteur = AutoFeatureExtractor.from_pretrained(modele)
        self.chargement_s = round(time.time() - t, 2)
        # passe avant du réseau : remplaçable (ex. Space ZeroGPU, où seul ce calcul doit tourner sur GPU)
        self.reseau = self.passe_avant

    @torch.inference_mode()
    def passe_avant(self, feats: dict) -> dict:
        """Caractéristiques audio -> logits par niveau (sur processeur, en float32)."""
        feats = {k: v.to(self.appareil) for k, v in feats.items()}
        logits = self.modele(**feats, return_dict=False)[0]
        return {k: v.float().cpu() for k, v in logits.items()}

    @torch.inference_mode()
    def __call__(self, w: np.ndarray, ref: Reference) -> Sortie:
        from quran_muaalem.decode import multilevel_greedy_decode, phonemes_level_greedy_decode
        from quran_muaalem.inference import format_sifat
        from quran_transcript import chunck_phonemes

        t = time.time()
        ref_ids = self.tok.tokenize([ref.phonemes], [ref.sifat], to_dict=True,
                                    return_tensors="pt", padding="longest")["input_ids"]
        feats = self.extracteur([w], sampling_rate=FREQ, return_tensors="pt")
        logits = self.reseau(dict(feats))
        probs = {k: torch.softmax(v, dim=-1).float() for k, v in logits.items()}
        ph_units = phonemes_level_greedy_decode(probs["phonemes"], self.tok.id_to_vocab["phonemes"])
        chunks = [chunck_phonemes(u.text) for u in ph_units]
        niveaux = multilevel_greedy_decode(
            level_to_probs=probs,
            level_to_id_to_vocab=self.tok.id_to_vocab,
            level_to_ref_ids=ref_ids,
            chunked_phonemes_batch=chunks,
            ref_chuncked_phonemes_batch=[[s.phonemes for s in ref.sifat]],
            phonemes_units=ph_units,
        )
        sifat = format_sifat(niveaux, chunks, self.tok)[0]
        u = niveaux["phonemes"][0]
        return Sortie(
            phonemes=u.text,
            confiance=[float(p) for p in (u.probs.tolist() if hasattr(u.probs, "tolist") else u.probs)],
            sifat=sifat,
            logprobs={k: torch.log_softmax(v[0].float(), dim=-1).numpy() for k, v in logits.items()},
            vocab=self.tok.id_to_vocab,
            calcul_s=round(time.time() - t, 2),
        )
