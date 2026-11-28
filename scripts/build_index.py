"""Embed every PubMedQA abstract and build the FAISS index.  Usage: python scripts/build_index.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.rag import CFG, PROCESSED, abstract_of, load_questions

PROCESSED.mkdir(parents=True, exist_ok=True)
rows = load_questions()
ids = sorted(rows)
texts = [abstract_of(rows[i]) for i in ids]

model = SentenceTransformer(CFG["embed_model"])
emb = model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=True)
index = faiss.IndexFlatIP(emb.shape[1])
index.add(np.asarray(emb, dtype="float32"))

faiss.write_index(index, str(PROCESSED / "corpus.faiss"))
(PROCESSED / "corpus_ids.json").write_text(json.dumps(ids))
print(f"Indexed {len(ids)} abstracts, dim={emb.shape[1]}")
