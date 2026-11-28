"""Thin wrapper around a DeBERTa NLI checkpoint. predict() returns probs in the order
[entailment, neutral, contradiction], whatever the checkpoint's own label order is."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DCFG = json.loads((ROOT / "configs" / "detectors.json").read_text())


class NLI:
    def __init__(self, model_name=None, revision=None, device=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        name = model_name or DCFG["nli_model"]
        rev = revision or DCFG["nli_revision"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(name, revision=rev)
        self.model = AutoModelForSequenceClassification.from_pretrained(name, revision=rev).to(self.device).eval()
        if self.device == "cuda":
            self.model.half()
        id2label = {int(i): l.lower() for i, l in self.model.config.id2label.items()}
        self.order = [next(i for i, l in id2label.items() if l.startswith(p))
                      for p in ("entail", "neutral", "contra")]

    def predict(self, pairs, batch_size=32):
        """pairs: list of (premise, hypothesis). Returns array [n, 3] of probabilities."""
        out = []
        for s in range(0, len(pairs), batch_size):
            chunk = pairs[s:s + batch_size]
            enc = self.tok([p for p, _ in chunk], [h for _, h in chunk], truncation="only_first",
                           max_length=512, padding=True, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                logits = self.model(**enc).logits.float()
            out.append(self.torch.softmax(logits, dim=-1).cpu().numpy()[:, self.order])
        return np.concatenate(out) if out else np.zeros((0, 3))
