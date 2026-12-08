"""
lstm_scorer.py - connects Module 4 to Module 1's trained LSTM (needs PyTorch).

Why a separate file: xai_core.py must stay free of PyTorch so it can be tested anywhere.
This file does only three jobs:

  1. load the model EXACTLY as Module 1 does (it reuses behavior_core.BehaviorScorer),
  2. score MANY call sequences in one go (Shapley needs thousands of model runs),
  3. give the "no evidence at all" baseline. pack_padded_sequence cannot take a length-0
     sequence, but with no calls the LSTM state is all zeros, so the output is exactly the
     bias of the final layer: baseline = 100 * sigmoid(out.bias).

Scores are on Module 1's scale: 100 * sigmoid(logit). Module 1 rounds to 1 decimal; the
explainer does not round internally.
"""
from __future__ import annotations

import numpy as np

import xai_core
from behavior_core import events_to_sequence


def pack_batch(seqs, vocab_index, max_len):
    """list of API-name lists -> (ids, lengths). ids is (B, max_len) int64, 0 = padding;
    lengths is (B,) int64. Sequences longer than max_len are cut (Module 1 does the same)."""
    ids = np.zeros((len(seqs), max_len), dtype=np.int64)
    lengths = np.zeros(len(seqs), dtype=np.int64)
    for r, seq in enumerate(seqs):
        row = []
        for name in seq[:max_len]:
            idx = vocab_index.get(name)
            if idx is None:
                raise ValueError("API name %r is not in the model vocabulary" % (name,))
            row.append(idx)
        ids[r, : len(row)] = row
        lengths[r] = len(row)
    return ids, lengths


def sigmoid100(z):
    """100 * sigmoid(z), numerically stable for large |z|."""
    z = np.asarray(z, dtype=np.float64)
    return 100.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


class LSTMBatchScorer:
    """Callable: list of API-name lists -> numpy array of 0-100 scores."""

    def __init__(self, scorer):
        # `scorer` is a loaded behavior_core.BehaviorScorer (or anything with the same attributes)
        self.scorer = scorer
        self.vocab_index = scorer.vocab_index
        self.max_len = int(scorer.max_len)

    # --- the only two methods that touch PyTorch -----------------------------
    def _logits(self, ids, lengths):
        torch = self.scorer._torch
        x = torch.as_tensor(ids, dtype=torch.long)
        n = torch.as_tensor(lengths, dtype=torch.long)
        with torch.no_grad():
            return self.scorer.model(x, n).cpu().numpy().astype(np.float64)

    def _empty_logit(self):
        return float(self.scorer.model.out.bias.detach().cpu().item())

    # --------------------------------------------------------------------------
    def __call__(self, seqs):
        seqs = list(seqs)
        scores = np.zeros(len(seqs), dtype=np.float64)
        if not seqs:
            return scores
        ids, lengths = pack_batch(seqs, self.vocab_index, self.max_len)
        full = lengths > 0
        if np.any(full):
            scores[full] = sigmoid100(self._logits(ids[full], lengths[full]))
        if np.any(~full):
            scores[~full] = float(sigmoid100(self._empty_logit()))
        return scores


def build_behavioral_explainer(models_dir="models"):
    """Used by xai_service.build_explainers(). Needs models\\behavior_lstm.pt and
    models\\behavior_meta.json plus behavior_model.py / behavior_core.py next to this file."""
    from behavior_core import BehaviorScorer  # imports PyTorch inside

    scorer = BehaviorScorer(models_dir)

    def sequence_names(events):
        # exactly what Module 1 feeds its model: vocabulary calls, time-ordered, capped at max_len
        return events_to_sequence(events, scorer.vocab_index, scorer.max_len)[1]

    return xai_core.BehavioralExplainer(
        LSTMBatchScorer(scorer), scorer.vocab,
        max_len=scorer.max_len, min_len=1, sequence_fn=sequence_names,
    )