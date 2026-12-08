"""
test_lstm_scorer.py - checks for lstm_scorer.py

PART A (always runs, numpy only): everything around the model, with a numpy stand-in for the
        PyTorch forward pass (the two torch methods are overridden).
PART B (runs only where PyTorch and the real model files exist): the real LSTM, compared with
        Module 1's own BehaviorScorer.

Run from the Module 4 folder:   python test_lstm_scorer.py            (models\\ is used for part B)
"""
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
import xai_core
import lstm_scorer as L
from behavior_core import events_to_sequence

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(("PASS  " if ok else "FAIL  ") + name + (("   [" + detail + "]") if detail else ""))


vocab = ["api.%02d" % i for i in range(1, 13)]
vindex = {a: i for i, a in enumerate(vocab, start=1)}
MAXLEN = 16
rs = np.random.default_rng(0)
WTS = rs.normal(0, 1.0, size=len(vocab) + 1)
BIAS = -0.7


class FakeModelScorer(L.LSTMBatchScorer):
    """Numpy stand-in for the LSTM: order-SENSITIVE (earlier calls count more) and it only
    looks at ids[:length], like pack_padded_sequence. Refuses length-0 input, like PyTorch."""

    def __init__(self):
        class S:  # minimal BehaviorScorer lookalike
            pass
        s = S()
        s.vocab_index, s.max_len = vindex, MAXLEN
        super().__init__(s)
        self.calls = []

    def _logits(self, ids, lengths):
        assert ids.ndim == 2 and ids.shape[1] == MAXLEN
        assert (lengths >= 1).all(), "length-0 sequence reached the LSTM"
        self.calls.append(len(lengths))
        out = []
        for row, n in zip(ids, lengths):
            seq = row[:n]
            out.append(BIAS + sum(WTS[t] / (1.0 + 0.1 * k) for k, t in enumerate(seq)) / 3.0)
        return np.array(out)

    def _empty_logit(self):
        return BIAS


print("== PART A: adapter logic with a numpy stand-in model ==")
ids, lens = L.pack_batch([["api.01", "api.03"], [], ["api.12"] * 40], vindex, MAXLEN)
check("pack_batch: shapes and padding", ids.shape == (3, MAXLEN) and ids[0, 2:].sum() == 0 and ids[0, 0] == 1 and ids[0, 1] == 3)
check("pack_batch: lengths, empty and over-long (cut to max_len)", list(lens) == [2, 0, MAXLEN])
try:
    L.pack_batch([["not.a.real.api"]], vindex, MAXLEN)
    check("pack_batch: unknown API name is rejected", False)
except ValueError:
    check("pack_batch: unknown API name is rejected", True)
check("sigmoid100: stable for huge values", L.sigmoid100(1e6) == 100.0 and L.sigmoid100(-1e6) < 1e-20 and abs(L.sigmoid100(0) - 50) < 1e-12)

m = FakeModelScorer()
seqs = [["api.01", "api.02", "api.03"], ["api.05"] * 7, [], ["api.12", "api.01"]]
batch = m(seqs)
check("empty sequence gets the no-evidence baseline 100*sigmoid(bias)", abs(batch[2] - float(L.sigmoid100(BIAS))) < 1e-9, "%.3f" % batch[2])
check("no length-0 input ever reaches the model", sum(m.calls) == 3)
single = np.array([m([s])[0] for s in seqs])
check("padding invariance: batch result == one-at-a-time result", np.allclose(batch, single, atol=1e-12))
check("order sensitivity of the stand-in is real (so the test above means something)",
      abs(m([["api.01", "api.02"]])[0] - m([["api.02", "api.01"]])[0]) > 1e-6)
check("empty input list", m([]).shape == (0,))

# --- the explainer wired the way build_behavioral_explainer wires it -------------------------
sequence_names = lambda events: events_to_sequence(events, vindex, MAXLEN)[1]
ex = xai_core.BehavioralExplainer(m, vocab, max_len=MAXLEN, min_len=5, sequence_fn=sequence_names)

events = [{"ts": 1000 + 10 * i, "api": a} for i, a in enumerate(["api.01", "api.02", "api.02", "api.07", "api.09", "api.01", "api.03"])]
events.insert(3, {"ts": 5, "api": "java.not.in.vocabulary"})
events.insert(0, "garbage")
res = ex.explain(events)
direct = float(m([sequence_names(events)])[0])
check("explainer score == the model's score for Module 1's sequence", abs(res["score"] - direct) < 0.01, "%.2f vs %.2f" % (res["score"], direct))
check("explainer baseline == 100*sigmoid(bias)", abs(res["base_score"] - float(L.sigmoid100(BIAS))) < 0.01)
check("points add up to score - baseline",
      abs(sum(t["points"] for t in res["top_apis"]) + res["other_points"] - (res["score"] - res["base_score"])) < 0.02)
check("explainer sequence == Module 1 events_to_sequence (names, order, filtering)",
      ex.build_sequence(events) == sequence_names(events))
odd = [{"api": "api.04", "ts": "x"}, {"api": "api.05"}, {"api": "api.06", "ts": None}, {"api": "api.01", "ts": 3}, {"api": "api.02", "ts": 1}, 7, None]
check("missing / odd timestamps: same order as Module 1", ex.build_sequence(odd) == sequence_names(odd))
long_ev = [{"ts": i, "api": vocab[i % len(vocab)]} for i in range(200)]
check("sequence capped at max_len like Module 1", len(ex.build_sequence(long_ev)) == MAXLEN)
check("fewer than 5 calls -> not explained", ex.explain(events[:4])["score"] is None)

# real mutation checks
class WrongEmpty(FakeModelScorer):
    def _empty_logit(self):
        return 0.0


wm = xai_core.BehavioralExplainer(WrongEmpty(), vocab, max_len=MAXLEN, sequence_fn=sequence_names).explain(events)
check("mutation 1 (wrong empty baseline) is detected", abs(wm["base_score"] - res["base_score"]) > 5)


check("over-long sequence is cut to max_len, never overflows the id matrix",
      L.pack_batch([["api.01"] * 99], vindex, MAXLEN)[1][0] == MAXLEN)

# ------------------------------------------------------------------ PART B ------
print("\n== PART B: real LSTM vs Module 1's own scorer (needs PyTorch + models\\) ==")
models_dir = sys.argv[1] if len(sys.argv) > 1 else "models"
try:
    import torch  # noqa: F401
    have_torch = True
except Exception:  # noqa: BLE001
    have_torch = False
needed = [os.path.join(models_dir, f) for f in ("behavior_lstm.pt", "behavior_meta.json")]
MISMATCH = 0
if not have_torch:
    print("skipped  (PyTorch is not installed in this Python)")
elif not all(os.path.exists(p) for p in needed):
    print("skipped  (missing %s)" % ", ".join(p for p in needed if not os.path.exists(p)))
else:
    from behavior_core import BehaviorScorer
    scorer = BehaviorScorer(models_dir)
    real = L.LSTMBatchScorer(scorer)
    rng = np.random.default_rng(3)
    names = scorer.vocab
    worst = 0.0
    for trial in range(25):
        n = int(rng.integers(5, scorer.max_len + 1))
        evs = [{"ts": float(i), "api": names[int(rng.integers(len(names)))]} for i in range(n)]
        ref = scorer.score(evs)["behavioral_score"]
        mine = float(real([[e["api"] for e in evs]])[0])
        worst = max(worst, abs(ref - mine))
    ok = worst <= 0.06
    MISMATCH += (not ok)
    print("%s  25 random sequences: largest difference to Module 1 = %.4f (rounding allows 0.05)" % ("PASS" if ok else "MISMATCH", worst))

    seqs = [[names[int(rng.integers(len(names)))] for _ in range(int(rng.integers(5, 40)))] for _ in range(60)]
    together = real(seqs)
    alone = np.array([real([s])[0] for s in seqs])
    ok = np.allclose(together, alone, atol=1e-3)
    MISMATCH += (not ok)
    print("%s  batch of 60 == one at a time (largest diff %.2e)" % ("PASS" if ok else "MISMATCH", np.abs(together - alone).max()))

    ex_real = L.build_behavioral_explainer(models_dir)
    evs = [{"ts": float(i), "api": names[int(rng.integers(len(names)))]} for i in range(30)]
    out = ex_real.explain(evs, n_perm=10)
    ref = scorer.score(evs)["behavioral_score"]
    ok = out["score"] is not None and abs(out["score"] - ref) <= 0.06
    MISMATCH += (not ok)
    print("%s  explainer score %s vs Module 1 %s (baseline %s, %d distinct APIs)" % (
        "PASS" if ok else "MISMATCH", out["score"], ref, out["base_score"], out.get("n_distinct_apis", 0)))

print("\nPART A: %d of %d passed. PART B mismatches: %d" % (sum(RESULTS), len(RESULTS), MISMATCH))
sys.exit(0 if (all(RESULTS) and MISMATCH == 0) else 1)