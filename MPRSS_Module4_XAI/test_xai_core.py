"""
test_xai_core.py - offline checks for xai_core.py (needs numpy, scikit-learn, pandas).

Run:  python test_xai_core.py
Prints PASS / FAIL per check. Exit code 0 only if everything passes.
Includes "mutation" checks: the code is broken on purpose and the test MUST fail.
"""
import itertools
import json
import sys
import warnings

import numpy as np

import xai_core as X

warnings.filterwarnings("ignore")
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(("PASS  " if ok else "FAIL  ") + name + (("   [" + detail + "]") if detail else ""))


# ---- reference implementation: the textbook definition, by brute force -------
def brute_force(value_fn, n):
    phi = np.zeros(n)
    perms = list(itertools.permutations(range(n)))
    for perm in perms:
        mask = np.zeros(n)
        prev = value_fn(mask[None, :])[0]
        for p in perm:
            mask[p] = 1.0
            cur = value_fn(mask[None, :])[0]
            phi[p] += cur - prev
            prev = cur
    return phi / len(perms)


rng0 = np.random.default_rng(123)
W = rng0.normal(size=(6, 6))


def interacting_game(masks):
    """Non-additive on purpose: pairwise products and a threshold."""
    m = np.asarray(masks, dtype=float)
    n = m.shape[1]
    w = W[:n, :n]
    return np.einsum("bi,ij,bj->b", m, w, m) + 3.0 * (m.sum(axis=1) >= 3)


# ---------------------------------------------------------------- engine ----
print("== engine ==")
n = 5
r = X.shapley_values(interacting_game, n)
bf = brute_force(interacting_game, n)
check("exact == brute force over all 120 orders (5 players)", np.allclose(r["phi"], bf, atol=1e-10),
      "max diff %.2e" % np.abs(r["phi"] - bf).max())
check("exact: method label and zero se", r["method"] == "exact" and np.all(r["se"] == 0))
check("exact: efficiency sum(phi) == score - baseline",
      abs(r["phi"].sum() - (r["v_full"] - r["v_empty"])) < 1e-10)

n = 12
big = lambda m: interacting_game_12(m)
W12 = np.random.default_rng(7).normal(size=(12, 12))


def interacting_game_12(masks):
    m = np.asarray(masks, dtype=float)
    return np.einsum("bi,ij,bj->b", m, W12, m) + 2.0 * np.sqrt(m.sum(axis=1))


ex = X.shapley_values(interacting_game_12, 12, exact_max=12)
sm = X.shapley_values(interacting_game_12, 12, n_perm=600, seed=1, exact_max=10)
check("12 players: exact path used when exact_max allows", ex["method"] == "exact")
check("12 players: sampling path used by default", sm["method"] == "permutation_sampling" and sm["n_pairs"] == 600)
err = np.abs(sm["phi"] - ex["phi"])
check("sampling converges to exact (max err < 0.25 with 600 pairs)", err.max() < 0.25, "max err %.3f" % err.max())
check("sampling: efficiency holds EXACTLY (not just on average)",
      abs(sm["phi"].sum() - (sm["v_full"] - sm["v_empty"])) < 1e-9)
check("sampling: true value within 4 standard errors for every player",
      np.all(err <= 4 * sm["se"] + 1e-9), "worst %.2f se" % (err / np.maximum(sm["se"], 1e-12)).max())

wts = np.linspace(-3, 5, 14)
additive = lambda m: np.asarray(m) @ wts + 10.0
ad = X.shapley_values(additive, 14, n_perm=5, seed=3)
check("additive game: sampling returns the planted weights exactly", np.allclose(ad["phi"], wts, atol=1e-9))
check("additive game: baseline is the intercept", abs(ad["v_empty"] - 10.0) < 1e-9)

a = X.shapley_values(interacting_game_12, 12, n_perm=50, seed=5)
b = X.shapley_values(interacting_game_12, 12, n_perm=50, seed=5)
c = X.shapley_values(interacting_game_12, 12, n_perm=50, seed=6)
check("same seed -> identical output", np.array_equal(a["phi"], b["phi"]))
check("different seed -> different estimate", not np.array_equal(a["phi"], c["phi"]))

z = X.shapley_values(lambda m: np.full(len(m), 7.0), 0)
check("zero players handled", z["phi"].size == 0 and z["v_full"] == 7.0)
one = X.shapley_values(lambda m: 4.0 * np.asarray(m)[:, 0], 1)
check("one player gets the whole difference", abs(one["phi"][0] - 4.0) < 1e-12)
two_pl = X.shapley_values(lambda m: np.asarray(m).sum(axis=1), 11, n_perm=2, seed=0)
check("minimum n_perm=2 works", two_pl["phi"].shape == (11,))
try:
    X.shapley_values(additive, 14, n_perm=1)
    check("n_perm=1 rejected", False)
except ValueError:
    check("n_perm=1 rejected", True)
try:
    X.shapley_values(lambda m: np.full(len(m), np.nan), 3)
    check("NaN from the model is rejected, not silently used", False)
except ValueError:
    check("NaN from the model is rejected, not silently used", True)

# ------------------------------------------------------------ static --------
print("== static explainer ==")
from sklearn.ensemble import RandomForestClassifier
import pandas as pd

cols = ["f%02d" % i for i in range(30)]
cats = {c: ("Permission" if i % 2 else "API call") for i, c in enumerate(cols)}
rs = np.random.default_rng(0)
Xtr = (rs.random((3000, 30)) < 0.3).astype(float)
ytr = ((Xtr[:, 3] == 1) & (Xtr[:, 7] == 1)).astype(int)          # planted rule: f03 AND f07
ytr = np.where(rs.random(3000) < 0.03, 1 - ytr, ytr)
rf = RandomForestClassifier(n_estimators=60, random_state=0, class_weight="balanced").fit(pd.DataFrame(Xtr, columns=cols), ytr)

se_ = X.StaticExplainer(rf, cols, cats)
active = ["f03", "f07", "f10", "f11", "f12"]
out = se_.explain(active)
direct = 100 * rf.predict_proba(pd.DataFrame([[1.0 if c in active else 0.0 for c in cols]], columns=cols))[0, 1]
base = 100 * rf.predict_proba(pd.DataFrame([[0.0] * 30], columns=cols))[0, 1]
check("static: score equals the model's own score for that APK", abs(out["score"] - direct) < 0.01,
      "%.2f vs %.2f" % (out["score"], direct))
check("static: baseline equals the empty APK", abs(out["base_score"] - base) < 0.01)
check("static: points add up to score - baseline",
      abs(sum(t["points"] for t in out["top_features"]) + out["other_points"] - (out["score"] - out["base_score"])) < 0.02)
top2 = {t["name"] for t in out["top_features"][:2]}
check("static: planted rule features f03 and f07 are the top two", top2 == {"f03", "f07"}, str(top2))
check("static: exact flag for 5 players", out["exact"] is True)
check("static: categories attached", out["top_features"][0]["category"] in ("Permission", "API call"))

many = ["f%02d" % i for i in range(0, 30, 2)] + ["f03", "f07"]
out2 = se_.explain(many, n_perm=40, seed=1, top_k=5)
check("static: 17 players uses sampling", out2["method"] == "permutation_sampling")
check("static: top_k respected", len(out2["top_features"]) == 5)
check("static: sampled points still add up",
      abs(sum(t["points"] for t in out2["top_features"]) + out2["other_points"] - (out2["score"] - out2["base_score"])) < 0.02)
out3 = se_.explain(["f03", "f03", "not_a_feature"])
check("static: duplicates collapsed, unknown names ignored and reported",
      out3["n_features_used"] == 1 and out3["n_ignored"] == 1 and out3["ignored_preview"] == ["not_a_feature"])
out4 = se_.explain([])
check("static: empty APK gives score == baseline", out4["n_features_used"] == 0 and out4["score"] == out4["base_score"])
check("static: output is plain JSON", json.dumps(out) and json.dumps(out2) and json.dumps(out4))

# ---------------------------------------------------------- behavioral -----
print("== behavioral explainer ==")
vocab = ["api.A", "api.B", "api.C", "api.D", "api.E", "api.F"]


def planted_score(seqs):
    """Stand-in for the LSTM: +30 if A seen, +20 if B seen, -5 if C seen, base 10."""
    out = []
    for s in seqs:
        v = 10.0 + (30 if "api.A" in s else 0) + (20 if "api.B" in s else 0) - (5 if "api.C" in s else 0)
        out.append(v)
    return np.array(out)


be = X.BehavioralExplainer(planted_score, vocab, max_len=64, min_len=5)
ev = [{"ts": 5 - i, "api": a} for i, a in enumerate(["api.A", "api.B", "api.C", "api.D", "api.D", "api.E"])]
ev.append({"ts": 9, "api": "not.in.vocab"})
res = be.explain(ev)
pts = {t["name"]: t["points"] for t in res["top_apis"]}
check("behavioral: planted +30 / +20 / -5 recovered",
      abs(pts["api.A"] - 30) < 1e-6 and abs(pts["api.B"] - 20) < 1e-6 and abs(pts["api.C"] + 5) < 1e-6, str(pts))
check("behavioral: irrelevant APIs get zero", abs(pts["api.D"]) < 1e-6 and abs(pts["api.E"]) < 1e-6)
check("behavioral: baseline and score", abs(res["base_score"] - 10) < 1e-6 and abs(res["score"] - 55) < 1e-6)
check("behavioral: out-of-vocabulary call ignored", res["n_calls"] == 6)
check("behavioral: timestamps sort the order",
      be.build_sequence(ev)[0] == "api.E")  # ts=0 is the last event in ev (api.E)
short = be.explain([{"ts": 1, "api": "api.A"}] * 3)
check("behavioral: fewer than 5 calls -> score None with a note", short["score"] is None and "Not explained" in short["note"])
check("behavioral: count per API reported", {t["name"]: t["count"] for t in be.explain(ev + [{"ts": 20, "api": "api.D"}])["top_apis"]}["api.D"] == 3)
bad_ts = [{"api": "api.A"}, {"api": "api.B", "ts": "x"}, {"api": "api.C"}, {"api": "api.D"}, {"api": "api.E"}]
check("behavioral: missing/odd timestamps do not crash", be.explain(bad_ts)["score"] is not None)
capped = X.BehavioralExplainer(planted_score, vocab, max_len=6, min_len=5)
check("behavioral: sequence capped at max_len", len(capped.build_sequence([{"ts": i, "api": "api.A"} for i in range(50)])) == 6)
check("behavioral: plain JSON", json.dumps(res) and json.dumps(short))

# ------------------------------------------------------------ anomaly ------
print("== anomaly explainer ==")
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

NF = 66
fc = ["flow_feat_%02d" % i for i in range(NF)]
rs = np.random.default_rng(5)
benign_raw = np.expm1(np.abs(rs.normal(3.0, 1.0, size=(1500, NF))))
logged = np.log1p(benign_raw)
scaler = StandardScaler().fit(logged)
oc = OneClassSVM(kernel="rbf", nu=0.05, gamma=0.1).fit(scaler.transform(logged)[:800])
ae = X.AnomalyExplainer(oc, scaler, fc)


def make_flow(z_by_index=None):
    z = np.zeros(NF)
    for i, v in (z_by_index or {}).items():
        z[i] = v
    raw = np.expm1(scaler.mean_ + z * scaler.scale_)
    return {c: float(raw[i]) for i, c in enumerate(fc)}


normal = make_flow()
odd = make_flow({4: 3.0, 9: 4.0, 20: 2.5})
extreme = make_flow({i: 40.0 for i in range(NF)})

sc = ae.score_flows([normal, odd, extreme])
check("anomaly: average normal flow scores lowest", sc[0] < sc[1] <= sc[2] + 1e-9, str(np.round(sc, 2)))
res = ae.explain([normal, odd])
check("anomaly: reports the max-score flow (index 1)", res["flow_index"] == 1)
check("anomaly: score equals the model's own max score", abs(res["score"] - ae.score_flows([normal, odd]).max()) < 0.01)
names = [t["name"] for t in res["top_features"][:3]]
check("anomaly: planted unusual features are the top three", set(names) == {fc[4], fc[9], fc[20]}, str(names))
check("anomaly: baseline equals the average normal flow's score", abs(res["base_score"] - sc[0]) < 0.01,
      "%.2f vs %.2f" % (res["base_score"], sc[0]))
check("anomaly: points add up to score - baseline",
      abs(sum(t["points"] for t in res["top_features"]) + res["other_points"] - (res["score"] - res["base_score"])) < 0.05)
check("anomaly: z-scores reported", abs(res["top_features"][0]["z_score"]) > 2)
check("anomaly: typical_value reported", res["top_features"][0]["typical_value"] is not None)
check("anomaly: sampling used for 66 features", res["method"] == "permutation_sampling")
check("anomaly: moderately odd flow is NOT marked saturated", res["saturated"] is False)
sat = ae.explain([extreme])
check("anomaly: extreme flow IS marked saturated, with a note", sat["saturated"] is True and sat["note"])
empty = ae.explain([])
check("anomaly: no flows -> score None with a note", empty["score"] is None and "no network flows" in empty["note"])
try:
    ae.explain([{"flow_feat_00": 1.0}])
    check("anomaly: incomplete flow record rejected clearly", False)
except ValueError as e:
    check("anomaly: incomplete flow record rejected clearly", "missing" in str(e))
nanflow = dict(normal)
nanflow[fc[0]] = float("nan")
nf = ae.explain([nanflow])
check("anomaly: NaN in a flow is handled", nf["score"] is not None)
check("anomaly: plain JSON", json.dumps(res) and json.dumps(sat) and json.dumps(empty))

# preprocessing must match training: log1p on EVERY column (the Module 3 port bug)
bad = X.AnomalyExplainer(oc, scaler, fc)
good_z = bad._z(ae._matrix([odd]))
manual = scaler.transform(np.log1p(ae._matrix([odd])))
check("anomaly: preprocessing == log1p on all columns then scaler", np.allclose(good_z, manual))

# ----------------------------------------------------------- loading -------
print("== feature file loader ==")
import os
import tempfile

with tempfile.TemporaryDirectory() as d:
    def dump(obj):
        p = os.path.join(d, "f.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(obj, f)
        return p

    c1, k1 = X.load_feature_info(dump(["a", "b"]))
    check("loader: plain list", c1 == ["a", "b"] and k1 == {})
    c2, k2 = X.load_feature_info(dump({"feature_columns": ["a", "b"], "categories": {"a": "Intent"}}))
    check("loader: dict with categories", c2 == ["a", "b"] and k2 == {"a": "Intent"})
    c3, k3 = X.load_feature_info(dump([{"feature": "a", "category": "Intent"}, {"feature": "b", "category": "API"}]))
    check("loader: list of records", c3 == ["a", "b"] and k3["b"] == "API")
    c4, k4 = X.load_feature_info(dump({"a": "Intent", "b": "API"}))
    check("loader: name -> category map", c4 == ["a", "b"] and k4["a"] == "Intent")
    try:
        X.load_feature_info(dump({"foo": 1}))
        check("loader: unknown layout gives a clear error", False)
    except ValueError as e:
        check("loader: unknown layout gives a clear error", "keys" in str(e))

# ----------------------------------------------------------- mutations -----
print("== mutation checks (these break the code on purpose; the test must catch it) ==")
from math import factorial as real_fact

# 1. wrong Shapley weight -> exact path must disagree with brute force
orig = X.factorial
X.factorial = lambda k: real_fact(k) if k < 3 else real_fact(k) + 1
bad_r = X.shapley_values(interacting_game, 5)
X.factorial = orig
check("mutation 1 (wrong weights) is detected", not np.allclose(bad_r["phi"], bf, atol=1e-6))

# 2. sampling without re-indexing contributions by player -> efficiency still holds, but the answer is wrong
orig_sampled = X._sampled


def broken_sampled(value_fn, n, n_pairs, rng):
    phi, se, v0, v1 = orig_sampled(value_fn, n, n_pairs, rng)
    return phi[::-1].copy(), se, v0, v1


X._sampled = broken_sampled
mut = X.shapley_values(additive, 14, n_perm=5, seed=3)
X._sampled = orig_sampled
check("mutation 2 (players mixed up) is detected", not np.allclose(mut["phi"], wts, atol=1e-6))

# 3. baseline wrong in the static explainer -> baseline check must fail
class WrongBase(X.StaticExplainer):
    def _predict(self, X_):
        return super()._predict(X_) + (X_.sum(axis=1) == 0) * 7.0


wb = WrongBase(rf, cols, cats).explain(active)
check("mutation 3 (wrong baseline) is detected", abs(wb["base_score"] - base) > 1.0)

# 4. anomaly explainer skipping the log transform -> preprocessing check must fail
class NoLog(X.AnomalyExplainer):
    def _z(self, X_raw):
        return self.scaler.transform(np.clip(X_raw, 0, None))


nl = NoLog(oc, scaler, fc)
check("mutation 4 (log transform skipped) is detected", not np.allclose(nl._z(ae._matrix([odd])), manual))

# -------------------------------------------------------------- summary ----
passed, total = sum(RESULTS), len(RESULTS)
print("\n%d of %d checks passed" % (passed, total))
sys.exit(0 if passed == total else 1)