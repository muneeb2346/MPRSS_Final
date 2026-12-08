"""
xai_core.py - Module 4 (Explainable AI) engine for MPRSS.

What it does
------------
For ONE prediction it tells you how many score points each input added or
removed. The numbers are Shapley values (the quantity that SHAP is built on):
every input ("player") gets its average marginal effect over all the orders in
which the inputs could be revealed. The points ALWAYS add up to

        score - baseline

so nothing is hidden or invented. No `shap` package is needed: this file only
needs numpy (the models themselves need scikit-learn / PyTorch).

Three explainers, one per score:

    StaticExplainer      Module 2, Random Forest on Drebin-215 features
                         players  = the features the APK actually has
                         absent   = feature set to 0
                         baseline = score of an APK with none of the features

    BehavioralExplainer  Module 1, LSTM on monitored API calls
                         players  = the distinct monitored APIs seen
                         absent   = every call of that API removed (the other
                                    calls keep their order)
                         baseline = model output with no evidence at all

    AnomalyExplainer     Module 3, One-Class SVM on flow features
                         players  = the 66 features of the MOST anomalous flow
                         absent   = feature replaced by the average normal flow
                                    (z = 0 in the model's scaled space)
                         baseline = score of the average normal flow

Method: exact enumeration for up to `exact_max` (10) players, otherwise
permutation sampling with antithetic pairs (each random order is also used
reversed). `n_perm` means the number of PAIRS. A fixed seed makes every
explanation reproducible. `se_points` is the standard error of the estimate
(0 for exact results).
"""
from __future__ import annotations

import json
import math
import warnings
from math import factorial

import numpy as np

METHOD_TEXT = (
    "Shapley values (the quantity SHAP is built on): exact for up to 10 inputs, "
    "otherwise estimated by permutation sampling with antithetic pairs"
)

_CHUNK = 4096  # rows handed to a model in one call


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def to_plain(obj):
    """Recursively turn numpy types into plain Python so json.dumps works.
    NaN / infinity become None (JSON has no such numbers)."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.ndarray):
        return to_plain(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_plain(v) for v in obj]
    return str(obj)


def _eval(value_fn, masks):
    """Call value_fn on a (B, n) mask matrix, in chunks, and validate."""
    masks = np.asarray(masks, dtype=np.float64)
    out = []
    for start in range(0, masks.shape[0], _CHUNK):
        part = np.asarray(value_fn(masks[start:start + _CHUNK]), dtype=np.float64).reshape(-1)
        if part.shape[0] != masks[start:start + _CHUNK].shape[0]:
            raise ValueError("value_fn must return one value per mask row")
        out.append(part)
    v = np.concatenate(out) if out else np.zeros(0)
    if not np.all(np.isfinite(v)):
        raise ValueError("value_fn returned a non-finite value")
    return v


# ----------------------------------------------------------------------------
# the Shapley engine
# ----------------------------------------------------------------------------
def _exact(value_fn, n):
    size_all = 1 << n
    idx = np.arange(size_all, dtype=np.int64)
    masks = ((idx[:, None] >> np.arange(n)) & 1).astype(np.float64)  # row k: subset k
    v = _eval(value_fn, masks)
    size = masks.sum(axis=1).astype(np.int64)
    w = np.array([factorial(s) * factorial(n - s - 1) / factorial(n) for s in range(n)])
    phi = np.zeros(n)
    for i in range(n):
        without = idx[((idx >> i) & 1) == 0]
        with_i = without | (1 << i)
        phi[i] = float(np.sum(w[size[without]] * (v[with_i] - v[without])))
    return phi, float(v[0]), float(v[size_all - 1])


def _sampled(value_fn, n, n_pairs, rng):
    perms = np.stack([rng.permutation(n) for _ in range(n_pairs)])        # (P, n)
    both = np.concatenate([perms, perms[:, ::-1]], axis=0)               # (2P, n)
    rows = np.arange(both.shape[0])[:, None]
    pos = np.empty_like(both)
    pos[rows, both] = np.arange(n)[None, :]            # pos[r, player] = place in order r

    ends = _eval(value_fn, np.vstack([np.zeros((1, n)), np.ones((1, n))]))
    v_empty, v_full = float(ends[0]), float(ends[1])

    if n > 1:
        ks = np.arange(1, n)                                              # prefix sizes 1..n-1
        masks = pos[:, None, :] < ks[None, :, None]                       # (2P, n-1, n)
        mid = _eval(value_fn, masks.reshape(-1, n)).reshape(both.shape[0], n - 1)
    else:
        mid = np.zeros((both.shape[0], 0))

    path = np.concatenate(
        [np.full((both.shape[0], 1), v_empty), mid, np.full((both.shape[0], 1), v_full)], axis=1
    )                                                                     # (2P, n+1)
    marginal = path[:, 1:] - path[:, :-1]          # marginal[r, j]: gain of j-th player in order r
    contrib = np.empty_like(marginal)
    contrib[rows, both] = marginal                 # re-index by player
    pair = 0.5 * (contrib[:n_pairs] + contrib[n_pairs:])                  # antithetic average
    phi = pair.mean(axis=0)
    se = pair.std(axis=0, ddof=1) / math.sqrt(n_pairs)
    return phi, se, v_empty, v_full


def shapley_values(value_fn, n_players, n_perm=40, seed=0, exact_max=10):
    """Shapley values of a set game.

    value_fn(masks) -> values.  `masks` is a (B, n) 0/1 float matrix, row =
    which players are PRESENT; it must return B numbers (the game's value for
    each row).  Returns a dict:
        phi      (n,) points per player
        se       (n,) standard error (0 when exact)
        v_empty  value with nobody present      (the baseline)
        v_full   value with everybody present   (the score)
        method   'exact' | 'permutation_sampling'
    and always  sum(phi) == v_full - v_empty  (exactly, up to float rounding).
    """
    n = int(n_players)
    if n < 0:
        raise ValueError("n_players must be >= 0")
    if n == 0:
        v = _eval(value_fn, np.zeros((1, 0)))
        return {"phi": np.zeros(0), "se": np.zeros(0), "v_empty": float(v[0]),
                "v_full": float(v[0]), "method": "exact", "n_players": 0, "n_pairs": 0}
    if n <= int(exact_max):
        phi, v0, v1 = _exact(value_fn, n)
        return {"phi": phi, "se": np.zeros(n), "v_empty": v0, "v_full": v1,
                "method": "exact", "n_players": n, "n_pairs": 0}
    n_pairs = int(n_perm)
    if n_pairs < 2:
        raise ValueError("n_perm must be at least 2 when sampling is used")
    rng = np.random.default_rng(int(seed))
    phi, se, v0, v1 = _sampled(value_fn, n, n_pairs, rng)
    return {"phi": phi, "se": se, "v_empty": v0, "v_full": v1,
            "method": "permutation_sampling", "n_players": n, "n_pairs": n_pairs}


# ----------------------------------------------------------------------------
# text helpers shared by the explainers
# ----------------------------------------------------------------------------
def _rank(items):
    return sorted(items, key=lambda it: -abs(it["points"]))


def _phrase(items, positive, k):
    chosen = [it for it in items if (it["points"] > 0) == positive and abs(it["points"]) >= 0.05][:k]
    return ", ".join("%s (%+.1f)" % (it["name"], it["points"]) for it in chosen)


def _summary(label, score, base, items, base_desc):
    diff = score - base
    if abs(diff) < 0.05:
        head = "The %s score is %.1f, essentially the baseline of %.1f (%s)." % (label, score, base, base_desc)
    else:
        head = "The %s score is %.1f, %.1f points %s the baseline of %.1f (%s)." % (
            label, score, abs(diff), "above" if diff > 0 else "below", base, base_desc)
    parts = [head]
    up = _phrase(items, True, 3)
    down = _phrase(items, False, 2)
    if up:
        parts.append("Raising it most: %s." % up)
    if down:
        parts.append("Lowering it: %s." % down)
    return " ".join(parts)


def _finish(items_all, top_k, score, base):
    """Rank, cut to top_k, and compute what the cut-off items add up to."""
    ranked = _rank(items_all)
    top = ranked if top_k is None else ranked[: int(top_k)]
    rest = ranked[len(top):]
    other = float(sum(it["points"] for it in rest))
    return ranked, top, other


# ----------------------------------------------------------------------------
# static (Module 2)
# ----------------------------------------------------------------------------
class StaticExplainer:
    def __init__(self, model, feature_columns, feature_categories=None, exact_max=10):
        self.model = model
        self.columns = [str(c) for c in feature_columns]
        self.index = {c: i for i, c in enumerate(self.columns)}
        self.categories = {str(k): str(v) for k, v in (feature_categories or {}).items()}
        self.exact_max = exact_max
        classes = list(getattr(model, "classes_", [0, 1]))
        if 1 not in classes:
            raise ValueError("the model has no class 1 (malware); classes_ = %r" % (classes,))
        self.pos_col = classes.index(1)
        names = getattr(model, "feature_names_in_", None)
        self._frame_cols = None
        if names is not None:
            names = [str(x) for x in names]
            if set(names) != set(self.columns):
                raise ValueError("the model's feature names differ from feature_columns.json")
            self._frame_cols = names

    def _predict(self, X):
        if self._frame_cols is not None:
            try:
                import pandas as pd
                frame = pd.DataFrame(X, columns=self.columns)[self._frame_cols]
                return 100.0 * self.model.predict_proba(frame)[:, self.pos_col]
            except ImportError:
                pass
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return 100.0 * self.model.predict_proba(X)[:, self.pos_col]

    def explain(self, active_features, n_perm=40, seed=0, top_k=10):
        seen, known, ignored = set(), [], []
        for name in active_features:
            name = str(name)
            if name in seen:
                continue
            seen.add(name)
            (known if name in self.index else ignored).append(name)
        cols = np.array([self.index[c] for c in known], dtype=np.int64)
        width = len(self.columns)

        def value_fn(masks):
            X = np.zeros((masks.shape[0], width))
            if cols.size:
                X[:, cols] = masks
            return self._predict(X)

        res = shapley_values(value_fn, len(known), n_perm, seed, self.exact_max)
        items_all = [{
            "name": known[i],
            "category": self.categories.get(known[i], "Unknown"),
            "points": float(res["phi"][i]),
            "se_points": float(res["se"][i]),
        } for i in range(len(known))]
        ranked, top, other = _finish(items_all, top_k, res["v_full"], res["v_empty"])
        score, base = res["v_full"], res["v_empty"]
        return to_plain({
            "score": round(score, 2),
            "base_score": round(base, 2),
            "top_features": [dict(it, points=round(it["points"], 3), se_points=round(it["se_points"], 3)) for it in top],
            "other_points": round(other, 3),
            "n_features_used": len(known),
            "n_ignored": len(ignored),
            "ignored_preview": ignored[:5],
            "summary": _summary("static", score, base, ranked,
                                "an app that has none of the %d features the model reads" % width),
            "baseline": "an APK with none of the model's %d features" % width,
            "method": res["method"],
            "exact": res["method"] == "exact",
        })


# ----------------------------------------------------------------------------
# behavioral (Module 1)
# ----------------------------------------------------------------------------
class BehavioralExplainer:
    """score_fn(list_of_sequences) -> array of scores (0-100). A sequence is a
    list of API NAMES (strings). The adapter that wraps the real LSTM does the
    name -> token conversion, so this class is model-agnostic and testable."""

    def __init__(self, score_fn, vocab, max_len=64, min_len=5, exact_max=10, sequence_fn=None):
        """sequence_fn(events) -> list of API names. When given (the live service passes Module 1's own
        events_to_sequence), the explainer explains EXACTLY the sequence Module 1 scored."""
        self.score_fn = score_fn
        self.vocab = set(vocab.keys() if isinstance(vocab, dict) else vocab)
        self.max_len = int(max_len)
        self.min_len = int(min_len)
        self.exact_max = exact_max
        self.sequence_fn = sequence_fn

    def build_sequence(self, events):
        """Keep monitored calls, order them by time, cap at max_len."""
        if self.sequence_fn is not None:
            return list(self.sequence_fn(events))
        kept = [e for e in events if isinstance(e, dict) and e.get("api") in self.vocab]
        try:
            stamps = [float(e["ts"]) for e in kept]
            order = sorted(range(len(kept)), key=lambda i: (stamps[i], i))
            kept = [kept[i] for i in order]
        except (KeyError, TypeError, ValueError):
            pass  # a missing/odd timestamp: keep arrival order
        return [e["api"] for e in kept][: self.max_len]

    def explain(self, events, n_perm=40, seed=0, top_k=10):
        seq = self.build_sequence(events)
        if len(seq) < self.min_len:
            return to_plain({
                "score": None, "base_score": None, "top_apis": [], "other_points": 0.0,
                "n_calls": len(seq),
                "note": "Not explained: only %d monitored calls were observed (the model needs at least %d)."
                        % (len(seq), self.min_len),
                "method": "none", "exact": True,
            })
        players = []
        for a in seq:
            if a not in players:
                players.append(a)
        pidx = {a: i for i, a in enumerate(players)}
        counts = {a: seq.count(a) for a in players}

        def value_fn(masks):
            seqs = [[a for a in seq if masks[b, pidx[a]] > 0.5] for b in range(masks.shape[0])]
            return np.asarray(self.score_fn(seqs), dtype=np.float64).reshape(-1)

        res = shapley_values(value_fn, len(players), n_perm, seed, self.exact_max)
        items_all = [{
            "name": players[i], "count": counts[players[i]],
            "points": float(res["phi"][i]), "se_points": float(res["se"][i]),
        } for i in range(len(players))]
        ranked, top, other = _finish(items_all, top_k, res["v_full"], res["v_empty"])
        score, base = res["v_full"], res["v_empty"]
        return to_plain({
            "score": round(score, 2),
            "base_score": round(base, 2),
            "top_apis": [dict(it, points=round(it["points"], 3), se_points=round(it["se_points"], 3)) for it in top],
            "other_points": round(other, 3),
            "n_calls": len(seq),
            "n_distinct_apis": len(players),
            "summary": _summary("behavioral", score, base, ranked, "the model's output when it sees no monitored calls"),
            "baseline": "the model's output with no evidence (no monitored calls)",
            "note": "Explained per API type (all calls of one API removed together), because call order carries "
                    "little information in this model. Some removal combinations leave fewer calls than the model "
                    "saw in training, so read the points as a guide, not as exact amounts.",
            "method": res["method"],
            "exact": res["method"] == "exact",
        })


# ----------------------------------------------------------------------------
# anomaly (Module 3)
# ----------------------------------------------------------------------------
class AnomalyExplainer:
    """Uses the SAME preprocessing the model was trained with: negatives clipped
    to 0, log1p on EVERY column (ports included), then the fitted scaler."""

    SATURATION_RAW = 1e-6  # kernel sum below this = the flow sits at the model's floor

    def __init__(self, ocsvm, scaler, feature_columns, exact_max=10):
        self.ocsvm = ocsvm
        self.scaler = scaler
        self.columns = [str(c) for c in feature_columns]
        self.exact_max = exact_max
        n_in = getattr(scaler, "n_features_in_", len(self.columns))
        if n_in != len(self.columns):
            raise ValueError("scaler expects %d features but %d column names were given" % (n_in, len(self.columns)))

    # --- model pieces -------------------------------------------------------
    def _z(self, X_raw):
        logged = np.log1p(np.clip(X_raw, 0.0, None))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return self.scaler.transform(logged)

    def _decision(self, Z):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return self.ocsvm.decision_function(Z)

    @staticmethod
    def _score(decision):
        return 100.0 / (1.0 + np.exp(np.clip(decision, -50.0, 50.0)))

    def _matrix(self, flow_records):
        rows = []
        for rec in flow_records:
            if not isinstance(rec, dict):
                raise ValueError("every flow record must be an object of feature -> value")
            missing = [c for c in self.columns if c not in rec]
            if missing:
                raise ValueError("a flow record is missing %d of %d expected features, e.g. %s"
                                 % (len(missing), len(self.columns), missing[:3]))
            rows.append([float(rec[c]) if rec[c] is not None else 0.0 for c in self.columns])
        X = np.array(rows, dtype=np.float64).reshape(len(rows), len(self.columns))
        return np.nan_to_num(X, nan=0.0, posinf=1e15, neginf=0.0)

    # --- public -------------------------------------------------------------
    def score_flows(self, flow_records):
        """Per-flow anomaly scores exactly as the explainer sees them."""
        if not flow_records:
            return np.zeros(0)
        return self._score(self._decision(self._z(self._matrix(flow_records))))

    def explain(self, flow_records, n_perm=30, seed=0, top_k=10):
        if not flow_records:
            return to_plain({
                "score": None, "base_score": None, "top_features": [], "other_points": 0.0,
                "flows_analyzed": 0, "note": "Not explained: no network flows were captured.",
                "method": "none", "exact": True, "saturated": False,
            })
        X = self._matrix(flow_records)
        Z = self._z(X)
        dec = self._decision(Z)
        scores = self._score(dec)
        k = int(np.argmax(scores))
        zk, xk = Z[k], X[k]
        raw_kernel = float(dec[k] + getattr(self.ocsvm, "offset_", [0.0])[0]) if hasattr(self.ocsvm, "offset_") else None
        saturated = bool(raw_kernel is not None and raw_kernel < self.SATURATION_RAW)
        flagged = int(np.sum(self.ocsvm.predict(Z) == -1))

        def value_fn(masks):
            Zb = np.where(masks > 0.5, zk[None, :], 0.0)
            return self._score(self._decision(Zb))

        res = shapley_values(value_fn, len(self.columns), n_perm, seed, self.exact_max)
        mean = getattr(self.scaler, "mean_", None)
        items_all = []
        for i, name in enumerate(self.columns):
            typical = float(np.expm1(mean[i])) if mean is not None else None
            items_all.append({
                "name": name,
                "points": float(res["phi"][i]),
                "se_points": float(res["se"][i]),
                "z_score": float(zk[i]),
                "value": float(xk[i]),
                "typical_value": typical,
            })
        ranked, top, other = _finish(items_all, top_k, res["v_full"], res["v_empty"])
        score, base = res["v_full"], res["v_empty"]
        note = ("The most anomalous flow sits at the model's floor value: it is so far from normal traffic that "
                "the score cannot say HOW unusual it is. The points still show which features pushed it away "
                "from the average normal flow.") if saturated else None
        def rnd(it):
            d = dict(it, points=round(it["points"], 3), se_points=round(it["se_points"], 3),
                     z_score=round(it["z_score"], 2), value=round(it["value"], 4))
            if d["typical_value"] is not None:
                d["typical_value"] = round(d["typical_value"], 4)
            return d
        return to_plain({
            "score": round(score, 2),
            "base_score": round(base, 2),
            "top_features": [rnd(it) for it in top],
            "other_points": round(other, 3),
            "n_features": len(self.columns),
            "flows_analyzed": int(len(scores)),
            "flows_flagged": flagged,
            "flow_index": k,
            "saturated": saturated,
            "note": note,
            "summary": _summary("anomaly", score, base, ranked, "an average normal flow"),
            "baseline": "an average normal network flow",
            "method": res["method"],
            "exact": res["method"] == "exact",
        })


# ----------------------------------------------------------------------------
# loading small JSON files (tolerant of a few layouts)
# ----------------------------------------------------------------------------
def _str_list(v):
    return isinstance(v, list) and len(v) > 0 and all(isinstance(x, str) for x in v)


def _dict_list(v):
    return isinstance(v, list) and len(v) > 0 and all(isinstance(x, dict) for x in v)


def _from_records(records):
    name_key = next((k for k in ("feature", "name", "column") if k in records[0]), None)
    if name_key is None:
        return None, {}
    cols = [str(r[name_key]) for r in records]
    cats = {str(r[name_key]): str(r["category"]) for r in records if "category" in r}
    return cols, cats


def load_feature_info(path):
    """Read a feature_columns.json -> (columns, categories). Accepts: a plain
    list of names; a dict holding the list under feature_columns / columns /
    features / feature_names / feature_order; a list of {feature, category};
    a dict mapping name -> category."""
    with open(path, "r", encoding="utf-8-sig") as f:
        obj = json.load(f)
    columns, cats = None, {}
    if _str_list(obj):
        columns = obj
    elif _dict_list(obj):
        columns, cats = _from_records(obj)
    elif isinstance(obj, dict):
        for key in ("feature_columns", "columns", "features", "feature_names", "feature_order"):
            v = obj.get(key)
            if _str_list(v):
                columns = v
                break
            if _dict_list(v):
                columns, cats = _from_records(v)
                break
        for key in ("categories", "feature_categories", "category_map", "feature_category"):
            v = obj.get(key)
            if isinstance(v, dict):
                cats = {str(k): str(c) for k, c in v.items()}
                break
            if _str_list(v) and columns is not None and len(v) == len(columns):
                cats = dict(zip(columns, v))
                break
        if columns is None and obj and all(isinstance(v, str) for v in obj.values()):
            columns, cats = list(obj.keys()), {str(k): str(v) for k, v in obj.items()}
    if columns is None:
        top = type(obj).__name__
        keys = list(obj.keys())[:8] if isinstance(obj, dict) else "n/a"
        raise ValueError("Could not find the list of feature names in %s (top-level %s, keys %s)" % (path, top, keys))
    return [str(c) for c in columns], cats