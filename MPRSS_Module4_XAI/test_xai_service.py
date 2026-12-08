"""
test_xai_service.py - checks for xai_service.py

PART A (always runs, no other service needed):
    builds small stand-in models in a temporary folder, loads them through the
    real build_explainers(), and exercises every endpoint with Flask's test client.

PART B (runs only when the other modules are running on your machine):
    live cross-checks. The explainer's own score must equal the module's score
    for the same input.  Prints PASS / MISMATCH / skipped (never a silent pass).

Run:   python test_xai_service.py                 (A, then B if services answer)
       python test_xai_service.py --models models (folder with the REAL model files for part B)
"""
import json
import os
import shutil
import sys
import tempfile
import warnings

import numpy as np

warnings.filterwarnings("ignore")
import xai_core
import xai_service

RESULTS = []
HERE = os.path.dirname(os.path.abspath(__file__))


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(("PASS  " if ok else "FAIL  ") + name + (("   [" + detail + "]") if detail else ""))


# ============================================================== PART A ======
print("== PART A: service with stand-in models ==")
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

tmp = tempfile.mkdtemp(prefix="xai_test_")
try:
    cols = ["perm_%02d" % i for i in range(20)]
    rs = np.random.default_rng(1)
    Xs = (rs.random((1500, 20)) < 0.3).astype(float)
    ys = ((Xs[:, 2] == 1) & (Xs[:, 5] == 1)).astype(int)
    rf = RandomForestClassifier(n_estimators=40, random_state=0).fit(pd.DataFrame(Xs, columns=cols), ys)
    joblib.dump(rf, os.path.join(tmp, "permission_risk_rf.pkl"))
    with open(os.path.join(tmp, "feature_columns.json"), "w") as f:
        json.dump({"feature_columns": cols, "categories": {c: "Manifest Permission" for c in cols}}, f)

    fcols = ["flow_%02d" % i for i in range(66)]
    raw = np.expm1(np.abs(rs.normal(3, 1, (900, 66))))
    scaler = StandardScaler().fit(np.log1p(raw))
    oc = OneClassSVM(kernel="rbf", nu=0.05, gamma=0.1).fit(scaler.transform(np.log1p(raw))[:500])
    joblib.dump(oc, os.path.join(tmp, "anomaly_ocsvm.pkl"))
    joblib.dump(scaler, os.path.join(tmp, "anomaly_scaler.pkl"))
    with open(os.path.join(tmp, "anomaly_feature_columns.json"), "w") as f:
        json.dump(fcols, f)

    exps, errs, info = xai_service.build_explainers(tmp)
    check("build_explainers loads static and anomaly", set(exps) == {"static", "anomaly"}, str(sorted(exps)))
    check("behavioral failure is recorded, not raised", "behavioral" in errs)

    # stand-in behavioral explainer (the real one needs Module 1's files and PyTorch)
    def fake_score(seqs):
        return np.array([10.0 + 30.0 * ("api.A" in s) for s in seqs])

    exps["behavioral"] = xai_core.BehavioralExplainer(fake_score, ["api.A", "api.B", "api.C"])
    errs.pop("behavioral", None)
    app = xai_service.create_app(exps, errs, info)
    client = app.test_client()

    h = client.get("/api/health").get_json()
    check("health: lists loaded explainers", h["explainers_loaded"] == ["anomaly", "behavioral", "static"])
    check("health: reports method", "Shapley" in h["method"])

    z = lambda idx: {c: float(v) for c, v in zip(fcols, np.expm1(scaler.mean_ + np.array([idx.get(i, 0.0) for i in range(66)]) * scaler.scale_))}
    events = [{"ts": i, "api": a} for i, a in enumerate(["api.A", "api.B", "api.C", "api.B", "api.C", "api.A"])]
    body = {"static": {"active_features": ["perm_02", "perm_05", "perm_09"]},
            "behavioral": {"events": events},
            "anomaly": {"flow_features": [z({}), z({3: 4.0, 10: 3.0})]},
            "n_perm": 20, "seed": 4}
    r = client.post("/api/explain", json=body)
    j = r.get_json()
    check("explain: HTTP 200 with all three parts", r.status_code == 200 and all(k in j for k in ("static", "behavioral", "anomaly")))
    check("explain: static identifies the planted pair", {t["name"] for t in j["static"]["top_features"][:2]} == {"perm_02", "perm_05"})
    check("explain: behavioral recovers +30 for api.A",
          abs({t["name"]: t["points"] for t in j["behavioral"]["top_apis"]}["api.A"] - 30) < 1e-6)
    check("explain: anomaly picked the odd flow", j["anomaly"]["flow_index"] == 1)
    check("explain: timing for each part reported", set(j["timing_ms"]) == {"static", "behavioral", "anomaly"})
    check("explain: response is valid JSON text", json.loads(r.get_data(as_text=True)) is not None)
    j2 = client.post("/api/explain", json=body).get_json()
    check("explain: same request twice -> identical numbers (fixed seed)",
          j["anomaly"]["top_features"] == j2["anomaly"]["top_features"])

    r = client.post("/api/explain", json={"static": {"active_features": ["perm_02"]}})
    j = r.get_json()
    check("partial request: only the asked parts are returned", "static" in j and "anomaly" not in j and "behavioral" not in j)

    # one failing part must not hide the others
    class Boom:
        def explain(self, *a, **k):
            raise RuntimeError("kaboom")

    app2 = xai_service.create_app(dict(exps, behavioral=Boom()), errs, info)
    j = app2.test_client().post("/api/explain", json=body).get_json()
    check("failure isolation: broken behavioral shows an error", "kaboom" in j["behavioral"]["error"])
    check("failure isolation: static and anomaly still returned", "top_features" in j["static"] and "top_features" in j["anomaly"])

    # partial availability
    only_static = {k: v for k, v in exps.items() if k == "static"}
    app3 = xai_service.create_app(only_static, {"anomaly": "FileNotFoundError: anomaly_ocsvm.pkl", "behavioral": "ImportError"}, {})
    j = app3.test_client().post("/api/explain", json=body).get_json()
    check("unavailable explainer: clear message with the load error", "not available" in j["anomaly"]["error"] and "anomaly_ocsvm.pkl" in j["anomaly"]["error"])
    check("unavailable explainer: available part still works", "top_features" in j["static"])
    hh = app3.test_client().get("/api/health").get_json()
    check("health: shows load errors", "anomaly" in hh["load_errors"])
    empty_app = xai_service.create_app({}, {"static": "x"}, {})
    check("health: no explainers -> status says so", empty_app.test_client().get("/api/health").get_json()["status"] == "no_explainers_loaded")

    # bad requests -> 400
    for label, payload in [
        ("not JSON", None),
        ("JSON list", [1, 2]),
        ("n_perm too large", {"static": {"active_features": []}, "n_perm": 5000}),
        ("n_perm wrong type", {"n_perm": "forty"}),
        ("n_perm bool", {"n_perm": True}),
        ("top_k zero", {"top_k": 0}),
        ("static not an object", {"static": ["a"]}),
        ("active_features not a list", {"static": {"active_features": "perm_02"}}),
        ("flow_features not a list", {"anomaly": {"flow_features": {"a": 1}}}),
    ]:
        if payload is None:
            rr = client.post("/api/explain", data="not json", content_type="text/plain")
        else:
            rr = client.post("/api/explain", json=payload)
        check("bad request -> 400: " + label, rr.status_code == 400 and "error" in rr.get_json())

    # a malformed flow record is a per-part error (the service stays up)
    j = client.post("/api/explain", json={"anomaly": {"flow_features": [{"flow_00": 1.0}]}}).get_json()
    check("incomplete flow record -> error inside the anomaly part", "missing" in j["anomaly"]["error"])
    j = client.post("/api/explain", json={"static": {"active_features": []}, "anomaly": {"flow_features": []}}).get_json()
    check("empty inputs handled without error", j["static"]["n_features_used"] == 0 and j["anomaly"]["score"] is None)

    check("GET on /api/explain is refused", client.get("/api/explain").status_code == 405)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

# ============================================================== PART B ======
print("\n== PART B: live cross-checks against Modules 2, 3, 1 (skipped if not running) ==")
models_dir = os.path.join(HERE, "models")
if "--models" in sys.argv:
    models_dir = os.path.abspath(sys.argv[sys.argv.index("--models") + 1])

try:
    import requests
except ImportError:
    requests = None
    print("skipped  (the 'requests' package is not installed)")

MISMATCH = 0


def alive(port):
    try:
        return requests.get("http://localhost:%d/api/health" % port, timeout=3).status_code == 200
    except Exception:  # noqa: BLE001
        return False


if requests is not None:
    exps, errs, _ = xai_service.build_explainers(models_dir)
    print("real explainers loaded here:", sorted(exps) or "none", ("| errors: %s" % errs) if errs else "")

    # ---- static vs Module 2
    if "static" in exps and alive(5000):
        ex = exps["static"]
        import random
        random.seed(0)
        for trial in range(3):
            feats = random.sample(ex.columns, 8 + trial * 6)
            mine = ex.explain(feats, n_perm=10)["score"]
            theirs = requests.post("http://localhost:5000/api/analyze/static", json={"active_features": feats}, timeout=60).json()["static_score"]
            ok = abs(mine - theirs) <= 0.51
            MISMATCH += (not ok)
            print("%s  static trial %d: explainer %.2f vs Module 2 %s" % ("PASS" if ok else "MISMATCH", trial + 1, mine, theirs))
    else:
        print("skipped  static (explainer not loaded or Module 2 on :5000 is not running)")

    # ---- anomaly vs Module 3
    if "anomaly" in exps and alive(5001):
        ex = exps["anomaly"]
        sc = ex.scaler

        def flow(z):
            raw = np.expm1(sc.mean_ + np.asarray(z) * sc.scale_)
            return {c: float(raw[i]) for i, c in enumerate(ex.columns)}

        rs = np.random.default_rng(2)
        for label, z in [("average flow", np.zeros(len(ex.columns))),
                         ("mildly unusual flow", np.clip(rs.normal(0, 1.2, len(ex.columns)), -3, 3)),
                         ("unusual flow", np.clip(rs.normal(0, 3.0, len(ex.columns)), -6, 6))]:
            fl = [flow(z)]
            mine = float(ex.score_flows(fl).max())
            theirs = requests.post("http://localhost:5001/api/analyze/flow/features", json={"flows": fl}, timeout=60).json().get("anomaly_score")
            ok = theirs is not None and abs(mine - theirs) <= 0.1
            MISMATCH += (not ok)
            print("%s  anomaly (%s): explainer %.2f vs Module 3 %s%s" % (
                "PASS" if ok else "MISMATCH", label, mine, theirs,
                "" if ok else "   <- Module 3 still has the old port handling (apply the log_cols fix and restart it)"))
    else:
        print("skipped  anomaly (explainer not loaded or Module 3 on :5001 is not running)")

    # ---- behavioral vs Module 1
    if "behavioral" in exps and alive(5003):
        ex = exps["behavioral"]
        vocab = sorted(ex.vocab)
        import random
        random.seed(1)
        for trial in range(3):
            evs = [{"ts": float(i), "api": random.choice(vocab)} for i in range(20 + 10 * trial)]
            mine = ex.explain(evs, n_perm=5)["score"]
            theirs = requests.post("http://localhost:5003/api/analyze/behavior", json={"events": evs}, timeout=60).json().get("behavioral_score")
            ok = mine is not None and theirs is not None and abs(mine - theirs) <= 0.06
            MISMATCH += (not ok)
            print("%s  behavioral trial %d: explainer %s vs Module 1 %s" % ("PASS" if ok else "MISMATCH", trial + 1, mine, theirs))
    else:
        print("skipped  behavioral (explainer not loaded or Module 1 on :5003 is not running)")

print("\nPART A: %d of %d passed. PART B mismatches: %d" % (sum(RESULTS), len(RESULTS), MISMATCH))
sys.exit(0 if (all(RESULTS) and MISMATCH == 0) else 1)