"""
xai_service.py - Module 4 (Explainable AI) Flask service, port 5004.

    GET  /api/health    which explainers loaded, and why any did not
    POST /api/explain   body (every part optional):
        {"static":     {"active_features": [...]},
         "behavioral": {"events": [{"ts":..., "api":...}, ...]},
         "anomaly":    {"flow_features": [{66 schema columns}, ...]},
         "n_perm": 40, "seed": 0, "top_k": 10}
      -> {"static": {...} | {"error": "..."}, "behavioral": ..., "anomaly": ...,
          "method": "...", "timing_ms": {...}}

A failing part never hides the others. Only a bad request (not JSON, wrong
types, unknown n_perm...) returns HTTP 400.

Folder layout (models\\ is next to this file):
    models\\permission_risk_rf.pkl, feature_columns.json            (Module 2)
    models\\anomaly_ocsvm.pkl, anomaly_scaler.pkl, anomaly_feature_columns.json   (Module 3)
    models\\behavior_lstm.pt, behavior_meta.json + behavior_model.py, behavior_core.py   (Module 1)
"""
from __future__ import annotations

import os
import sys
import time
import traceback

from flask import Flask, jsonify, request

try:
    from flask_cors import CORS
except ImportError:  # CORS is only needed if the browser calls this service directly
    CORS = None

import xai_core

PORT = 5004
HERE = os.path.dirname(os.path.abspath(__file__))
MAX_N_PERM = 200
MAX_TOP_K = 50


# ----------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------
def build_explainers(models_dir=None):
    """Load every explainer whose files exist. Returns (explainers, errors, info).
    A part that cannot load is recorded in errors and left out; the others still work."""
    models_dir = models_dir or os.path.join(HERE, "models")
    explainers, errors, info = {}, {}, {}

    try:
        import joblib
        rf = joblib.load(os.path.join(models_dir, "permission_risk_rf.pkl"))
        cols, cats = xai_core.load_feature_info(os.path.join(models_dir, "feature_columns.json"))
        explainers["static"] = xai_core.StaticExplainer(rf, cols, cats)
        info["static"] = {"n_features": len(cols), "n_categories": len(set(cats.values()))}
    except Exception as e:  # noqa: BLE001 - the message is shown to the user
        errors["static"] = "%s: %s" % (type(e).__name__, e)

    try:
        import json
        import joblib
        oc = joblib.load(os.path.join(models_dir, "anomaly_ocsvm.pkl"))
        sc = joblib.load(os.path.join(models_dir, "anomaly_scaler.pkl"))
        with open(os.path.join(models_dir, "anomaly_feature_columns.json"), "r", encoding="utf-8-sig") as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            raw = next((raw[k] for k in ("feature_columns", "columns", "features") if k in raw), None)
        if not (isinstance(raw, list) and raw and all(isinstance(c, str) for c in raw)):
            raise ValueError("anomaly_feature_columns.json does not hold a list of column names")
        explainers["anomaly"] = xai_core.AnomalyExplainer(oc, sc, raw)
        info["anomaly"] = {"n_features": len(raw)}
    except Exception as e:  # noqa: BLE001
        errors["anomaly"] = "%s: %s" % (type(e).__name__, e)

    try:
        import lstm_scorer  # written once Module 1's files are available
        explainers["behavioral"] = lstm_scorer.build_behavioral_explainer(models_dir)
        info["behavioral"] = {"loaded": True}
    except Exception as e:  # noqa: BLE001
        errors["behavioral"] = "%s: %s" % (type(e).__name__, e)

    return explainers, errors, info


# ----------------------------------------------------------------------------
# the app
# ----------------------------------------------------------------------------
def create_app(explainers, errors=None, info=None):
    """App factory (so tests can pass stand-in explainers)."""
    app = Flask(__name__)
    if CORS is not None:
        CORS(app)
    errors = dict(errors or {})
    info = dict(info or {})
    app.json.sort_keys = False

    def bad(msg, code=400):
        return jsonify({"error": msg}), code

    @app.get("/api/health")
    def health():
        loaded = sorted(explainers.keys())
        return jsonify({
            "status": "ok" if loaded else "no_explainers_loaded",
            "module": "Module 4 - Explainable AI",
            "port": PORT,
            "method": xai_core.METHOD_TEXT,
            "explainers_loaded": loaded,
            "load_errors": errors,
            "info": info,
        })

    def int_field(body, key, default, lo, hi):
        v = body.get(key, default)
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError("%s must be an integer" % key)
        if not lo <= v <= hi:
            raise ValueError("%s must be between %d and %d" % (key, lo, hi))
        return v

    @app.post("/api/explain")
    def explain():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return bad("Request body must be a JSON object.")
        try:
            n_perm = int_field(body, "n_perm", 40, 2, MAX_N_PERM)
            seed = int_field(body, "seed", 0, 0, 2 ** 31 - 1)
            top_k = int_field(body, "top_k", 10, 1, MAX_TOP_K)
        except ValueError as e:
            return bad(str(e))

        parts = {
            "static": ("static", "active_features", list),
            "behavioral": ("behavioral", "events", list),
            "anomaly": ("anomaly", "flow_features", list),
        }
        # validate shapes first, so a malformed request is a clean 400
        for part, (_, field, typ) in parts.items():
            if part in body and body[part] is not None:
                sub = body[part]
                if not isinstance(sub, dict) or not isinstance(sub.get(field), typ):
                    return bad("'%s' must be an object with a list '%s'." % (part, field))

        out, timing = {}, {}
        for part, (key, field, _) in parts.items():
            sub = body.get(part)
            if sub is None:
                continue
            if key not in explainers:
                why = errors.get(key, "this explainer is not loaded")
                out[part] = {"error": "Explainer not available: %s" % why}
                continue
            t0 = time.time()
            try:
                kwargs = {"n_perm": n_perm, "seed": seed, "top_k": top_k}
                out[part] = explainers[key].explain(sub[field], **kwargs)
            except Exception as e:  # noqa: BLE001 - one failure must not hide the others
                traceback.print_exc(file=sys.stderr)
                out[part] = {"error": "%s: %s" % (type(e).__name__, e)}
            timing[part] = int((time.time() - t0) * 1000)

        out["method"] = xai_core.METHOD_TEXT
        out["timing_ms"] = timing
        return jsonify(xai_core.to_plain(out))

    return app


def main():
    explainers, errors, info = build_explainers()
    print("Module 4 XAI service")
    for k in sorted(explainers):
        print("  loaded : %s" % k)
    for k, v in errors.items():
        print("  FAILED : %s -> %s" % (k, v))
    if not explainers:
        print("  WARNING: no explainer loaded; /api/explain will return errors for every part.")
    app = create_app(explainers, errors, info)
    app.run(host="0.0.0.0", port=PORT, debug=False, threaded=True)


if __name__ == "__main__":
    main()