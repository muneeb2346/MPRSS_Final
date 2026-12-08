"""
check_training_scale.py - were Module 3's TRAINING features in raw units, or squeezed into 0-1?

Reads the files Module 3 already saved (nothing is retrained, nothing is changed):
    models\\anomaly_scaler.pkl            (StandardScaler fitted on log1p(training features))
    models\\anomaly_feature_columns.json

Why it matters: the scaler remembers the mean and spread of every feature in the TRAINING data.
From that we can read back what the training values looked like. If most features only ever
reached values around 0-1, the training data was normalised (min-max scaled) before training, and a
real flow in raw units (packet length 54, duration in seconds, bytes/s ...) is hundreds of standard
deviations away, so the One-Class SVM returns its floor score for every real capture.

Run from the Module 4 folder (it has a copy of the models):   python check_training_scale.py
Optional:  python check_training_scale.py <models_folder>
"""
import json
import os
import sys

import joblib
import numpy as np

folder = sys.argv[1] if len(sys.argv) > 1 else "models"
scaler = joblib.load(os.path.join(folder, "anomaly_scaler.pkl"))
with open(os.path.join(folder, "anomaly_feature_columns.json"), encoding="utf-8-sig") as f:
    meta = json.load(f)
cols = meta["feature_columns"] if isinstance(meta, dict) else meta

mean, scale = np.asarray(scaler.mean_), np.asarray(scaler.scale_)
typical = np.expm1(mean)                    # what a typical training value was (back in original units)
high = np.expm1(mean + 3.0 * scale)         # roughly the top of the training range (mean + 3 sd in log space)

# a feature "stayed within 0-1" if even its high end is below 2 in original units
small = high < 2.0
n_small = int(small.sum())
is_port = np.array([("port" in c.lower()) for c in cols])

print("Module 3 training-data check (%d features)\n" % len(cols))
print("%-34s %14s %16s %s" % ("feature", "typical value", "high end (3 sd)", ""))
order = np.argsort(high)
for i in list(order[:12]) + [-1] + list(order[-6:]):
    if i == -1:
        print("   ...")
        continue
    print("%-34s %14.4g %16.4g %s" % (cols[i][:34], typical[i], high[i], "<- within 0-1" if small[i] else ""))

print("\n%d of %d features never went above ~2 in the training data (ports excluded: %d)." % (
    n_small, len(cols), int((small & ~is_port).sum())))

# worked example with a plausible RAW live value (an illustration, not a measurement)
for name, live in (("min packet length", 54.0),):
    if name in cols:
        i = cols.index(name)
        z = (np.log1p(live) - mean[i]) / scale[i]
        print("\nExample: a live '%s' of %g is %.0f standard deviations from its training mean." % (name, live, z))

share = n_small / len(cols)
print("\nVERDICT: ", end="")
if share >= 0.5:
    print("the TRAINING data looks NORMALISED to roughly 0-1 for most features (%.0f%%)." % (100 * share))
    print("         Live flows in raw units cannot match it: every real capture will sit at the model's floor.")
    print("         Fixing the port line is not enough; the training and live data must use the same units.")
elif share >= 0.2:
    print("MIXED: some features look normalised (%.0f%%), others raw. Send me this output." % (100 * share))
else:
    print("the training features look like RAW units (only %.0f%% stayed within 0-1)." % (100 * share))
    print("         Then unit mismatch is not the cause; the live flows are simply unlike the training flows.")