"""
MPRSS Dataset Integrator - Clean and merge raw CICFlowMeter CSV datasets without
per-file [0, 1] normalization, converting microsecond time columns to seconds
to match live cicflowmeter extraction.
"""

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

from data_loader import AndroidMalwareDataLoader
from feature_extractor import MPRSSFeatureExtractor


# Canonical 67 flow features (66 cicflowmeter-mapped features + protocol)
CANONICAL_FLOW_FEATURES = [
    "bwd packet length mean", "bwd iat mean", "min packet length", "psh flag count",
    "bwd packet length max", "act_data_pkt_fwd", "bwd iat min", "active std",
    "avg bwd segment size", "fwd packet length mean", "total fwd packets",
    "total backward packets", "flow packets/s", "down/up ratio", "ack flag count",
    "flow duration", "protocol", "flow iat max", "fwd packet length std",
    "idle max", "urg flag count", "max packet length", "idle mean",
    "avg fwd segment size", "fwd packet length max", "idle min", "fwd iat mean",
    "total length of bwd packets", "flow iat min", "init_win_bytes_backward",
    "syn flag count", "init_win_bytes_forward", "fwd psh flags",
    "total length of fwd packets", "fwd iat max", "subflow bwd bytes",
    "subflow fwd packets", "source port", "flow bytes/s", "bwd iat max",
    "fwd iat std", "min_seg_size_forward", "fin flag count", "active mean",
    "fwd packets/s", "packet length mean", "subflow bwd packets", "active max",
    "idle std", "fwd packet length min", "flow iat mean", "flow iat std",
    "bwd packet length min", "destination port", "bwd iat total", "fwd iat total",
    "packet length std", "active min", "packet length variance",
    "average packet size", "fwd iat min", "bwd packet length std", "bwd packets/s",
    "bwd header length", "fwd header length", "subflow fwd bytes", "bwd iat std",
]

# CICFlowMeter Java CSVs store durations/IAT/active/idle in microseconds;
# Python cicflowmeter emits seconds.
TIME_COLUMNS_SECONDS = [
    c for c in CANONICAL_FLOW_FEATURES
    if any(k in c for k in ("duration", "iat", "active ", "idle "))
]


class MPRSSDatasetIntegrator:
    """Clean, align, and merge raw Android malware flow CSV datasets."""

    def __init__(self):
        self.loader = AndroidMalwareDataLoader()
        self.extractor = MPRSSFeatureExtractor()
        self.combined_X = None
        self.combined_y = None

    @staticmethod
    def _parse_binary_label(series):
        """Map raw string/numeric labels to 0 (benign) or 1 (malware)."""
        benign_tokens = {"benign", "benign_systemapp", "0", "false", "normal", "safe"}
        return series.apply(
            lambda x: 0 if str(x).strip().lower() in benign_tokens else 1
        ).astype(int)

    @staticmethod
    def _clean_flow_dataframe(df, feature_cols, y):
        """Coerce numerics, drop malformed/shifted rows, and convert us -> s."""
        work = df[feature_cols].copy()
        for col in feature_cols:
            work[col] = pd.to_numeric(work[col], errors="coerce")

        work["__label__"] = y.values
        work = work.replace([np.inf, -np.inf], np.nan).dropna()

        # Filter corrupted/shifted CSV rows (negative durations, invalid ports/protocols)
        valid_mask = (
            (work["flow duration"] >= 0)
            & (work["source port"].between(0, 65535))
            & (work["destination port"].between(0, 65535))
            & (work["protocol"].isin([0, 6, 17]))
        )
        dropped_bad = int((~valid_mask).sum())
        work = work[valid_mask].copy()

        # Convert microsecond time features to seconds if still in microsecond scale
        # (raw CIC-AndMal2017 / Android_Malware flows reach up to 1.2e8 us = 120s).
        if len(work) > 0 and work["flow duration"].quantile(0.95) > 1000:
            for col in TIME_COLUMNS_SECONDS:
                work[col] = work[col] / 1e6

        y_clean = work.pop("__label__").astype(int).reset_index(drop=True)
        work = work.reset_index(drop=True)
        return work, y_clean, dropped_bad

    def load_and_preprocess_dataset(self, filepath, **kwargs):
        """Load and clean a single raw flow CSV dataset in physical units."""
        print(f"\n{'='*50}")
        print(f"Loading dataset: {filepath}")
        print(f"{'='*50}")

        df, label_col = self.loader.load_csv_dataset(filepath, **kwargs)
        if df is None:
            return None, None

        if "labeled" in df.columns:
            y_raw = df["labeled"].astype(int)
        elif label_col in df.columns:
            y_raw = self._parse_binary_label(df[label_col])
        else:
            print(f"Label column not found in {filepath}")
            return None, None

        missing_cols = [c for c in CANONICAL_FLOW_FEATURES if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing expected flow columns in {filepath}: {missing_cols}")

        X, y, dropped_bad = self._clean_flow_dataframe(df, CANONICAL_FLOW_FEATURES, y_raw)
        print(f"Cleaned shape:   {X.shape} (dropped {dropped_bad} malformed/NaN rows)")
        print(f"Malware samples: {int(y.sum())}")
        print(f"Benign samples:  {int(len(y) - y.sum())}")
        return X, y

    def integrate_datasets(self, dataset_configs, drop_duplicates=True):
        """Clean and merge multiple raw flow CSV datasets into unified raw-unit (seconds) format."""
        all_features = []
        all_labels = []

        for config in dataset_configs:
            X, y = self.load_and_preprocess_dataset(
                config["path"], **config.get("kwargs", {})
            )
            if X is not None and y is not None:
                weight = config.get("weight", 1.0)
                if weight > 1:
                    n_copies = int(weight)
                    X = pd.concat([X] * n_copies, ignore_index=True)
                    y = pd.concat([y] * n_copies, ignore_index=True)
                all_features.append(X)
                all_labels.append(y)

        if not all_features:
            print("No datasets loaded successfully!")
            return None, None

        self.combined_X = pd.concat(all_features, ignore_index=True)
        self.combined_y = pd.concat(all_labels, ignore_index=True)

        if drop_duplicates:
            merged = self.combined_X.copy()
            merged["__label__"] = self.combined_y.values
            before = len(merged)
            merged = merged.drop_duplicates().reset_index(drop=True)
            print(f"\nDeduplicated merged dataset: {before} -> {len(merged)} rows")
            self.combined_y = merged.pop("__label__").astype(int)
            self.combined_X = merged

        total = len(self.combined_y)
        mal = int(self.combined_y.sum())
        print(f"\n{'='*50}")
        print("Combined Dataset Statistics (Raw Units, Time in Seconds)")
        print(f"{'='*50}")
        print(f"Total samples:   {total}")
        print(f"Total features:  {self.combined_X.shape[1]}")
        print(f"Malware samples: {mal} ({mal / total * 100:.1f}%)")
        print(f"Benign samples:  {total - mal} ({(total - mal) / total * 100:.1f}%)")
        return self.combined_X, self.combined_y

    def save_merged_dataset(self, output_path):
        """Save the merged dataset (features + label column) to a CSV file."""
        if self.combined_X is None or self.combined_y is None:
            print("No merged dataset found. Run integrate_datasets() first.")
            return None

        out_dir = os.path.dirname(output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        merged_df = self.combined_X.copy()
        merged_df["label"] = self.combined_y.values
        merged_df.to_csv(output_path, index=False)

        print(f"\nMerged dataset saved to: {os.path.abspath(output_path)}")
        print(f"   Rows   : {merged_df.shape[0]}")
        print(f"   Columns: {merged_df.shape[1]}  (features + label)")
        return merged_df

    def save_integration_report(self, output_path="logs/integration_report.json"):
        """Save a JSON summary report of the merged dataset."""
        if self.combined_X is None or self.combined_y is None:
            print("No merged dataset found. Run integrate_datasets() first.")
            return

        out_dir = os.path.dirname(output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        total = len(self.combined_y)
        mal = int(self.combined_y.sum())
        report = {
            "integration_date": datetime.now().isoformat(),
            "units": "raw CICFlowMeter units; time columns converted microseconds -> seconds",
            "total_samples": total,
            "total_features": self.combined_X.shape[1],
            "malware_count": mal,
            "benign_count": total - mal,
            "malware_pct": round(mal / total * 100, 2),
            "feature_names": list(self.combined_X.columns),
        }

        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Integration report saved to {output_path}")


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_dir = os.path.abspath(os.path.join(base_dir, "..", "dataset", "rawdata"))
    configs = [
        {"path": os.path.join(raw_dir, "Android_Malware.csv"), "weight": 1.0},
        {"path": os.path.join(raw_dir, "CIC-AndMal2017_preprocess.csv"), "weight": 1.0},
    ]
    integrator = MPRSSDatasetIntegrator()
    X, y = integrator.integrate_datasets(configs)
    if X is not None:
        integrator.save_merged_dataset(os.path.join(base_dir, "datasets", "merged_dataset.csv"))
        integrator.save_integration_report(os.path.join(base_dir, "logs", "integration_report.json"))
