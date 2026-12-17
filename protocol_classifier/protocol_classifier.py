#!/usr/bin/env python3
"""
Network Protocol Classification Using Machine Learning
------------------------------------------------------
Classifies network flows (HTTP, HTTPS, DNS, SSH, FTP, SMTP, ...) from
flow-level statistical features using Random Forest, Gradient Boosting
and Logistic Regression, then saves the best model.

Usage:
    python protocol_classifier.py                      # synthetic data demo
    python protocol_classifier.py --data flows.csv     # your own CSV
    python protocol_classifier.py --no-port            # ignore port number
    python protocol_classifier.py --predict-demo       # classify sample flows

Your CSV needs a 'protocol' label column and numeric feature columns
(see FEATURES below). Extra columns are ignored; missing ones raise an error.
"""
import argparse
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "dst_port", "duration", "fwd_packets", "bwd_packets",
    "fwd_bytes", "bwd_bytes", "mean_pkt_size", "std_pkt_size",
    "mean_iat", "syn_count", "psh_count",
]

# name: (port, duration, fwd_pk, bwd_pk, mean_pkt, std_pkt, iat, psh_ratio, udp?)
PROFILES = {
    "HTTP":  dict(port=80,   dur=(0.5, 0.8),  fwd=(15, 0.6), bwd=(40, 0.7), pkt=(700, 0.5), std=(500, 0.4), iat=(0.02, 0.8)),
    "HTTPS": dict(port=443,  dur=(1.0, 0.9),  fwd=(30, 0.7), bwd=(60, 0.8), pkt=(900, 0.5), std=(550, 0.4), iat=(0.03, 0.8)),
    "DNS":   dict(port=53,   dur=(0.03, 0.6), fwd=(1.5, 0.3), bwd=(1.5, 0.3), pkt=(110, 0.3), std=(40, 0.5), iat=(0.01, 0.5)),
    "SSH":   dict(port=22,   dur=(20, 1.0),   fwd=(200, 0.8), bwd=(220, 0.8), pkt=(150, 0.5), std=(120, 0.5), iat=(0.1, 1.0)),
    "FTP":   dict(port=21,   dur=(6, 0.8),    fwd=(25, 0.6), bwd=(30, 0.6), pkt=(120, 0.5), std=(90, 0.5), iat=(0.2, 0.8)),
    "SMTP":  dict(port=25,   dur=(3, 0.7),    fwd=(20, 0.5), bwd=(14, 0.5), pkt=(260, 0.5), std=(200, 0.5), iat=(0.08, 0.7)),
    "NTP":   dict(port=123,  dur=(0.02, 0.4), fwd=(1.2, 0.2), bwd=(1.2, 0.2), pkt=(90, 0.05), std=(5, 0.5), iat=(0.01, 0.4)),
    "IMAP":  dict(port=143,  dur=(30, 1.0),   fwd=(40, 0.7), bwd=(60, 0.7), pkt=(350, 0.6), std=(300, 0.5), iat=(0.5, 1.0)),
}
UDP = {"DNS", "NTP"}
# Fraction of flows that use a non-standard port (makes the task realistic)
NONSTANDARD_PORT_RATE = 0.25


def lognormal(rng, median, sigma, n):
    return rng.lognormal(np.log(median), sigma, n)


def generate_synthetic(n_per_class=1500, seed=42):
    rng = np.random.default_rng(seed)
    frames = []
    for proto, p in PROFILES.items():
        n = n_per_class
        fwd = np.maximum(1, np.round(lognormal(rng, *p["fwd"], n)))
        bwd = np.maximum(1, np.round(lognormal(rng, *p["bwd"], n)))
        mean_pkt = np.clip(lognormal(rng, *p["pkt"], n), 40, 1500)
        std_pkt = lognormal(rng, *p["std"], n)
        port = np.full(n, p["port"])
        odd = rng.random(n) < NONSTANDARD_PORT_RATE
        port[odd] = rng.integers(1024, 65535, odd.sum())
        is_tcp = proto not in UDP
        frames.append(pd.DataFrame({
            "dst_port": port,
            "duration": lognormal(rng, *p["dur"], n),
            "fwd_packets": fwd,
            "bwd_packets": bwd,
            "fwd_bytes": fwd * mean_pkt * rng.uniform(0.3, 0.9, n),
            "bwd_bytes": bwd * mean_pkt * rng.uniform(0.5, 1.2, n),
            "mean_pkt_size": mean_pkt,
            "std_pkt_size": std_pkt,
            "mean_iat": lognormal(rng, *p["iat"], n),
            "syn_count": (rng.integers(1, 3, n) if is_tcp else np.zeros(n)),
            "psh_count": (np.round(fwd * rng.uniform(0.1, 0.6, n)) if is_tcp else np.zeros(n)),
            "protocol": proto,
        }))
    return pd.concat(frames, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)


def load_data(path):
    if path is None:
        print("[*] No --data given: generating synthetic flow dataset")
        return generate_synthetic()
    df = pd.read_csv(path)
    missing = [c for c in FEATURES + ["protocol"] if c not in df.columns]
    if missing:
        raise SystemExit(f"CSV is missing required columns: {missing}")
    return df.dropna(subset=FEATURES + ["protocol"])


def build_models(seed):
    return {
        "RandomForest": Pipeline([("clf", RandomForestClassifier(
            n_estimators=200, n_jobs=-1, random_state=seed))]),
        "GradientBoosting": Pipeline([("clf", GradientBoostingClassifier(random_state=seed))]),
        "LogisticRegression": Pipeline([("scale", StandardScaler()),
                                        ("clf", LogisticRegression(max_iter=2000))]),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="CSV with FEATURES + 'protocol' columns")
    ap.add_argument("--no-port", action="store_true", help="drop dst_port feature")
    ap.add_argument("--out", default="output", help="output directory")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--predict-demo", action="store_true", help="classify a few sample flows")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    df = load_data(args.data)
    feats = [f for f in FEATURES if not (args.no_port and f == "dst_port")]
    X, y = df[feats], df["protocol"]
    print(f"[*] {len(df)} flows, {y.nunique()} protocols, {len(feats)} features")
    print(y.value_counts().to_string(), "\n")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=args.seed)

    results, fitted = {}, {}
    for name, model in build_models(args.seed).items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        results[name] = (accuracy_score(y_te, pred), f1_score(y_te, pred, average="macro"))
        fitted[name] = (model, pred)
        print(f"{name:20s} accuracy={results[name][0]:.4f}  macro-F1={results[name][1]:.4f}")

    best = max(results, key=lambda k: results[k][1])
    model, pred = fitted[best]
    print(f"\n[*] Best model: {best}\n")
    print(classification_report(y_te, pred, digits=3))

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(y_te, pred, ax=ax, xticks_rotation=45, cmap="Blues")
    ax.set_title(f"Confusion Matrix - {best}")
    fig.tight_layout()
    cm_path = os.path.join(args.out, "confusion_matrix.png")
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)

    # Feature importance (tree models)
    clf = model.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        imp = pd.Series(clf.feature_importances_, index=feats).sort_values()
        fig, ax = plt.subplots(figsize=(7, 5))
        imp.plot.barh(ax=ax, color="#3b7dd8")
        ax.set_title(f"Feature Importance - {best}")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "feature_importance.png"), dpi=150)
        plt.close(fig)

    model_path = os.path.join(args.out, "protocol_model.joblib")
    joblib.dump({"model": model, "features": feats}, model_path)
    df.head(1000).to_csv(os.path.join(args.out, "sample_flows.csv"), index=False)
    print(f"[*] Saved model -> {model_path}")
    print(f"[*] Saved plots -> {args.out}/")

    if args.predict_demo:
        demo = df.groupby("protocol").head(1)[feats]
        truth = df.loc[demo.index, "protocol"].values
        out = model.predict(demo)
        print("\nSample predictions:")
        for t, p in zip(truth, out):
            print(f"  actual={t:6s} predicted={p:6s} {'OK' if t == p else 'MISS'}")


if __name__ == "__main__":
    main()
