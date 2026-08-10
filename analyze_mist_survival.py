#!/usr/bin/env python3
"""MIST survival validation and risk stratification analysis.

This script uses patient-level `split_train_test_*_results.pkl` files from
`eval_compayl`. For each external cohort it:
  1. collects all five fold predictions,
  2. averages risk per patient across folds,
  3. computes patient-level C-index with a bootstrap 95% CI,
  4. splits patients at median averaged risk,
  5. runs Kaplan-Meier/log-rank high-vs-low risk analysis,
  6. saves summary CSVs and KM plots.

It is intentionally MIST-only. Paired MIST-vs-baseline tests should be run after all
baseline seeds/folds are complete.
"""

from __future__ import annotations

import argparse
import glob
import os
import pickle
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from sksurv.metrics import concordance_index_censored


@dataclass(frozen=True)
class CohortResult:
    cancer: str
    cohort: str
    path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze seed-0 MIST survival outputs.")
    parser.add_argument("--eval-dir", default="eval_compayl", help="Root eval directory.")
    parser.add_argument("--seed", default="s0", help="Seed directory to analyze, e.g. s0.")
    parser.add_argument("--out-dir", default="analysis_mist", help="Output directory.")
    parser.add_argument("--n-bootstrap", type=int, default=2000, help="Bootstrap resamples for C-index CI.")
    parser.add_argument("--random-state", type=int, default=17, help="Bootstrap RNG seed.")
    return parser.parse_args()


def discover(eval_dir: str, seed: str) -> list[CohortResult]:
    pattern = os.path.join(eval_dir, "*", "ctx4_wsic", seed, "*", "**", "summary.csv")
    out = []
    for summary in sorted(glob.glob(pattern, recursive=True)):
        parts = Path(summary).parts
        root_idx = parts.index(eval_dir)
        cancer = parts[root_idx + 1]
        cohort = parts[root_idx + 4]
        out.append(CohortResult(cancer=cancer, cohort=cohort, path=Path(summary).parent))
    return out


def load_fold_predictions(run_dir: Path) -> pd.DataFrame:
    frames = []
    for pkl_path in sorted(run_dir.glob("split_train_test_*_results.pkl")):
        fold = int(pkl_path.stem.split("_")[-2]) if pkl_path.stem.endswith("results") else len(frames)
        with open(pkl_path, "rb") as f:
            d = pickle.load(f)
        frame = pd.DataFrame({
            "subject_id": np.asarray(d["subject_id"]).astype(str),
            "risk": np.asarray(d["risk"], dtype=float),
            "time": np.asarray(d["survival"], dtype=float),
            "censorship": np.asarray(d["censorship"], dtype=float),
        })
        frame["event"] = (1 - frame["censorship"]).astype(bool)
        frame["fold"] = fold
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No split_train_test_*_results.pkl files in {run_dir}")
    return pd.concat(frames, ignore_index=True)


def aggregate_patients(df: pd.DataFrame) -> pd.DataFrame:
    # External test patients are repeated across folds with different trained models.
    # Average risk across folds; time/censoring are invariant and checked by first().
    grouped = df.groupby("subject_id", as_index=False).agg(
        risk=("risk", "mean"),
        risk_std=("risk", "std"),
        time=("time", "first"),
        censorship=("censorship", "first"),
        event=("event", "first"),
        n_folds=("fold", "nunique"),
    )
    return grouped


def cindex(events: np.ndarray, times: np.ndarray, risks: np.ndarray) -> float:
    return float(concordance_index_censored(events.astype(bool), times.astype(float), risks.astype(float))[0])


def bootstrap_cindex(df: pd.DataFrame, n_bootstrap: int, rng: np.random.Generator) -> tuple[float, float, float]:
    base = cindex(df["event"].to_numpy(), df["time"].to_numpy(), df["risk"].to_numpy())
    vals = []
    n = len(df)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        boot = df.iloc[idx]
        # Need at least one event and one censoring/comparable structure; skip invalid resamples.
        try:
            vals.append(cindex(boot["event"].to_numpy(), boot["time"].to_numpy(), boot["risk"].to_numpy()))
        except Exception:
            continue
    if vals:
        lo, hi = np.percentile(vals, [2.5, 97.5])
    else:
        lo, hi = np.nan, np.nan
    return base, float(lo), float(hi)


def km_logrank(df: pd.DataFrame) -> dict:
    med = float(df["risk"].median())
    high = df["risk"] >= med
    low = ~high
    res = logrank_test(
        df.loc[high, "time"], df.loc[low, "time"],
        event_observed_A=df.loc[high, "event"],
        event_observed_B=df.loc[low, "event"],
    )
    return {
        "risk_median": med,
        "n_high": int(high.sum()),
        "n_low": int(low.sum()),
        "events_high": int(df.loc[high, "event"].sum()),
        "events_low": int(df.loc[low, "event"].sum()),
        "logrank_chi2": float(res.test_statistic),
        "logrank_p": float(res.p_value),
    }


def plot_km(df: pd.DataFrame, out_path: Path) -> None:
    med = df["risk"].median()
    df = df.copy()
    df["risk_group"] = np.where(df["risk"] >= med, "High risk", "Low risk")
    fig, ax = plt.subplots(figsize=(4.2, 3.2), dpi=180)
    colors = {"High risk": "#b23a48", "Low risk": "#2f6f9f"}
    for group in ["Low risk", "High risk"]:
        sub = df[df["risk_group"] == group]
        kmf = KaplanMeierFitter()
        kmf.fit(sub["time"], event_observed=sub["event"], label=f"{group} (n={len(sub)})")
        kmf.plot_survival_function(ax=ax, ci_show=False, color=colors[group], linewidth=2)
    lr = km_logrank(df)
    ax.set_xlabel("Survival time (months)")
    ax.set_ylabel("Survival probability")
    ax.text(0.02, 0.05, f"log-rank p={lr['logrank_p']:.3g}", transform=ax.transAxes, fontsize=8)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    plot_dir = out_dir / "km_plots"
    table_dir = out_dir / "tables"
    plot_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.random_state)

    summaries = []
    for cohort in discover(args.eval_dir, args.seed):
        fold_df = load_fold_predictions(cohort.path)
        patient_df = aggregate_patients(fold_df)
        patient_df.insert(0, "cohort", cohort.cohort)
        patient_df.insert(0, "cancer", cohort.cancer)
        patient_csv = table_dir / f"{cohort.cancer}_{cohort.cohort}_patient_risk.csv"
        patient_df.to_csv(patient_csv, index=False)

        c, lo, hi = bootstrap_cindex(patient_df, args.n_bootstrap, rng)
        km = km_logrank(patient_df)
        summary = {
            "cancer": cohort.cancer,
            "cohort": cohort.cohort,
            "n_patients": len(patient_df),
            "n_events": int(patient_df["event"].sum()),
            "cindex_patient_avg_risk": c,
            "cindex_boot_lo": lo,
            "cindex_boot_hi": hi,
            **km,
            "patient_csv": str(patient_csv),
            "km_plot": str(plot_dir / f"km_{cohort.cancer}_{cohort.cohort}.pdf"),
        }
        summaries.append(summary)
        plot_km(patient_df, Path(summary["km_plot"]))

    summary_df = pd.DataFrame(summaries).sort_values(["cancer", "cohort"])
    summary_path = table_dir / "mist_survival_stats.csv"
    summary_df.to_csv(summary_path, index=False)

    latex_cols = ["cancer", "cohort", "n_patients", "n_events", "cindex_patient_avg_risk", "cindex_boot_lo", "cindex_boot_hi", "logrank_p"]
    latex_df = summary_df[latex_cols].copy()
    for col in ["cindex_patient_avg_risk", "cindex_boot_lo", "cindex_boot_hi", "logrank_p"]:
        latex_df[col] = latex_df[col].map(lambda x: f"{x:.4f}" if np.isfinite(x) else "--")
    latex_df.to_latex(table_dir / "mist_survival_stats.tex", index=False, escape=False)

    print(f"Wrote {summary_path}")
    print(summary_df[["cancer", "cohort", "n_patients", "n_events", "cindex_patient_avg_risk", "cindex_boot_lo", "cindex_boot_hi", "logrank_p"]].to_string(index=False))


if __name__ == "__main__":
    main()
