import os
import glob
import argparse
from pathlib import Path
from typing import List, Tuple, Optional
import numpy as np
import pandas as pd
import config

#  Method sets
PROPOSED_SET = {"TOP", "WD", "SWK", "BD", "HK"}
BASELINE_SET = {"SGD-constant", "SGD-Step", "SGD-Cosine", "SGD-Exp", "SGD-Plateau", "DoG"}

#  Statistics 
def bootstrap_ci_median(vals, B=1000, alpha=0.05, rng_seed=2025):
    """Return (median, lo, hi) via bootstrap for the median."""
    arr = np.asarray(vals, float)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, n, size=(B, n))
    boots = np.median(arr[idx], axis=1)
    point = float(np.median(arr))
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi)

#  Read / merge 
def _find_metrics_csvs(root: str) -> List[str]:
    """Collect metrics CSVs recursively under root."""
    pats = ["metrics_*.csv", "metrics.csv"]
    files = []
    for pat in pats:
        files.extend(glob.glob(os.path.join(root, "**", pat), recursive=True))
    # exclude our own outputs
    files = [f for f in files if "RED_paper" not in f]
    return sorted(set(files))

def load_or_merge(csv_or_dir: str, task: Optional[str], dataset: Optional[str]) -> Tuple[pd.DataFrame, Path]:
    """
    Returns (merged_dataframe, root_dir_for_outputs).
    - If csv_or_dir is a file: read it; root_dir = its parent
    - If a directory: recursively merge all metrics_* under it; root_dir = that directory
    - If empty & task/dataset provided: use config.get_log_path(task, dataset) as root_dir
    NOTE: files missing a non-empty 'method' column are skipped.
    """
    def _merge_from_root(root_path: Path) -> pd.DataFrame:
        files = _find_metrics_csvs(str(root_path))
        if not files:
            raise FileNotFoundError(f"No metrics CSVs found under {root_path}")
        dfs = []
        for fp in files:
            try:
                df_i = pd.read_csv(fp)
            except Exception:
                continue
            if "method" not in df_i.columns or df_i["method"].isna().all():
                # skip files without a valid method column
                continue
            dfs.append(df_i)
        if not dfs:
            raise FileNotFoundError(f"Could not read any valid metrics CSVs under {root_path}")
        return pd.concat(dfs, ignore_index=True)

    # Case 3: discovered from config.get_log_path
    if (not csv_or_dir) and (task is not None) and (dataset is not None):
        if config is None or not hasattr(config, "get_log_path"):
            raise ValueError("No --csv provided and cannot resolve logs via config.get_log_path.")
        root = config.get_log_path(task, dataset, by_batches=False, method=None)
        root_path = Path(root)
        return _merge_from_root(root_path), root_path

    # File/dir path given
    if not csv_or_dir:
        raise ValueError("Provide --csv or both --task and --dataset.")

    p = Path(csv_or_dir)
    if p.is_file():
        df = pd.read_csv(str(p))
        if "method" not in df.columns or df["method"].isna().all():
            raise ValueError(f"CSV missing non-empty 'method' column: {p}")
        return df, p.parent
    elif p.is_dir():
        return _merge_from_root(p), p
    else:
        raise FileNotFoundError(f"Path does not exist: {csv_or_dir}")

# Main 
def main():
    ap = argparse.ArgumentParser(description="Build RED pairings & summary.")
    ap.add_argument("--csv", default="", help="CSV file or directory (directory -> recursively merge metrics_*.csv)")
    ap.add_argument("--task", default=None, help="If no --csv, use with --dataset to collect from repo logs")
    ap.add_argument("--dataset", default=None, help="If no --csv, use with --task to collect from repo logs")
    ap.add_argument("--outdir", default="", help="Output directory (default: <root>/RED_paper)")

    ap.add_argument("--init-decimals", type=int, default=6, help="Rounding decimals for init_key (default 6)")
    ap.add_argument("--denom-policy", choices=["nan", "eps"], default="nan",
                    help="When p_err==0: use NaN (drop) or clamp denominator to epsilon (default nan)")
    ap.add_argument("--epsilon", type=float, default=1e-6, help="Min denominator if using eps policy (default 1e-6)")
    ap.add_argument("--bootstrap-B", type=int, default=1000, help="Bootstrap rounds for median CI (default 1000)")
    ap.add_argument("--alpha", type=float, default=0.05, help="Alpha for CI (default 0.05 -> 95% CI)")
    ap.add_argument("--rng-seed", type=int, default=2025, help="Bootstrap RNG seed (default 2025)")
    args = ap.parse_args()

    # Load / merge
    df, root_dir = load_or_merge(args.csv, args.task, args.dataset)

    # Output paths
    out_dir = Path(args.outdir) if args.outdir else (root_dir / "RED_paper")
    out_dir.mkdir(parents=True, exist_ok=True)
    ACC_RUN_CSV   = out_dir / "acc_err_per_run.csv"
    RAW_PAIRS_CSV = out_dir / "RED_per_pair_raw.csv"
    SUMMARY_CSV   = out_dir / "RED_summary_stats_fixed.csv"

    # Clean & numeric casting
    df.columns = [str(c).strip() for c in df.columns]
    num_cols = [
        "epoch", "step", "val_loss", "train_loss", "train_acc", "val_acc", "test_acc",
        "lr_hparam", "lr", "learning_rate", "eta_init", "seed", "model_idx"
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Ensure method exists
    if "method" not in df.columns:
        raise ValueError("Missing column: method")

    # Filter to rows with recognized methods (optional but safer)
    known = set(PROPOSED_SET) | set(BASELINE_SET)
    if not df["method"].isin(known).any():
        raise ValueError("No recognized methods found in 'method' column. "
                         f"Expected one of: {sorted(known)}")

    # Build init_key 
    def _row_init_key(row):
        mth = row.get("method", "")
        if mth in BASELINE_SET:
            # baselines -> lr_hparam (fallbacks: lr, learning_rate)
            for key in ("lr_hparam", "lr", "learning_rate"):
                v = row.get(key, np.nan)
                if not pd.isna(v):
                    return v
            return np.nan
        elif mth in PROPOSED_SET:
            return row.get("eta_init", np.nan)
        for key in ("lr_hparam", "lr", "learning_rate", "eta_init"):
            v = row.get(key, np.nan)
            if not pd.isna(v):
                return v
        return np.nan

    df["init_key"] = df.apply(_row_init_key, axis=1)
    df["init_key"] = pd.to_numeric(df["init_key"], errors="coerce").round(args.init_decimals)

    # Environment keys 
    env_keys = [k for k in ["dataset", "model"] if k in df.columns]

    # Pick the "best" epoch per (env, method, seed, init_key)
    select_keys = env_keys + ["method", "seed", "init_key"]

    def pick_best_epoch(g: pd.DataFrame) -> pd.Series:
        g = g.copy()
        # max val_acc
        if ("val_acc" in g.columns) and g["val_acc"].notna().any():
            idx = g["val_acc"].idxmax()
            row = g.loc[idx]
        else:
            row = g.iloc[0]
        acc = float(row.get("test_acc", np.nan))
        if pd.notna(acc) and acc > 1.5:
            acc = acc / 100.0
        return pd.Series({
            "best_epoch": float(row["epoch"]) if "epoch" in g.columns and pd.notna(row["epoch"]) else np.nan,
            "best_val_acc": float(row["val_acc"]) if "val_acc" in g.columns and pd.notna(row.get("val_acc", np.nan)) else np.nan,
            "val_loss_at_best": float(row["val_loss"]) if "val_loss" in g.columns and pd.notna(row.get("val_loss", np.nan)) else np.nan,
            "test_acc_at_best": acc
        })

    picked = df.groupby(select_keys, dropna=False).apply(pick_best_epoch).reset_index()
    picked["err"] = 1.0 - picked["test_acc_at_best"]

    # Save per-run "best" details
    acc_run_cols = env_keys + ["method", "seed", "init_key",
                               "best_epoch", "best_val_acc", "val_loss_at_best", "test_acc_at_best", "err"]
    picked[acc_run_cols].to_csv(ACC_RUN_CSV, index=False)

    # Split our CG-ALR methods vs baselines
    P = picked[picked["method"].isin(PROPOSED_SET)].copy()
    B = picked[picked["method"].isin(BASELINE_SET)].copy()

    # Compute pairings
    def compute_pairs(L: pd.DataFrame, R: pd.DataFrame, on_keys, pairing_name: str) -> pd.DataFrame:
        """Merge on env_keys + on_keys and compute RED."""
        if L.empty or R.empty:
            return pd.DataFrame(columns=env_keys + ["proposed", "baselines", "seed", "init_key",
                                                    "p_err", "b_err", "RED", "pairing"])
        L_use = L[env_keys + ["seed", "init_key", "method", "err"]].rename(
            columns={"method": "proposed", "err": "p_err"})
        R_use = R[env_keys + ["seed", "init_key", "method", "err"]].rename(
            columns={"method": "baselines", "err": "b_err"})
        pairs = pd.merge(L_use, R_use, on=env_keys + on_keys, how="inner")
        if pairs.empty:
            return pairs

        # RED = (p_err - b_err) / p_err (or epsilon)
        if args.denom_policy == "nan":
            denom = pairs["p_err"].replace({0.0: np.nan})
        else:
            denom = pairs["p_err"].where(pairs["p_err"].abs() > args.epsilon, other=args.epsilon)

        pairs["RED"] = (pairs["p_err"] - pairs["b_err"]) / denom
        pairs["pairing"] = pairing_name
        return pairs

    pairs_all = []

    # 1) Non-DoG baselines: same seed + same init_key
    B_other = B[B["method"] != "DoG"].copy()
    pairs_other = compute_pairs(P, B_other, on_keys=["seed", "init_key"], pairing_name="seed_init")
    if not pairs_other.empty:
        pairs_all.append(pairs_other)

    # 2) DoG: same seed only
    B_dog = B[B["method"] == "DoG"].copy()
    pairs_dog = compute_pairs(P, B_dog, on_keys=["seed"], pairing_name="seed_only_DoG")
    if not pairs_dog.empty:
        pairs_all.append(pairs_dog)

    if pairs_all:
        pairs_all = pd.concat(pairs_all, ignore_index=True)
    else:
        pairs_all = pd.DataFrame(columns=env_keys + ["proposed", "baselines", "seed", "init_key",
                                                     "p_err", "b_err", "RED", "pairing"])

    pairs_all.to_csv(RAW_PAIRS_CSV, index=False)

    # Summarize (RED median + bootstrap CIs)
    def summarize_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
        if pairs.empty:
            return pd.DataFrame(columns=env_keys + [
                "proposed", "baselines", "pairing", "n_pairs", "n_seeds",
                "RED_median", "RED_CI_lo", "RED_CI_hi"
            ])
        grp_keys = env_keys + ["proposed", "baselines", "pairing"]
        g = pairs.groupby(grp_keys, dropna=False)

        rows = []
        for keys, df_g in g:
            reds = df_g["RED"].dropna().values
            n_pairs = int(len(df_g))
            n_seeds = int(df_g["seed"].nunique())
            point, lo, hi = bootstrap_ci_median(
                reds, B=args.bootstrap_B, alpha=args.alpha, rng_seed=args.rng_seed
            )
            rows.append(list(keys) + [n_pairs, n_seeds, point, lo, hi])

        cols = grp_keys + ["n_pairs", "n_seeds", "RED_median", "RED_CI_lo", "RED_CI_hi"]
        return pd.DataFrame(rows, columns=cols)

    summary_all = summarize_pairs(pairs_all)
    sort_cols = env_keys + ["proposed", "baselines", "pairing"] if env_keys else ["proposed", "baselines", "pairing"]
    summary_all = summary_all.sort_values(sort_cols)
    summary_all.to_csv(SUMMARY_CSV, index=False)

    print("[OK] Saved:")
    print("  -", ACC_RUN_CSV)
    print("  -", RAW_PAIRS_CSV)
    print("  -", SUMMARY_CSV)

if __name__ == "__main__":
    main()
