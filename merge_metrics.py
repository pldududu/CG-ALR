import os
import re
import glob
import argparse
import pandas as pd
from typing import List

def find_files(path: str, pattern: str, recursive: bool) -> List[str]:
    """
    Search for files matching the given pattern in the specified path.
    If `recursive` is True, search all subdirectories.
    """
    if recursive:
        return glob.glob(os.path.join(path, "**", pattern), recursive=True)
    else:
        return glob.glob(os.path.join(path, pattern))

def infer_run_id(filename: str) -> str:
    """
    Extract a run ID from a file name of the form metrics_<runid>.csv.
    If no numeric ID is found, use the filename stem as a fallback.
    """
    stem = os.path.splitext(os.path.basename(filename))[0]
    m = re.search(r"metrics[_\-]?([^._]+)", stem, flags=re.IGNORECASE)
    return m.group(1)

def infer_method_from_path(filepath: str, root: str) -> str:
    """
    In recursive mode: set `method` to the parent directory name.
    Otherwise, use the last directory name of the provided root.
    """
    parent = os.path.basename(os.path.dirname(filepath))
    return parent.lower()

def main():
    ap = argparse.ArgumentParser(description="Merge multiple metrics_*.csv files into a single CSV.")
    ap.add_argument("--path", default=".", help="Search path (default: current directory)")
    ap.add_argument("--pattern", default="metrics_*.csv", help="Filename pattern (default: metrics_*.csv)")
    ap.add_argument("--out", default="metrics.csv", help="Output file name (default: metrics.csv)")
    ap.add_argument("--recursive", action="store_true", help="Recursively search subdirectories")
    ap.add_argument("--add-method", action="store_true",
                    help="Add a 'method' column (in recursive mode, inferred from parent directory name)")
    ap.add_argument("--write-alias", action="store_true",
                    help="Also write a duplicate file named metrics.csv for backward compatibility")
    args = ap.parse_args()

    files = find_files(args.path, args.pattern, args.recursive)
    files = sorted(files)
    if not files:
        print(f"[WARN] No files matched: {os.path.join(args.path, '**' if args.recursive else '')}{args.pattern}")
        return

    dfs = []
    for fp in files:
        df = pd.read_csv(fp)
        df = df.copy()
        df["run_id"] = infer_run_id(fp)
        if args.add_method or args.recursive:
            df["method"] = infer_method_from_path(fp, args.path)
        dfs.append(df)

    merged = pd.concat(dfs, ignore_index=True)
    merged.to_csv(args.out, index=False)
    print(f"[OK] Merged {len(files)} files -> {args.out} (rows={len(merged)})")

if __name__ == "__main__":
    main()