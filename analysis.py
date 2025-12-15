#!/usr/bin/env python3
import os, re, glob, argparse
import pandas as pd

def find_marker_summaries(root):
    # looks like: .../SP_out_voronoi_mgwr/1/Point10/Point10__marker_summary.csv
    pattern = os.path.join(root, "*", "Point*", "Point*__marker_summary.csv")
    return sorted(glob.glob(pattern))

def extract_point_info(path):
    """
    Returns ('Point10', 10) from .../1/Point10/Point10__marker_summary.csv
    Falls back to regex on filename if needed.
    """
    fname = os.path.basename(path)
    m = re.search(r"(Point\d+)", fname)
    if m:
        point_str = m.group(1)
    else:
        # try parent directory name
        point_str = os.path.basename(os.path.dirname(path))
    m2 = re.search(r"Point(\d+)", point_str or "")
    point_num = int(m2.group(1)) if m2 else None
    return point_str, point_num

def main(root, out_csv):
    files = find_marker_summaries(root)
    if not files:
        raise SystemExit(f"No marker summary files found under: {root}")
    rows = []
    for fp in files:
        point_str, point_num = extract_point_info(fp)
        try:
            df = pd.read_csv(fp)
        except Exception as e:
            print(f"[warn] failed to read {fp}: {e}")
            continue
        # add identifiers
        df.insert(0, "point", point_str)
        df.insert(1, "point_num", point_num)
        df.insert(2, "source_path", fp)
        rows.append(df)

    if not rows:
        raise SystemExit("Found files but none could be read.")
    merged = pd.concat(rows, axis=0, ignore_index=True, sort=False)

    # Sort by numeric point, then marker (if present)
    sort_cols = [c for c in ["point_num", "marker"] if c in merged.columns]
    if sort_cols:
        merged = merged.sort_values(sort_cols).reset_index(drop=True)

    # Write
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)) or ".", exist_ok=True)
    merged.to_csv(out_csv, index=False)
    print(f"[OK] merged {len(files)} files → {out_csv}")
    # quick peek
    print(merged.head().to_string(index=False))

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Merge PointX__marker_summary.csv across points.")
    p.add_argument("--root", required=True,
                   help="Root directory containing 1..40 subfolders (e.g., /fs/scratch/PAS2942/Alejandro/SP/SP_out_voronoi_mgwr)")
    p.add_argument("--out", default="all_points_marker_summary.csv",
                   help="Output CSV path (default: ./all_points_marker_summary.csv)")
    args = p.parse_args()
    main(args.root, args.out)
