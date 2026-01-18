import json
from pathlib import Path
import shutil

import pandas as pd


def find_and_restore() -> None:
    root_dir = Path("./outputs")
    target_return = 5.36
    tolerance = 0.05

    print(f"🔍 Searching for Return ~{target_return}% in {root_dir}...")

    candidates = []

    for csv_file in root_dir.rglob("optimization_results.csv"):
        try:
            df = pd.read_csv(csv_file)
            col = "avg_return_pct" if "avg_return_pct" in df.columns else "total_return"
            if col not in df.columns:
                continue
            matches = df[(df[col] >= target_return - tolerance) & (df[col] <= target_return + tolerance)]
            if matches.empty:
                continue
            snapshot_dir = csv_file.parent / "source_snapshot"
            for _, row in matches.iterrows():
                candidates.append(
                    {
                        "file": str(csv_file),
                        "params": row.to_dict(),
                        "snapshot": str(snapshot_dir),
                        "return": float(row[col]),
                    }
                )
        except Exception:
            continue

    if not candidates:
        print("❌ Could not find any result with ~5.36% return.")
        return

    best = candidates[-1]
    print(f"✅ FOUND! Return: {best['return']}%")
    print(f"   Source: {best['file']}")
    print(f"   Params: {best['params']}")

    src_dir = Path("./src/dbband")
    if src_dir.exists():
        shutil.rmtree(src_dir)
        print("🗑️  Deleted current src/dbband")

    snapshot_dir = Path(best["snapshot"])
    if snapshot_dir.exists():
        shutil.copytree(snapshot_dir, src_dir)
        print(f"📦 Restored code from {snapshot_dir}")
    else:
        print("⚠️ Snapshot folder missing. Cannot restore code, only params.")

    with open("golden_params.json", "w", encoding="utf-8") as handle:
        json.dump(best["params"], handle, indent=4, ensure_ascii=False)
    print("✅ Saved parameters to golden_params.json")


if __name__ == "__main__":
    find_and_restore()
