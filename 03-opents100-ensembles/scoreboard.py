"""Recompute OpenTS-100 Public SOTA scoreboard and LODO metrics from results/opents100_summary.json."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import geometric_mean, mean, median

HERE = Path(__file__).resolve().parent
SUMMARY_PATH = HERE / "results" / "opents100_summary.json"


def close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


class PublicScoreboard:
    def __init__(self, doc: dict):
        self.doc = doc
        self.datasets = sorted(doc["datasets"])
        self.rows = {(r["dataset"], int(r["horizon"])): r for r in doc["tasks"]}

    def ratios(self, allowed=None):
        pairs = []
        for task in sorted(self.rows):
            if allowed is not None and task not in allowed:
                continue
            row = self.rows[task]
            denom = float(row["public_best_mse"])
            ratio = mean(row["mse"]) / denom
            outcome = "win" if ratio < 1.0 - 1e-12 else ("loss" if ratio > 1.0 + 1e-12 else "tie")
            pairs.append((task[0], task[1], ratio, outcome))
        return pairs

    def summary(self):
        pairs = self.ratios()
        by_ds = defaultdict(list)
        for ds, _, ratio, outcome in pairs:
            by_ds[ds].append((ratio, outcome))
        ds_gm = {ds: geometric_mean(r for r, _ in vals) for ds, vals in by_ds.items()}
        full_sweeps = sum(1 for vals in by_ds.values() if len(vals) == 4 and all(o == "win" for _, o in vals))
        lodo = {}
        for drop_ds in sorted(by_ds):
            kept = [r for ds, _, r, _ in pairs if ds != drop_ds]
            lodo[drop_ds] = geometric_mean(kept)
        worst_ds = max(lodo, key=lambda d: lodo[d])
        best_ds = min(lodo, key=lambda d: lodo[d])
        return {
            "paired": len(pairs),
            "wins": sum(1 for _, _, _, o in pairs if o == "win"),
            "ties": sum(1 for _, _, _, o in pairs if o == "tie"),
            "losses": sum(1 for _, _, _, o in pairs if o == "loss"),
            "dataset_paired": len(ds_gm),
            "dataset_wins": sum(1 for g in ds_gm.values() if g < 1.0 - 1e-12),
            "full_dataset_sweeps": full_sweeps,
            "median_ratio": median(r for _, _, r, _ in pairs),
            "geometric_mean_ratio": geometric_mean(r for _, _, r, _ in pairs),
            "lodo": lodo,
            "lodo_under_1": sum(1 for g in lodo.values() if g < 1.0 - 1e-12),
            "lodo_total": len(lodo),
            "lodo_best": {"dataset": best_ds, "gm": lodo[best_ds]},
            "lodo_worst": {"dataset": worst_ds, "gm": lodo[worst_ds]},
            "dataset_gm": ds_gm,
            "dataset_wins_map": {ds: sum(1 for _, o in vals if o == "win") for ds, vals in by_ds.items()},
        }

    def verify(self):
        assert len(self.rows) == 100 and len(self.datasets) == 25
        for key, row in self.rows.items():
            assert len(row["mse"]) == 3 and len(row["mae"]) == 3, key
            assert close(mean(row["mse"]), row["mean_mse"]), key
            assert close(mean(row["mae"]), row["mean_mae"]), key
            assert close(row["mean_mse"] / row["public_best_mse"], row["vs_public_ratio"]), key
        calc = self.summary()
        stored = self.doc["public_comparison"]
        for k in ("paired", "wins", "ties", "losses", "dataset_paired", "dataset_wins", "lodo_under_1", "lodo_total"):
            assert calc[k] == stored[k], (k, calc[k], stored[k])
        assert close(calc["geometric_mean_ratio"], stored["geometric_mean_ratio"])
        assert close(calc["median_ratio"], stored["median_ratio"])
        assert calc["lodo_worst"]["dataset"] == stored["lodo_worst"]["dataset"]
        assert close(calc["lodo_worst"]["gm"], stored["lodo_worst"]["gm"])
        stored_lodo = self.doc["leave_one_dataset_out_public"]
        assert set(calc["lodo"]) == set(stored_lodo)
        for ds, val in calc["lodo"].items():
            assert close(val, stored_lodo[ds]), ds
        return calc


def load_scoreboard(path: Path = SUMMARY_PATH) -> PublicScoreboard:
    sb = PublicScoreboard(json.loads(path.read_text(encoding="utf-8")))
    sb.verify()
    return sb


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=SUMMARY_PATH)
    args = parser.parse_args(argv)
    sb = load_scoreboard(args.summary)
    s = sb.summary()
    print(
        f"OpenTS-100 vs Public SOTA: GM={s['geometric_mean_ratio']:.6f} "
        f"({(s['geometric_mean_ratio'] - 1.0) * 100:+.2f}%), "
        f"tasks={s['wins']}/{s['paired']}, datasets={s['dataset_wins']}/{s['dataset_paired']} "
        f"({s['full_dataset_sweeps']} 4/4 sweeps), "
        f"LODO<1={s['lodo_under_1']}/{s['lodo_total']} "
        f"(worst -{s['lodo_worst']['dataset']}={s['lodo_worst']['gm']:.6f})"
    )


if __name__ == "__main__":
    main()
