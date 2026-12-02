"""Print mse_norm / mae_norm from the result archives written by run_benchmark.py.

The benchmark's own report step may raise after the results archive has been
saved; the archive (``*.csv.tar.gz``) is the authoritative output.
"""
import csv
import io
import sys
import tarfile
from pathlib import Path

csv.field_size_limit(1 << 30)
root = Path(sys.argv[1] if len(sys.argv) > 1 else "baselines/results")
for archive in sorted(root.rglob("*.csv.tar.gz")):
    with tarfile.open(archive) as tar:
        member = next(m for m in tar.getmembers() if m.isfile())
        for row in csv.DictReader(io.TextIOWrapper(tar.extractfile(member))):
            print(f"{archive.parent.name}: {row['model_name']} mse_norm={float(row['mse_norm']):.6f} "
                  f"mae_norm={float(row['mae_norm']):.6f}")
