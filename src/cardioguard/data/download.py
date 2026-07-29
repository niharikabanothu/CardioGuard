"""Fetch the MIT-BIH Arrhythmia Database (and optionally NSTDB) from PhysioNet."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from cardioguard.data.interpatient import ALL_RECORDS

MITDB = "mitdb"
NSTDB = "nstdb"  # MIT-BIH Noise Stress Test Database (real 'em'/'bw'/'ma' noise)


def download_mitdb(root: str | Path, records: Sequence[str] | None = None) -> Path:
    """Download MIT-BIH records into ``root`` (skips files already present)."""
    import wfdb

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    records = list(records) if records else ALL_RECORDS
    missing = [r for r in records if not (root / f"{r}.dat").exists()]
    if missing:
        print(f"Downloading {len(missing)} MIT-BIH records to {root} ...")
        wfdb.dl_database(MITDB, str(root), records=missing)
    else:
        print(f"All {len(records)} MIT-BIH records already present in {root}.")
    return root


def download_nstdb(root: str | Path) -> Path:
    """Download the noise-stress records used for realistic corruption tests."""
    import wfdb

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    needed = ["em", "bw", "ma"]
    missing = [r for r in needed if not (root / f"{r}.dat").exists()]
    if missing:
        print(f"Downloading NSTDB noise records {missing} to {root} ...")
        wfdb.dl_database(NSTDB, str(root), records=missing)
    else:
        print(f"NSTDB noise records already present in {root}.")
    return root


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download PhysioNet data for CardioGuard.")
    ap.add_argument("--root", default="data/mitdb", help="destination folder for MIT-BIH")
    ap.add_argument("--noise-root", default="data/nstdb", help="destination folder for NSTDB")
    ap.add_argument("--with-noise", action="store_true", help="also fetch NSTDB noise records")
    args = ap.parse_args(argv)

    download_mitdb(args.root)
    if args.with_noise:
        download_nstdb(args.noise_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
