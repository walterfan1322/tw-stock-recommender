from pathlib import Path
import csv
import re

from app.ingest import ingest_eod, ingest_index, ingest_fundamentals
from loguru import logger

DATE_STEM = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def run_group(label: str, paths, fn):
    total = 0
    for idx, path in enumerate(paths, 1):
        trade_date = path.stem
        total += fn(trade_date)
        if idx % 50 == 0 or idx == len(paths):
            print(f"{label}: {idx}/{len(paths)} files, inserted_rows={total}", flush=True)
    return total


def main():
    logger.remove()
    base = Path("data/ingest")

    twse_files = sorted(p for p in (base / "twse").glob("*.csv") if DATE_STEM.match(p.stem))
    tpex_files = sorted(p for p in (base / "tpex").glob("*.csv") if DATE_STEM.match(p.stem))
    taiex_files = sorted(
        p for p in (base / "index" / "taiex").glob("*.csv") if DATE_STEM.match(p.stem)
    )

    print(
        f"twse files={len(twse_files)} "
        f"tpex files={len(tpex_files)} "
        f"taiex files={len(taiex_files)}",
        flush=True,
    )

    twse_total = run_group("twse", twse_files, lambda d: ingest_eod(d, "twse"))
    tpex_total = run_group("tpex", tpex_files, lambda d: ingest_eod(d, "tpex"))
    taiex_total = run_group("taiex", taiex_files, lambda d: ingest_index(d, "TAIEX"))

    fund_total = 0
    fund_path = base / "fundamentals.csv"
    if fund_path.exists():
        with fund_path.open("r", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        fund_total = ingest_fundamentals(rows)
        print(f"fundamentals rows inserted={fund_total}", flush=True)

    print(
        {
            "twse_inserted": twse_total,
            "tpex_inserted": tpex_total,
            "taiex_inserted": taiex_total,
            "fundamentals_inserted": fund_total,
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
