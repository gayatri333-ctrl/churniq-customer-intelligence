from src.config import ROOT, path
from src.db import get_con

SNAPSHOTS = {
    "train": ["2016-01-01", "2016-02-01", "2016-03-01"],
    "valid": ["2016-07-01"],
    "test": ["2016-12-01"],
}
LAST_VALID_SNAPSHOT = "2016-12-01"   # 90-day window + 30-day grace must end by 2017-03-31


def main():
    out_dir = path("gold") / "snapshots"
    out_dir.mkdir(parents=True, exist_ok=True)

    template = (ROOT / "sql" / "05_features.sql").read_text().strip().rstrip(";")
    if not template:
        raise SystemExit("STOP: sql/05_features.sql is empty. Paste the SQL into it and save.")

    repl = {
        "${SILVER}": path("silver").as_posix(),
        "${PARQUET}": path("parquet").as_posix(),
        "${GOLD}": path("gold").as_posix(),
    }
    con = get_con()
    for split, dates in SNAPSHOTS.items():
        for d in dates:
            if d > LAST_VALID_SNAPSHOT:
                raise SystemExit(f"STOP: {d} is too late for a fully observed 90-day label.")
            sql = template.replace("${SNAP}", d)
            for k, v in repl.items():
                sql = sql.replace(k, v)
            dst = (out_dir / f"{split}_{d}.parquet").as_posix()
            print(f"Building {split} snapshot {d} ...")
            con.execute(f"COPY ({sql}) TO '{dst}' (FORMAT PARQUET, COMPRESSION ZSTD);")
            n, rate = con.execute(
                f"SELECT COUNT(*), ROUND(100.0*AVG(churn_90d), 2) FROM '{dst}'"
            ).fetchone()
            print(f"  {n:,} users, churn_90d = {rate}%")


if __name__ == "__main__":
    main()