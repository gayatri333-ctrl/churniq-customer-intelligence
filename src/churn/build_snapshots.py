import time

from src.config import ROOT, path
from src.db import get_con

SNAPSHOTS = [f"2016-{m:02d}-01" for m in range(1, 13)]
LAST_VALID_SNAPSHOT = "2016-12-01"   # 90-day window + 30-day grace must end by 2017-03-31


def main():
    out_dir = path("gold") / "snapshots"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.parquet"):
        old.unlink()

    template = (ROOT / "sql" / "05_features.sql").read_text().strip().rstrip(";")
    if not template:
        raise SystemExit("STOP: sql/05_features.sql is empty. Paste the SQL into it and save.")

    repl = {
        "${SILVER}": path("silver").as_posix(),
        "${PARQUET}": path("parquet").as_posix(),
        "${GOLD}": path("gold").as_posix(),
    }
    con = get_con()
    for d in SNAPSHOTS:
        if d > LAST_VALID_SNAPSHOT:
            raise SystemExit(f"STOP: {d} is too late for a fully observed 90-day label.")
        sql = template.replace("${SNAP}", d)
        for k, v in repl.items():
            sql = sql.replace(k, v)
        dst = (out_dir / f"snap_{d}.parquet").as_posix()
        t0 = time.time()
        print(f"Building snapshot {d} ...", flush=True)
        con.execute(f"COPY ({sql}) TO '{dst}' (FORMAT PARQUET, COMPRESSION ZSTD);")
        n, rate = con.execute(
            f"SELECT COUNT(*), ROUND(100.0*AVG(churn_90d), 2) FROM '{dst}'"
        ).fetchone()
        print(f"  {n:,} users, churn_90d = {rate}%  ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()