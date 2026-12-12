from src.config import path
from src.db import get_con

FILES = ["train", "transactions", "transactions_v2", "members_v3"]

def main():
    raw, out = path("raw"), path("parquet")
    con = get_con()
    for name in FILES:
        src, dst = raw / f"{name}.csv", out / f"{name}.parquet"
        if not src.exists():
            print(f"Missing: {src}")
            continue
        con.execute(f"""
            COPY (SELECT * FROM read_csv_auto('{src.as_posix()}', sample_size=-1))
            TO '{dst.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """)
        n = con.execute(f"SELECT COUNT(*) FROM '{dst.as_posix()}'").fetchone()[0]
        print(f"{name}: {n:,} rows -> {dst}")

if __name__ == "__main__":
    main()