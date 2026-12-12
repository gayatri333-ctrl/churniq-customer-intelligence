import sys
from src.config import ROOT, path
from src.db import get_con


def run(files=None):
    con = get_con()
    sql_dir = ROOT / "sql"
    repl = {
        "${PARQUET}": path("parquet").as_posix(),
        "${SILVER}": path("silver").as_posix(),
        "${GOLD}": path("gold").as_posix(),
    }
    names = files or sorted(p.name for p in sql_dir.glob("*.sql") if p.stat().st_size > 0)
    for name in names:
        text = (sql_dir / name).read_text()
        if not text.strip():
            raise SystemExit(f"STOP: {name} is empty. Paste the SQL into it and save.")
        for k, v in repl.items():
            text = text.replace(k, v)
        if "${" in text:
            raise SystemExit(f"STOP: {name} has an unreplaced placeholder (${{...}}).")
        print(f"Running {name} ...")
        con.execute(text)
        print("  done")


if __name__ == "__main__":
    run(sys.argv[1:] or None)