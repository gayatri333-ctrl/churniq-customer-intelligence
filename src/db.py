import duckdb
from src.config import CFG, path

def get_con():
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{CFG['duckdb']['memory_limit']}';")
    con.execute(f"SET threads={CFG['duckdb']['threads']};")
    tmp = (path("parquet").parent / "tmp").as_posix()
    con.execute(f"SET temp_directory='{tmp}';")
    return con