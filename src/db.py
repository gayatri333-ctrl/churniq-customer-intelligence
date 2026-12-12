import duckdb
from src.config import CFG

def get_con():
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{CFG['duckdb']['memory_limit']}';")
    con.execute(f"SET threads={CFG['duckdb']['threads']};")
    return con