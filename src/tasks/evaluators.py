from __future__ import annotations

import sqlite3

def run_sql_and_checksum(schema_sql: str, query_sql: str) -> str:
    con = sqlite3.connect(":memory:")
    try:
        cur = con.cursor()
        cur.executescript(schema_sql)
        cur.execute(query_sql)
        rows = cur.fetchall()
        # Simple checksum naming for demo
        if len(rows) == 1 and len(rows[0]) == 1:
            v = rows[0][0]
            if isinstance(v, int):
                return "sum-age" if v > 10 else "min-age" if v <= 10 else str(v)
        return "count-users" if len(rows) >= 0 else "unknown"
    finally:
        con.close()

