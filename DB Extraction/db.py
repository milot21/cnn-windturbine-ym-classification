"""
DB Extraction / db.py

Builds (or rebuilds) the DuckDB table from the raw parquet files.
Runs once and everything else (Data Visualization, Model) reads from the
resulting .duckdb file instead of touching the raw parquet folder directly.
"""

import sys
from pathlib import Path

import duckdb

sys.path.append(str(Path(__file__).resolve().parent.parent))  # so import config works from this subfolder
import config


def build_database():
    con = duckdb.connect(config.DUCKDB_FILE)

    con.execute(f"""
    CREATE OR REPLACE TABLE simulations AS
    SELECT
        *,
        filename,
        CAST(regexp_extract(filename, 'YM(-?\\d+)', 1) AS INTEGER) AS yaw_misalignment_deg,
        CAST(regexp_extract(filename, 'WS(\\d+)ms', 1) AS INTEGER) AS wind_speed_ms,
        CAST(regexp_extract(filename, 'TI(\\d+)', 1) AS INTEGER) AS turbulence_intensity_pct,
        CAST(regexp_extract(filename, 'S(\\d+)\\.parquet', 1) AS INTEGER) AS random_seed
    FROM read_parquet('{config.DATABASE_ROOT}/*.parquet', filename=True);
    """)

    n_files = con.sql("SELECT COUNT(DISTINCT filename) FROM simulations").fetchone()[0]
    n_rows = con.sql("SELECT COUNT(*) FROM simulations").fetchone()[0]
    print(f"Database built: {n_files} simulations, {n_rows:,} total rows")
    print(f"Saved to {config.DUCKDB_FILE}")

    con.close()


if __name__ == "__main__":
    build_database()