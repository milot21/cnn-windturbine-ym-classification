import sys
from pathlib import Path

import duckdb

# config from the parent folder
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config


def run_checks():
    con = duckdb.connect(config.DUCKDB_FILE, read_only=True)

    # expect 1260 simulations, each with the same number of timesteps
    print("=== File / row counts ===")
    n_files = con.sql("SELECT COUNT(DISTINCT filename) FROM simulations").fetchone()[0]
    n_rows = con.sql("SELECT COUNT(*) FROM simulations").fetchone()[0]
    print(f"Files found: {n_files} (expected 1260)")
    print(f"Total rows: {n_rows:,} (expected {n_files * config.TIMESTEPS_PER_SIM:,})")

    # Every file should have the same row count, so should see one value here
    print("\n=== Row count per file ===")
    rows_per_file = con.sql("""
        SELECT filename, COUNT(*) AS n_rows
        FROM simulations GROUP BY filename ORDER BY n_rows
    """).df()
    print(rows_per_file["n_rows"].value_counts())
    outliers = rows_per_file[rows_per_file["n_rows"] != config.TIMESTEPS_PER_SIM]
    if not outliers.empty:
        print("Files with unexpected row counts:")
        print(outliers)

    # check that the parameter values match the grid I simulated
    print("\n=== Parameter grid ===")
    for col in ["yaw_misalignment_deg", "wind_speed_ms", "turbulence_intensity_pct", "random_seed"]:
        vals = con.sql(f"SELECT DISTINCT {col} FROM simulations ORDER BY 1").df()
        print(f"{col}: {vals[col].tolist()}")

    # Each yaw angle (my class label) should have the same number of simulations
    print("\n=== Class balance ===")
    print(con.sql("""
        SELECT yaw_misalignment_deg, COUNT(DISTINCT filename) AS n_sims
        FROM simulations GROUP BY 1 ORDER BY 1
    """).df())

    # SUMMARIZE gives me null_percentage for every column, so it only keeps the ones above 0
    print("\n=== Null check ===")
    summary = con.sql("SUMMARIZE simulations").df()
    nulls = summary[summary["null_percentage"] > 0]
    print(nulls[["column_name", "null_percentage"]] if not nulls.empty else "No missing values found.")

    con.close()


if __name__ == "__main__":
    run_checks()