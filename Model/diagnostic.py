import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


sys.path.append(str(Path(__file__).resolve().parent.parent))
import config


def get_feature_columns(con):
    # Same logic as cnn.py: numeric sensor columns only
    schema = con.sql("DESCRIBE simulations").df()
    not_features = {"filename", "yaw_misalignment_deg", "wind_speed_ms",
                    "turbulence_intensity_pct", "random_seed"} | config.DROP_COLUMNS
    numeric_types = ["DOUBLE", "FLOAT", "BIGINT", "INTEGER"]
    columns = schema[schema["column_type"].isin(numeric_types)]["column_name"]
    return [c for c in columns if c not in not_features]


def avg_parts(feature_cols):
    # AVG of every sensor as f0, f1, ... so I don't deal with the bracket names in pandas
    return ", ".join(f'AVG("{c}") AS f{i}' for i, c in enumerate(feature_cols))


def check_leakage(con):
    # If a column's mean tracks the yaw label almost perfectly, the model could
    # read the answer from it instead of learning the physics
    print("LEAKAGE AUDIT")

    feature_cols = get_feature_columns(con)
    df = con.sql(f"""
        SELECT filename, ANY_VALUE(yaw_misalignment_deg) AS yaw, {avg_parts(feature_cols)}
        FROM simulations GROUP BY filename
    """).df()

    results = []
    for i, col in enumerate(feature_cols):
        values = df[f"f{i}"]
        if values.std() == 0:
            continue
        # check |yaw| too, since some effects are the same for + and -
        results.append({
            "column": col,
            "corr_signed_yaw": np.corrcoef(values, df["yaw"])[0, 1],
            "corr_abs_yaw": np.corrcoef(values, df["yaw"].abs())[0, 1],
        })

    out = pd.DataFrame(results)
    out["strongest"] = out[["corr_signed_yaw", "corr_abs_yaw"]].abs().max(axis=1)
    out = out.sort_values("strongest", ascending=False)
    print(out.head(15).to_string(index=False))

    leaks = out[out["strongest"] > 0.95]
    if leaks.empty:
        print("\nNo column above 0.95, no obvious leakage.")
    else:
        print("\nPossible leakage, consider adding these to config.DROP_COLUMNS:")
        print(leaks.to_string(index=False))


def check_sign_symmetry(con, top_n=12):
    # +10 and -10 often cause the same size of effect, so I check if any column
    # actually differs between them. sign_gap_ratio near 0 = they look identical,
    # near 1 = far apart (the sign can be learned)
    print("\nSIGN SYMMETRY (+10 vs -10)")

    feature_cols = get_feature_columns(con)
    df = con.sql(f"""
        SELECT yaw_misalignment_deg AS yaw, {avg_parts(feature_cols)}
        FROM simulations GROUP BY yaw_misalignment_deg ORDER BY yaw
    """).df()
    yaws = df["yaw"].to_numpy()

    rows = []
    for i, col in enumerate(feature_cols):
        means = df[f"f{i}"].to_numpy()
        spread = means.max() - means.min()
        if spread == 0:
            continue
        # gap between +10 and -10, relative to the spread across all yaw angles
        sign_gap = abs(means[yaws == 10][0] - means[yaws == -10][0]) / spread
        rows.append({"column": col, "spread": spread, "sign_gap_ratio": sign_gap})

    out = pd.DataFrame(rows).sort_values("spread", ascending=False).head(top_n)
    print(out.to_string(index=False))

    n_strong = (out["sign_gap_ratio"] > 0.5).sum()
    if n_strong == 0:
        print("\nNo strong column separates +10 from -10.")
    else:
        print(f"\n{n_strong} column(s) carry sign information.")


def rank_channels(con, wind_speed_ms=9, turbulence_intensity_pct=8):
    # fixed wind speed and turbulence so the ranking reflects yaw only.
    # separation_ratio = spread between yaw classes / spread within a class.
    # Higher means the channel separates the classes more cleanly
    print(f"\nCHANNEL RANKING (WS={wind_speed_ms}, TI={turbulence_intensity_pct})")

    feature_cols = get_feature_columns(con)
    df = con.sql(f"""
        SELECT filename, ANY_VALUE(yaw_misalignment_deg) AS yaw, {avg_parts(feature_cols)}
        FROM simulations
        WHERE wind_speed_ms = {wind_speed_ms}
          AND turbulence_intensity_pct = {turbulence_intensity_pct}
        GROUP BY filename
    """).df()
    print(f"{len(df)} simulations at this operating point\n")

    rows = []
    for i, col in enumerate(feature_cols):
        within_std = df.groupby("yaw")[f"f{i}"].std().mean()
        if within_std > 0:
            between_std = df.groupby("yaw")[f"f{i}"].mean().std()
            rows.append({"column": col, "separation_ratio": between_std / within_std})

    out = pd.DataFrame(rows).sort_values("separation_ratio", ascending=False)
    print("Top 15:")
    print(out.head(15).to_string(index=False))
    print("\nBottom 10:")
    print(out.tail(10).to_string(index=False))


def main():
    con = duckdb.connect(config.DUCKDB_FILE, read_only=True)
    check_leakage(con)
    check_sign_symmetry(con)
    rank_channels(con)
    con.close()


if __name__ == "__main__":
    main()