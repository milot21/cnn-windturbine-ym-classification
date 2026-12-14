import sys
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import seaborn as sns

# I need config from the parent folder
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config


def plot_power_and_loads_by_yaw(con):
    # I check if yaw misalignment shows up in simple stats across wind speeds
    agg = con.sql("""
        SELECT
            yaw_misalignment_deg,
            wind_speed_ms,
            AVG("GenPwr_[kW]") AS avg_genpwr,
            STDDEV("YawBrMzp_[kN-m]") AS std_yaw_bearing_mz
        FROM simulations
        GROUP BY 1, 2 ORDER BY 1, 2
    """).df()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, y in zip(axes, ["avg_genpwr", "std_yaw_bearing_mz"]):
        sns.lineplot(data=agg, x="wind_speed_ms", y=y, hue="yaw_misalignment_deg",
                     marker="o", palette="coolwarm", ax=ax)
    plt.tight_layout()
    plt.show()


def plot_boxplots_fixed_condition(con, wind_speed_ms=9, turbulence_intensity_pct=8, random_seed=None):
    # I fix wind speed and turbulence (and optionally the seed) so only yaw changes
    seed_clause = f"AND random_seed = {random_seed}" if random_seed is not None else ""
    df = con.sql(f"""
        SELECT yaw_misalignment_deg, "NcIMUTAys_[m/s^2]", "YawBrMzp_[kN-m]", "GenPwr_[kW]"
        FROM simulations
        WHERE wind_speed_ms = {wind_speed_ms}
          AND turbulence_intensity_pct = {turbulence_intensity_pct}
          {seed_clause}
    """).df()

    cols = ["NcIMUTAys_[m/s^2]", "YawBrMzp_[kN-m]", "GenPwr_[kW]"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, col in zip(axes, cols):
        sns.boxplot(data=df, x="yaw_misalignment_deg", y=col, hue="yaw_misalignment_deg",
                    palette="coolwarm", legend=False, ax=ax)
    plt.tight_layout()
    plt.show()


def plot_one_raw_simulation(con):
    # I look at one raw simulation to check the signals look physically reasonable
    one_sim = con.sql("""
        SELECT * FROM simulations
        WHERE filename = (SELECT filename FROM simulations LIMIT 1)
        ORDER BY "Time_[s]"
    """).df()

    cols = ["GenPwr_[kW]", "NcIMUTAys_[m/s^2]", "RotSpeed_[rpm]"]
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    for ax, col in zip(axes, cols):
        ax.plot(one_sim["Time_[s]"], one_sim[col])
        ax.set_ylabel(col)
    axes[-1].set_xlabel("Time_[s]")
    plt.tight_layout()
    plt.show()


def plot_control_regime_transition(con):
    # I check if blade pitch actually stays at 0 around rated wind speed
    agg = con.sql("""
        SELECT
            wind_speed_ms,
            AVG("RotSpeed_[rpm]") AS avg_rotspeed,
            AVG("GenTq_[kN-m]") AS avg_gentq,
            AVG("BldPitch1_[deg]") AS avg_pitch
        FROM simulations
        GROUP BY 1 ORDER BY 1
    """).df()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, ["avg_rotspeed", "avg_gentq", "avg_pitch"]):
        ax.plot(agg["wind_speed_ms"], agg[col], marker="o")
        ax.set_xlabel("wind_speed_ms")
        ax.set_ylabel(col)
    plt.tight_layout()
    plt.show()


def rotor_speed(con):
    print(con.sql("""
        SELECT AVG("RotSpeed_[rpm]") AS avg, MIN("RotSpeed_[rpm]") AS min, MAX("RotSpeed_[rpm]") AS max
        FROM simulations
    """).df())


if __name__ == "__main__":
    con = duckdb.connect(config.DUCKDB_FILE, read_only=True)
    plot_power_and_loads_by_yaw(con)
    plot_boxplots_fixed_condition(con)
    plot_one_raw_simulation(con)
    plot_control_regime_transition(con)
    rotor_speed(con)
    con.close()