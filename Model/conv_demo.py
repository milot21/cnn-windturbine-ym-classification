import sys
from pathlib import Path

import duckdb
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

# I need config from the parent folder
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from cnn import get_feature_columns, get_min_max, scale, split_simulations

# Generator power changes a lot every rotor revolution, so it makes a clear before/after
SHOW_FEATURE = "GenPwr_[kW]"


def get_one_window(con, feature_cols, mins, maxs, filename=None):
    # picked a sim with turbulence, since a TI0 run is flat and boring to plot
    if filename is None:
        filename = con.sql("""
            SELECT filename FROM simulations
            WHERE turbulence_intensity_pct > 0
            LIMIT 1
        """).fetchone()[0]

    df = con.sql(f'''
        SELECT * FROM simulations WHERE filename = '{filename}' ORDER BY "Time_[s]"
    ''').df()

    data = df[feature_cols].to_numpy(dtype=np.float32)
    data = scale(data, mins, maxs)
    # only first window, same scaling as cnn.py
    window = data[:config.WINDOW_SIZE]
    return window, filename


def run_one_conv_layer(window):
    # Same filters and kernel size as the first layer in cnn.py, untrained
    conv = tf.keras.layers.Conv1D(32, kernel_size=7, activation="relu", padding="same")
    x = window[np.newaxis, :, :]  # I add a batch dimension: (1, 600, n_features)
    output = conv(x)
    return output[0].numpy()      # and drop it again: (600, 32)


def plot_before_after(window, output, feature_cols, filename):
    feature_idx = feature_cols.index(SHOW_FEATURE) if SHOW_FEATURE in feature_cols else 0

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    axes[0].plot(window[:, feature_idx])
    axes[0].set_ylabel(feature_cols[feature_idx])

    # only 4 of the 32 filters so it stays readable
    for f in range(4):
        axes[1].plot(output[:, f], label=f"filter {f}")
    axes[1].set_xlabel("time step")
    axes[1].set_ylabel("activation")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("conv_demo.png", dpi=150)
    plt.show()


def main():
    con = duckdb.connect(config.DUCKDB_FILE, read_only=True)

    feature_cols = get_feature_columns(con)
    train_files, _, _ = split_simulations(con)
    mins, maxs = get_min_max(con, feature_cols, train_files)

    window, filename = get_one_window(con, feature_cols, mins, maxs)
    output = run_one_conv_layer(window)
    plot_before_after(window, output, feature_cols, filename)

    con.close()


if __name__ == "__main__":
    main()