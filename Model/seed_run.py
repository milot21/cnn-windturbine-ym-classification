"""
Model / seed_runs.py

Trains the CNN many times with different random seeds (batch size and epochs
stay fixed) and saves every run's results -- the "1.3.3 random seed
variation" task on the schedule.

What a seed controls in this script:
  - which simulations land in train / val / test (the split)
  - the CNN's starting weights
  - the order the training windows are shuffled in
  - which units dropout switches off
So the spread across seeds reflects both "different data split" and
"different random start".

(This is the TRAINING seed. It's not the 'random_seed' column in the database,
which is the wind-field seed baked into each simulation's filename.)

Every finished run is written to disk right away, and seeds already in the
results file are skipped, so you can stop this and restart without losing
work.

Uses get_feature_columns() and build_model() from cnn.py, so whatever
features and architecture are in cnn.py are what get tested here.
"""

import sys
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

sys.path.append(str(Path(__file__).resolve().parent.parent))  # so import config works from Model/
import config
from cnn import get_feature_columns, build_model

N_SEEDS = 30        # how many runs
FIRST_SEED = 1      # seeds used are FIRST_SEED ... FIRST_SEED + N_SEEDS - 1
BATCH_SIZE = 32
EPOCHS = 10

# Where results get saved
def results_paths():
    folder = Path(config.RESULTS_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    name = f"seed_runs_TwrBsMxt_YawBrFyp_bs_{BATCH_SIZE}_ep{EPOCHS}"
    return folder / f"{name}.csv", folder / f"{name}_confusion.json"

# Load every simulation into memory once (so each seed doesn't re-read DuckDB)
def load_simulations(con, feature_cols):
    # ORDER BY so the list of simulations is in the same order every run
    sims = con.sql("""
        SELECT filename, yaw_misalignment_deg AS yaw
        FROM simulations
        GROUP BY filename, yaw_misalignment_deg
        ORDER BY filename
    """).df()
    sims["label"] = sims["yaw"].map(config.YAW_TO_CLASS_IDX)

    columns_sql = ", ".join(f'"{c}"' for c in feature_cols)
    data = {}
    for i, filename in enumerate(sims["filename"]):
        df = con.sql(f'''
            SELECT {columns_sql} FROM simulations
            WHERE filename = '{filename}' ORDER BY "Time_[s]"
        ''').df()
        data[filename] = df.to_numpy(dtype=np.float32)
        if (i + 1) % 200 == 0:
            print(f"  loaded {i + 1} / {len(sims)} simulations")
    return sims, data


# Split, scale, window (same logic as cnn.py, but the split depends on the seed)
def split_simulations(sims, seed):
    # pull out the test set first, then split what's left into train/val
    train_val, test = train_test_split(
        sims, test_size=config.TEST_FRAC,
        stratify=sims["label"], random_state=seed,
    )
    val_size = config.VAL_FRAC / (config.TRAIN_FRAC + config.VAL_FRAC)
    train, val = train_test_split(
        train_val, test_size=val_size,
        stratify=train_val["label"], random_state=seed,
    )
    return train["filename"].tolist(), val["filename"].tolist(), test["filename"].tolist()


def get_min_max(data, train_files):
    # min/max from the TRAIN simulations only, so val/test never influence scaling
    mins = np.min([data[f].min(axis=0) for f in train_files], axis=0)
    maxs = np.max([data[f].max(axis=0) for f in train_files], axis=0)
    flat = maxs == mins
    maxs[flat] = mins[flat] + 1  # avoid divide-by-zero on a column that never changes
    return mins, maxs


def make_windows(data, label_of, files, mins, maxs):
    window_size = config.WINDOW_SIZE
    step = int(window_size * (1 - config.WINDOW_OVERLAP))  # 300 rows

    windows = []
    labels = []
    for filename in files:
        scaled = (data[filename] - mins) / (maxs - mins) * 2 - 1
        start = 0
        while start + window_size <= len(scaled):
            windows.append(scaled[start:start + window_size])
            labels.append(label_of[filename])
            start += step

    return np.stack(windows), np.array(labels)

# One full run for one seed
def run_one_seed(seed, sims, data, label_of, num_features):
    start_time = time.time()

    train_files, val_files, test_files = split_simulations(sims, seed)
    mins, maxs = get_min_max(data, train_files)
    X_train, y_train = make_windows(data, label_of, train_files, mins, maxs)
    X_val, y_val = make_windows(data, label_of, val_files, mins, maxs)
    X_test, y_test = make_windows(data, label_of, test_files, mins, maxs)

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)   # seeds python, numpy and tensorflow together
    model = build_model(num_features)
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        verbose=0,
    )

    y_pred = np.argmax(model.predict(X_test, batch_size=256, verbose=0), axis=1)

    classes = list(range(len(config.YAW_CLASSES)))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=classes, average=None, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=classes)

    row = {
        "seed": seed,
        "test_accuracy": float((y_pred == y_test).mean()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "final_train_accuracy": float(history.history["accuracy"][-1]),
        "final_val_accuracy": float(history.history["val_accuracy"][-1]),
        "final_val_loss": float(history.history["val_loss"][-1]),
        "minutes": (time.time() - start_time) / 60,
    }
    for i, yaw in enumerate(config.YAW_CLASSES):
        row[f"recall_{yaw}"] = float(recall[i])
        row[f"precision_{yaw}"] = float(precision[i])
    return row, cm


# Saving + summary
def save_run(row, cm, csv_path, json_path):
    new_row = pd.DataFrame([row])
    if csv_path.exists():
        table = pd.concat([pd.read_csv(csv_path), new_row], ignore_index=True)
    else:
        table = new_row
    table.to_csv(csv_path, index=False)

    matrices = json.loads(json_path.read_text()) if json_path.exists() else {}
    matrices[str(row["seed"])] = cm.tolist()
    json_path.write_text(json.dumps(matrices, indent=1))


def print_summary(csv_path):
    table = pd.read_csv(csv_path)
    n = len(table)
    print("\n" + "=" * 70)
    print(f"SUMMARY OVER {n} SEEDS  (batch size {BATCH_SIZE}, {EPOCHS} epochs)")
    print("=" * 70)

    for column in ["test_accuracy", "macro_f1"]:
        values = table[column]
        mean, std = values.mean(), values.std()
        line = (f"{column}: mean {mean:.4f}  std {std:.4f}  "
                f"min {values.min():.4f}  max {values.max():.4f}")
        if n > 1 and std > 0:
            low, high = stats.t.interval(0.95, n - 1, loc=mean, scale=stats.sem(values))
            line += f"  95% CI [{low:.4f}, {high:.4f}]"
        print(line)

    print("\nPer-class recall (mean +/- std across seeds):")
    for yaw in config.YAW_CLASSES:
        values = table[f"recall_{yaw}"]
        print(f"  {yaw:>4} deg: {values.mean():.4f} +/- {values.std():.4f}")

    print(f"\nPer-seed results saved to {csv_path}")


# Main
def main():
    csv_path, json_path = results_paths()

    done = set(pd.read_csv(csv_path)["seed"]) if csv_path.exists() else set()
    seeds = [s for s in range(FIRST_SEED, FIRST_SEED + N_SEEDS) if s not in done]
    if done:
        print(f"{len(done)} seeds already finished, {len(seeds)} left")
    if not seeds:
        print_summary(csv_path)
        return

    con = duckdb.connect(config.DUCKDB_FILE, read_only=True)
    feature_cols = get_feature_columns(con)
    print(f"{len(feature_cols)} feature columns")

    print("Loading all simulations into memory (one time, takes a minute)...")
    sims, data = load_simulations(con, feature_cols)
    con.close()
    label_of = dict(zip(sims["filename"], sims["label"]))

    for k, seed in enumerate(seeds, start=1):
        row, cm = run_one_seed(seed, sims, data, label_of, len(feature_cols))
        save_run(row, cm, csv_path, json_path)
        print(f"[{k}/{len(seeds)}] seed {seed}: test accuracy {row['test_accuracy']:.4f} "
              f"({row['minutes']:.1f} min)")

    print_summary(csv_path)


if __name__ == "__main__":
    main()