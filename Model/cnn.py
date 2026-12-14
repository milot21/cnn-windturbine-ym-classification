"""
Model / cnn.py

Builds and trains the 1D CNN described in the proposal to
classify wind turbine yaw misalignment from windowed simulation data.

Steps:
1. Split simulations into train/val/test, 70/15/15
2. Scale sensor columns to -1..1 using train data only
3. Cut each simulation into 600-row windows, 50% overlap
4. Build and train a 1D CNN
5. Evaluate on the test simulations: accuracy, confusion matrix, precision/recall
"""

import sys
import json
from pathlib import Path
from datetime import datetime

import duckdb
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

# Step 1: split simulations into train / val / test
def split_simulations(con):
    # one row per simulation, with its yaw label
    sims = con.sql("""
        SELECT filename, yaw_misalignment_deg
        FROM simulations
        GROUP BY filename, yaw_misalignment_deg
    """).df()

    # pull out the test set first, then split what's left into train/val
    train_val, test = train_test_split(
        sims, test_size=config.TEST_FRAC,
        stratify=sims["yaw_misalignment_deg"], random_state=config.RANDOM_STATE,
    )
    val_size = config.VAL_FRAC / (config.TRAIN_FRAC + config.VAL_FRAC)
    train, val = train_test_split(
        train_val, test_size=val_size,
        stratify=train_val["yaw_misalignment_deg"], random_state=config.RANDOM_STATE,
    )

    print(f"train sims: {len(train)}, val sims: {len(val)}, test sims: {len(test)}")
    return train["filename"].tolist(), val["filename"].tolist(), test["filename"].tolist()


# Step 2: figure out which columns are sensor data, and scale them
# everything numeric except the label and the filename-parsed metadata
def get_feature_columns(con):
    schema = con.sql("DESCRIBE simulations").df()
    not_features = {"filename", "yaw_misalignment_deg", "wind_speed_ms",
                    "turbulence_intensity_pct", "random_seed"} | config.DROP_COLUMNS
    numeric_types = ["DOUBLE", "FLOAT", "BIGINT", "INTEGER"]
    columns = schema[schema["column_type"].isin(numeric_types)]["column_name"]
    cols = [c for c in columns if c not in not_features]

    if config.USE_ADVISOR_FEATURES_ONLY:
        # keep order, but only these channels
        cols = [c for c in cols if c in config.ADVISOR_FEATURES]
    return cols


def get_min_max(con, feature_cols, train_files):
    # min/max computed on the TRAIN simulations only, so we don't peek at
    # val/test before scaling (slide 9)
    file_list = ", ".join(f"'{f}'" for f in train_files)
    mins, maxs = [], []
    for col in feature_cols:
        row = con.sql(f'''
            SELECT MIN("{col}") AS lo, MAX("{col}") AS hi
            FROM simulations WHERE filename IN ({file_list})
        ''').df().iloc[0]
        mins.append(row["lo"])
        maxs.append(row["hi"])
    mins = np.array(mins, dtype=np.float32)
    maxs = np.array(maxs, dtype=np.float32)
    flat = maxs == mins
    maxs[flat] = mins[flat] + 1  # avoidS dividing by zero on a column that never changes
    return mins, maxs


def scale(data, mins, maxs):
    # smallest value seen in training data -> -1, largest -> 1
    return (data - mins) / (maxs - mins) * 2 - 1


# Step 3: cut each simulation into overlapping windows
def build_windows(con, filenames, feature_cols, mins, maxs):
    """Loads each simulation, scales it, and slices it into 600-row windows
    with 50% overlap. Returns one big array for the split passed in, called once per split (train/val/test)."""
    window_size = config.WINDOW_SIZE
    step = int(window_size * (1 - config.WINDOW_OVERLAP))  # 300 rows

    windows = []
    labels = []

    for filename in filenames:
        df = con.sql(f'''
            SELECT * FROM simulations WHERE filename = '{filename}' ORDER BY "Time_[s]"
        ''').df()

        yaw_angle = df["yaw_misalignment_deg"].iloc[0]
        label = config.YAW_TO_CLASS_IDX[yaw_angle]

        data = df[feature_cols].to_numpy(dtype=np.float32)
        data = scale(data, mins, maxs)

        start = 0
        while start + window_size <= len(data):
            windows.append(data[start:start + window_size])
            labels.append(label)
            start += step

    X = np.stack(windows)
    y = np.array(labels)
    return X, y


# Step 4: build the CNN
def build_model(num_features):
    num_classes = len(config.YAW_CLASSES)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(config.WINDOW_SIZE, num_features)),
        tf.keras.layers.Conv1D(32, kernel_size=7, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.Conv1D(64, kernel_size=5, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",  # labels are class indices (0-4), not one-hot
        metrics=["accuracy"],
    )
    return model


# Step 5: train, evaluate, save
def train_and_evaluate(X_train, y_train, X_val, y_val, X_test, y_test, batch_size, epochs):
    model = build_model(num_features=X_train.shape[2])

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=batch_size,
        epochs=epochs,
        verbose=2,
    )

    probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    class_names = [str(c) for c in config.YAW_CLASSES]
    report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    print(f"Test accuracy: {report['accuracy']:.4f}  (H1 target is >= 0.90)")
    print("Confusion matrix (rows = actual yaw angle, columns = predicted):")
    print(cm)

    save_results(model, history, report, cm, batch_size, epochs)
    return report, cm


def save_results(model, history, report, cm, batch_size, epochs):
    results_dir = Path(config.RESULTS_DIR)
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"bs{batch_size}_ep{epochs}_{stamp}"

    with open(results_dir / f"{run_name}.json", "w") as f:
        json.dump({
            "batch_size": batch_size,
            "epochs": epochs,
            "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
            "test_accuracy": report["accuracy"],
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
        }, f, indent=2)

    model.save(results_dir / f"{run_name}.keras")
    print(f"Saved model and results to {results_dir}")


# Main
BATCH_SIZE = 32
EPOCHS = 2 #used during testing


def main():
    con = duckdb.connect(config.DUCKDB_FILE, read_only=True)

    train_files, val_files, test_files = split_simulations(con)
    feature_cols = get_feature_columns(con)
    print(f"{len(feature_cols)} feature columns")

    mins, maxs = get_min_max(con, feature_cols, train_files)

    print("Building windows (this reads every simulation once per split)...")
    X_train, y_train = build_windows(con, train_files, feature_cols, mins, maxs)
    X_val, y_val = build_windows(con, val_files, feature_cols, mins, maxs)
    X_test, y_test = build_windows(con, test_files, feature_cols, mins, maxs)
    print(f"train: {X_train.shape}, val: {X_val.shape}, test: {X_test.shape}")


    train_and_evaluate(X_train, y_train, X_val, y_val, X_test, y_test, 32, 10)

    con.close()


if __name__ == "__main__":
    main()


# for batch_size in (16, 32, 64):
#     for epochs in (10, 20, 30):
#         train_and_evaluate(X_train, y_train, X_val, y_val, X_test, y_test, batch_size, epochs)
