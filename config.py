"""
Shared config for the Senior Capstone Project pipeline.
Import this from DB Extraction / Data Visualization / Model modules so every
stage agrees on paths and parameters — change something once, here, rather
than hunting through multiple files.
"""

# Paths
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent  # folder containing this config.py

DATABASE_ROOT = r"C:\Users\milka\Downloads\SrResearch\Database\Database"  # raw parquet files
DUCKDB_FILE = str(PROJECT_ROOT / "wind_turbine_eda.duckdb")   # built by DB Extraction
TENSOR_OUTPUT_DIR = str(PROJECT_ROOT / "data" / "tensors")    # built by Model/build_dataset.py
RESULTS_DIR = str(PROJECT_ROOT / "results")                   # built by Model/train_cnn.py

# Filename parsing
# Real filenames look like: YM5_WS9ms_TI8_S115.parquet
import re
FILENAME_PATTERN = re.compile(r"YM(-?\d+)_WS(\d+)ms_TI(\d+)_S(\d+)\.parquet")

# Simulation parameters
TIMESTEPS_PER_SIM = 6001          # 600s usable data @ 10Hz, after 300s transient trim plus 1 millisecond 300-900
YAW_CLASSES = [-10, -5, 0, 5, 10]
YAW_TO_CLASS_IDX = {yaw: i for i, yaw in enumerate(YAW_CLASSES)}

# Windowing - Model
WINDOW_SIZE = 600           # rows per window (60s @ 10Hz)
WINDOW_OVERLAP = 0.5        # 50% overlap -> stride 300 -> 19 windows/sim

# Split - model
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15
RANDOM_STATE = 42

# Columns removed before building the feature tensor
DROP_COLUMNS = {
    "Time_[s]",  # index, not a sensor signal
    # wind velocity at the rotor
    "Wind1VelX_[m/s]", "Wind1VelY_[m/s]", "Wind1VelZ_[m/s]",
}
    #Varibales that arent part of turbine sensor reading but rather simulation
    # "Wind1VelX_[m/s]",
    # "Wind1VelY_[m/s]",
    # "Wind1VelZ_[m/s]"


# SCADA channels measured on real wind farms
# Ensure the channels are the correct ones to model when True
ADVISOR_FEATURES = [
    "YawBrFyp_[kN]",
    "TwrBsMxt_[kN-m]",
]

USE_ADVISOR_FEATURES_ONLY = True