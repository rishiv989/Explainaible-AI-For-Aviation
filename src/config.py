from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
RAW_CMAPSS_DIR = RAW_DATA_DIR / "CMaps"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
AUDIT_DIR = RESULTS_DIR / "audit_trails"
MODELS_DIR = PROJECT_ROOT / "models"

DEFAULT_WINDOW_SIZE = 30
FAILURE_THRESHOLD = 30
BASELINE_CYCLES = 20
COUNTERFACTUAL_DELTAS = (-0.2, -0.1, -0.05, 0.05, 0.1, 0.2)
DEFAULT_CMAPSS_SUBSET = "FD002"
HEALTHY_RUL_THRESHOLD = 60

DEFAULT_IMMEDIATE_MAINTENANCE_COST = 5000.0
DEFAULT_MONITORING_FLIGHT_COST = 1200.0
DEFAULT_DELAY_DISRUPTION_COST = 45000.0
DEFAULT_EMERGENCY_GROUNDING_COST = 200000.0
DEFAULT_RISK_BUFFER_COST = 15000.0

CMAPSS_COLUMN_NAMES = [
    "unit",
    "cycle",
    "setting1",
    "setting2",
    "setting3",
    *[f"s{i}" for i in range(1, 22)],
]

ALL_SENSOR_COLUMNS = [f"s{i}" for i in range(1, 22)]
LOW_VARIANCE_SENSOR_CANDIDATES = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]
INFORMATIVE_SENSORS = [
    "s2",
    "s3",
    "s4",
    "s7",
    "s8",
    "s9",
    "s11",
    "s12",
    "s13",
    "s14",
    "s15",
    "s17",
    "s20",
    "s21",
]

SUBSYSTEM_SENSOR_MAP = {
    "Thermal": ["s4", "s9", "s15"],
    "Hydraulic": ["s7", "s8", "s11"],
    "Compressor": ["s2", "s3", "s17"],
    "Turbine": ["s12", "s13", "s20"],
    "Brake": ["s14", "s21"],
    "LandingGear": ["s11", "s14"],
    "Exhaust": ["s15", "s21"],
}

PROPAGATION_EDGES = [
    ("Thermal", "Hydraulic"),
    ("Thermal", "Compressor"),
    ("Compressor", "Turbine"),
    ("Hydraulic", "Brake"),
    ("Hydraulic", "LandingGear"),
    ("Turbine", "Exhaust"),
]

ROLE_PROMPTS = {
    "pilot": "Write 2-3 short sentences in plain language focused on immediate action and operational safety.",
    "engineer": "Write 5-6 sentences with technical detail, top anomalies, likely root cause, and inspection guidance.",
    "regulator": "Write one formal paragraph with evidence trace, confidence, causal chain, and decision justification.",
}


def cmapss_paths(subset: str = DEFAULT_CMAPSS_SUBSET) -> dict[str, Path]:
    subset = subset.upper()
    return {
        "train": RAW_CMAPSS_DIR / f"train_{subset}.txt",
        "test": RAW_CMAPSS_DIR / f"test_{subset}.txt",
        "rul": RAW_CMAPSS_DIR / f"RUL_{subset}.txt",
    }


DEFAULT_MODEL_PATH = MODELS_DIR / "aeroxai_fd002.pt"
DEFAULT_METADATA_PATH = MODELS_DIR / "aeroxai_fd002_metadata.json"
DEFAULT_RUL_MODEL_PATH = MODELS_DIR / "aeroxai_fd002_rul.pt"
DEFAULT_RUL_METADATA_PATH = MODELS_DIR / "aeroxai_fd002_rul_metadata.json"
DEFAULT_DIGITAL_TWIN_PATH = MODELS_DIR / "aeroxai_fd002_digital_twin.pt"
DEFAULT_DIGITAL_TWIN_METADATA_PATH = MODELS_DIR / "aeroxai_fd002_digital_twin_metadata.json"
DEFAULT_PREPROCESSED_PATH = PROCESSED_DATA_DIR / "fd002_prepared.npz"
