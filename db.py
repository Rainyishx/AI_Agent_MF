"""
Data layer for the SMT_0415 parquet dataset.

Each file is one cutting cycle: SIM_SMT_cycle<idx>_<YYYYMMDD>_<HHMMSS>.parquet
Two tools run on the same machine: 301 and 502 (see tool_number column).

DuckDB queries the parquet files in place (read_parquet) instead of loading
the dataset into memory - only the columns/row-groups a query touches get
read, with predicate pushdown on WHERE clauses. Since the date/cycle is
encoded in the filename, callers narrow the glob to just the relevant
file(s) before querying instead of scanning every cycle file every time.
"""
import glob
import os
import re
import zipfile
from datetime import datetime, timedelta

import duckdb
import pandas as pd

DEFAULT_DATA_DIR = os.path.join(os.path.dirname(__file__), "SMT_0415")
TABLE = "readings"

TOOL_NUMBERS = [301, 502]

# Columns worth plotting/querying as "sensor data" - excludes pure metadata
# (timestamps, tool_number, cycle_* bookkeeping), which is used to filter/
# label queries rather than picked as a "data type" by the user.
SENSOR_COLUMNS = [
    "x_g", "y_g", "z_g", "temp_c", "macro_val", "act_feedrate", "spindle_rpm",
    "abs_axis1", "mach_axis1", "rel_axis1", "dist_axis1",
    "abs_axis2", "mach_axis2", "rel_axis2", "dist_axis2",
    "aut", "run", "alarm", "emg", "program_no",
    "dyn_alarm_bits", "dyn_prgnum", "dyn_prgmnum", "dyn_seqnum",
]

SENSOR_COLUMN_CATEGORIES = {
    "acceleration data": ["x_g", "y_g", "z_g"],
    "temperature data": ["temp_c"],
    "machine macro data": ["macro_val"],
    "feed & spindle data": ["act_feedrate", "spindle_rpm"],
    "axis 1 position data": ["abs_axis1", "mach_axis1", "rel_axis1", "dist_axis1"],
    "axis 2 position data": ["abs_axis2", "mach_axis2", "rel_axis2", "dist_axis2"],
    "machine status / alarm flags": ["aut", "run", "alarm", "emg", "program_no"],
    "dynamic controller state": ["dyn_alarm_bits", "dyn_prgnum", "dyn_prgmnum", "dyn_seqnum"],
}

SCHEMA_DESCRIPTION = f"""
View: {TABLE}  (backed by a folder of per-cycle parquet files, one row per sensor sample)
Columns:
  - ts_epoch INTEGER          -- row timestamp, unix epoch seconds (UTC) - use this for time filters
  - ts_utc TEXT                -- row timestamp, human-readable UTC string
  - x_g, y_g, z_g REAL          -- accelerometer readings (g)
  - temp_c REAL                 -- temperature, Celsius
  - macro_val REAL              -- machine macro variable value
  - tool_number INTEGER         -- which cutting tool was active: 301 or 502
  - aut, run, alarm, emg INTEGER  -- machine status / alarm flags
  - program_no INTEGER
  - dyn_alarm_bits, dyn_prgnum, dyn_prgmnum, dyn_seqnum -- dynamic controller state
  - act_feedrate REAL            -- actual feedrate
  - spindle_rpm REAL             -- spindle speed
  - abs_axis1, mach_axis1, rel_axis1, dist_axis1 REAL  -- axis 1 position readings
  - abs_axis2, mach_axis2, rel_axis2, dist_axis2 REAL  -- axis 2 position readings
  - cycle_idx INTEGER            -- which cutting cycle this row belongs to
  - cycle_start_utc, cycle_stop_utc TEXT  -- cycle boundaries
  - cycle_duration_sec REAL
  - cycle_valid BOOLEAN
  - cycle_invalid_reasons TEXT

IMPORTANT: always filter time using ts_epoch (integer comparison), never parse
or compare ts_utc as a string - its exact format on disk isn't guaranteed.
"""


def _data_dir() -> str:
    # Read lazily so tests/deployments can point this at a different folder
    # via env var without reloading the module.
    return os.environ.get("SMT_DATA_DIR", DEFAULT_DATA_DIR)


def _parquet_glob() -> str:
    return os.path.join(_data_dir(), "*.parquet")


def _filenames():
    return sorted(glob.glob(_parquet_glob()))


FNAME_RE = re.compile(r"cycle(\d+)_(\d{8})_(\d{6})")


def ensure_extracted():
    """Extract SMT_ZIP_PATH into the data dir once, if it isn't populated
    yet. For a genuinely large archive, do this manually ahead of time
    instead - this is a dev convenience, not something to run every deploy."""
    data_dir = _data_dir()
    if os.path.isdir(data_dir) and glob.glob(os.path.join(data_dir, "*.parquet")):
        return
    zip_path = os.environ.get("SMT_ZIP_PATH")
    if zip_path and os.path.exists(zip_path):
        os.makedirs(data_dir, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(data_dir)


def init_db(force: bool = False):
    """No data generation here - the parquet files are the source of truth.
    Just verify they're reachable."""
    ensure_extracted()
    if not _filenames():
        raise FileNotFoundError(
            f"No parquet files found at {_parquet_glob()}. Set the SMT_DATA_DIR "
            f"env var to the extracted SMT_0415 folder (or SMT_ZIP_PATH to the "
            f"zip, for local/dev auto-extraction)."
        )


def _connect():
    con = duckdb.connect(database=":memory:")
    mem_limit = os.environ.get("DUCKDB_MEMORY_LIMIT")
    if mem_limit:
        con.execute(f"PRAGMA memory_limit='{mem_limit}'")
    return con


def _dates_in_range(start_time: str, end_time: str):
    start_dt = datetime.strptime(start_time, "%Y-%m-%d %H:%M:%S")
    end_dt = datetime.strptime(end_time, "%Y-%m-%d %H:%M:%S")
    dates, d = [], start_dt.date()
    while d <= end_dt.date():
        dates.append(d.strftime("%Y%m%d"))
        d += timedelta(days=1)
    return dates


def glob_patterns_for_range(start_time: str, end_time: str):
    """Narrow the file set to the requested date(s), using the date embedded
    in the filename - avoids DuckDB opening cycle files outside the window."""
    dates = _dates_in_range(start_time, end_time)
    data_dir = _data_dir()
    patterns = [os.path.join(data_dir, f"SIM_SMT_cycle*_{d}_*.parquet") for d in dates]
    if not any(glob.glob(p) for p in patterns):
        return [_parquet_glob()]  # filenames don't match the expected convention - fall back
    return patterns


def glob_patterns_for_cycles(cycle_start: int, cycle_end: int = None):
    """Narrow to exact files for a cycle number/range - more precise than
    date-based narrowing since cycle_idx pins down the exact filename(s)."""
    cycle_end = cycle_end if cycle_end is not None else cycle_start
    data_dir = _data_dir()
    patterns = [
        os.path.join(data_dir, f"SIM_SMT_cycle{idx:04d}_*.parquet")
        for idx in range(int(cycle_start), int(cycle_end) + 1)
    ]
    if not any(glob.glob(p) for p in patterns):
        return [_parquet_glob()]
    return patterns


def run_query(sql: str, glob_patterns=None) -> pd.DataFrame:
    """Run SQL against the parquet dataset via a DuckDB view named `readings`.
    Pass glob_patterns (see glob_patterns_for_range/_cycles) to restrict which
    files get opened at all."""
    patterns = glob_patterns or [_parquet_glob()]
    pattern_sql = "[" + ", ".join("'" + p.replace("'", "''") + "'" for p in patterns) + "]"

    con = _connect()
    try:
        con.execute(f"""
            CREATE OR REPLACE VIEW {TABLE} AS
            SELECT * FROM read_parquet({pattern_sql}, union_by_name=true)
        """)
        df = con.execute(sql).fetchdf()
    finally:
        con.close()
    return df


def known_tools():
    return TOOL_NUMBERS


def _fname_stamp_to_dt(stamp: str) -> str:
    date_part, time_part = stamp.split("_")
    return datetime.strptime(date_part + time_part, "%Y%m%d%H%M%S").strftime("%Y-%m-%d %H:%M:%S")


def data_summary() -> dict:
    """Cheap metadata for the LLM's context, derived entirely from filenames
    - no parquet content is read, so this is instant regardless of file size.
    Trade-off: the time range is only as good as the filename convention,
    not verified against actual row data."""
    files = _filenames()
    cycles, dates, stamps = [], set(), []
    for f in files:
        m = FNAME_RE.search(os.path.basename(f))
        if m:
            cycles.append(int(m.group(1)))
            dates.add(m.group(2))
            stamps.append(f"{m.group(2)}_{m.group(3)}")

    return {
        "tool_numbers": TOOL_NUMBERS,
        "cycle_index_range": [min(cycles), max(cycles)] if cycles else None,
        "num_cycle_files": len(files),
        "dataset_dates": sorted(dates),
        "dataset_time_range": (
            [_fname_stamp_to_dt(min(stamps)), _fname_stamp_to_dt(max(stamps))] if stamps else None
        ),
        "note": (
            "Each parquet file is one cutting cycle for one tool. Two tools tracked: "
            "301 and 502. A query can filter by either a time range or a cycle "
            "number/range. Row-level sensor detail lives inside each cycle's file - "
            "this summary is filename-derived only, not read from file contents."
        ),
    }