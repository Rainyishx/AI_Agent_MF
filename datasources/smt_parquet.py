"""
The original SMT_0415 CNC sensor dataset, now expressed as a DataSource
plugin instead of hardwired into agent.py. Reuses ParquetDuckDBDataSource
for the generic overview/schema/run_sql mechanics, and adds the one
genuinely dataset-specific concept: cycles per tool, with
check_cycle_anomaly baselining a cycle against that tool's own history.

To point this whole app at a *different* dataset with the same shape (one
row per timestamp across parquet files) but different columns, you don't
need to touch this file - instantiate ParquetDuckDBDataSource directly with
new config. This file exists because SMT_0415 additionally has the
cycle/tool_number grouping concept that a generic parquet dataset doesn't.
"""
import glob
import os
import re
import uuid
from datetime import datetime

import numpy as np
import pandas as pd

from datasources.parquet_duckdb import ParquetDuckDBDataSource, dates_in_range
from charting import chart_label, compare_dataframes

TOOL_NUMBERS = [301, 502]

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

SCHEMA_DESCRIPTION = """
View: readings  (backed by a folder of per-cycle parquet files, one row per sensor sample)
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
Always filter by tool_number for a single-tool question.
"""

FNAME_RE = re.compile(r"cycle(\d+)_(\d{8})_(\d{6})")

_BASELINE_STAT_AGGREGATES = {
    "mean": "avg({c})",
    "std": "stddev_samp({c})",
    "skewness": "skewness({c})",
    "kurtosis": "kurtosis({c})",
    "_sum_sq": "avg(power({c}, 2))",   # -> rms = sqrt(this)
    "_max_abs": "max(abs({c}))",        # -> crest_factor = max_abs / rms
    "_max": "max({c})",
    "_min": "min({c})",                 # -> peak_to_peak = max - min
}


class SMTParquetDataSource(ParquetDuckDBDataSource):
    def __init__(self):
        super().__init__(
            name="smt_parquet",
            data_dir_env="SMT_DATA_DIR",
            default_data_dir=os.path.join(os.path.dirname(os.path.dirname(__file__)), "SMT_0415"),
            table_name="readings",
            sensor_columns=SENSOR_COLUMNS,
            sensor_column_categories=SENSOR_COLUMN_CATEGORIES,
            schema_description=SCHEMA_DESCRIPTION,
            zip_path_env="SMT_ZIP_PATH",
            default_row_limit=50_000,
            vibration_columns=["x_g", "y_g", "z_g"],
            overview_hint=(
                "SMT_0415: CNC machine sensor data (vibration/temperature/feed/axis position/"
                "status) across two tools (301, 502), organized into per-tool cutting cycles."
            ),
        )

    # -- glob narrowing, cycle-aware -----------------------------------

    def _fname_stamp_to_dt(self, stamp: str) -> str:
        date_part, time_part = stamp.split("_")
        return datetime.strptime(date_part + time_part, "%Y%m%d%H%M%S").strftime("%Y-%m-%d %H:%M:%S")

    def glob_patterns_for_range(self, start_time: str, end_time: str):
        dates = dates_in_range(start_time, end_time)
        data_dir = self.data_dir()
        patterns = [os.path.join(data_dir, f"SIM_SMT_cycle*_{d}_*.parquet") for d in dates]
        if not any(glob.glob(p) for p in patterns):
            return [self._parquet_glob()]
        return patterns

    def glob_patterns_for_cycles(self, cycle_start: int, cycle_end: int = None):
        cycle_end = cycle_end if cycle_end is not None else cycle_start
        data_dir = self.data_dir()
        patterns = [
            os.path.join(data_dir, f"SIM_SMT_cycle{idx:04d}_*.parquet")
            for idx in range(int(cycle_start), int(cycle_end) + 1)
        ]
        if not any(glob.glob(p) for p in patterns):
            return [self._parquet_glob()]
        return patterns

    def narrow_glob_patterns(self, args: dict):
        if args.get("cycle_start") is not None:
            return self.glob_patterns_for_cycles(args["cycle_start"], args.get("cycle_end"))
        if args.get("start_time") and args.get("end_time"):
            return self.glob_patterns_for_range(args["start_time"], args["end_time"])
        return None

    def data_summary(self) -> dict:
        files = self._filenames()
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
                [self._fname_stamp_to_dt(min(stamps)), self._fname_stamp_to_dt(max(stamps))] if stamps else None
            ),
            "note": (
                "Each parquet file is one cutting cycle for one tool. Two tools tracked: 301 and "
                "502. A query can filter by either a time range or a cycle number/range. "
                "Row-level sensor detail lives inside each cycle's file - this summary is "
                "filename-derived only, not read from file contents."
            ),
        }

    # -- tool schema / dispatch / prompt --------------------------------

    def get_tools(self) -> list:
        tools = super().get_tools()
        for t in tools:
            if t["function"]["name"] == "run_sql":
                t["function"]["description"] += (
                    " Always include ts_epoch and tool_number in your SELECT list. For a human "
                    "time range, filter like: ts_epoch BETWEEN epoch(TIMESTAMP '2026-04-15 "
                    "02:00:00') AND epoch(TIMESTAMP '2026-04-15 02:10:00'). ALSO pass "
                    "start_time/end_time or cycle_start(+cycle_end) as separate arguments below, "
                    "matching your WHERE clause - this lets the system skip opening irrelevant "
                    "files instead of scanning the whole dataset."
                )
                t["function"]["parameters"]["properties"].update({
                    "start_time": {"type": "string", "description": "YYYY-MM-DD HH:MM:SS (UTC), if filtering by time range."},
                    "end_time": {"type": "string", "description": "YYYY-MM-DD HH:MM:SS (UTC), if filtering by time range."},
                    "cycle_start": {"type": "integer", "description": "If filtering by cycle number/range instead of time."},
                    "cycle_end": {"type": "integer", "description": "End of cycle range, if applicable."},
                })
        tools.append({"type": "function", "function": {
            "name": "check_cycle_anomaly",
            "description": (
                "Check whether a specific cycle looks statistically abnormal for a given tool, "
                "using that TOOL'S OWN HISTORY as the baseline - no user-specified baseline "
                "period needed. Computes per-cycle time-domain stats (mean/std/rms/crest_factor/"
                "kurtosis/skewness/peak_to_peak) across the tool's other valid cycles, z-scores "
                "the target cycle's stats against that population, and flags anything with |z| "
                ">= z_threshold (default 3.0). If the cycle IS flagged, it automatically fetches "
                "the target cycle plus the single most 'typical' historical cycle and generates "
                "the same time-series/FFT overlay charts and new-peak detection as compare_periods, "
                "with anomalous points marked. This is the preferred first step for 'is this cycle "
                "okay' questions - use compare_periods instead only when the user names two "
                "SPECIFIC periods/cycles to compare directly."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tool_number": {"type": "integer", "description": "301 or 502."},
                    "cycle_idx": {"type": "integer", "description": "The cycle to check."},
                    "columns": {
                        "type": "array", "items": {"type": "string"},
                        "description": "Defaults to ['x_g', 'y_g', 'z_g'] (vibration) if omitted.",
                    },
                    "z_threshold": {"type": "number", "description": "Flag threshold in standard deviations from the population mean. Default 3.0."},
                    "lookback_cycles": {"type": "integer", "description": "Limit the baseline population to this many cycles before cycle_idx, instead of using the tool's entire history."},
                },
                "required": ["tool_number", "cycle_idx"],
            },
        }})
        return tools

    def get_dispatch(self) -> dict:
        d = super().get_dispatch()
        d["check_cycle_anomaly"] = self._tool_check_cycle_anomaly
        return d

    def get_system_prompt_section(self) -> str:
        return super().get_system_prompt_section() + """
5. If the user is asking whether a specific cycle looks abnormal, wants to check for a fault, or
   is asking about vibration data (x_g/y_g/z_g) without specifying a comparison period themselves,
   call check_cycle_anomaly first - it builds its own statistical baseline from that tool's cycle
   history. If it flags the cycle, it already includes comparison charts with anomalous points
   marked - you don't need a separate compare_periods call. Only reach for compare_periods
   directly when the user names two SPECIFIC periods/cycles they want compared against each other.
"""

    # -- check_cycle_anomaly implementation -------------------------------

    def _per_cycle_stats(self, tool_number: int, columns: list, cycle_start=None, cycle_end=None) -> pd.DataFrame:
        select_parts = ["cycle_idx", "bool_and(coalesce(cycle_valid, true)) AS cycle_valid", "count(*) AS n_rows"]
        for col in columns:
            for stat, template in _BASELINE_STAT_AGGREGATES.items():
                select_parts.append(f"{template.format(c=col)} AS {stat}__{col}")

        sql = (
            f"SELECT {', '.join(select_parts)} FROM {self.table_name} "
            f"WHERE tool_number = {int(tool_number)} "
            f"GROUP BY cycle_idx ORDER BY cycle_idx"
        )
        glob_patterns = self.glob_patterns_for_cycles(cycle_start, cycle_end) if cycle_start is not None else None
        return self.run_query(sql, glob_patterns=glob_patterns)

    @staticmethod
    def _derive_cycle_stats(row: pd.Series, col: str) -> dict:
        rms = float(np.sqrt(row[f"_sum_sq__{col}"])) if pd.notna(row[f"_sum_sq__{col}"]) else None
        max_abs = row[f"_max_abs__{col}"]
        crest = float(max_abs / rms) if rms else None
        peak_to_peak = float(row[f"_max__{col}"] - row[f"_min__{col}"]) if pd.notna(row[f"_max__{col}"]) else None
        return {
            "mean": row.get(f"mean__{col}"),
            "std": row.get(f"std__{col}"),
            "rms": rms,
            "crest_factor": crest,
            "kurtosis": row.get(f"kurtosis__{col}"),
            "skewness": row.get(f"skewness__{col}"),
            "peak_to_peak": peak_to_peak,
        }

    def _tool_check_cycle_anomaly(self, session, args, turn_state):
        tool_number = args.get("tool_number")
        cycle_idx = args.get("cycle_idx")
        if tool_number is None or cycle_idx is None:
            return {"error": "tool_number and cycle_idx are both required."}

        columns = [c for c in (args.get("columns") or ["x_g", "y_g", "z_g"]) if c in self.sensor_columns]
        if not columns:
            return {"error": "No valid sensor columns given."}
        z_threshold = float(args.get("z_threshold") or 3.0)
        lookback_cycles = args.get("lookback_cycles")

        cycle_start = cycle_end = None
        if lookback_cycles:
            cycle_start = max(0, int(cycle_idx) - int(lookback_cycles))
            cycle_end = int(cycle_idx)

        try:
            per_cycle = self._per_cycle_stats(tool_number, columns, cycle_start, cycle_end)
        except Exception as e:
            return {"error": f"Failed to compute per-cycle baseline stats: {e}"}

        if per_cycle.empty or cycle_idx not in set(per_cycle["cycle_idx"]):
            return {"error": f"No data found for tool {tool_number}, cycle {cycle_idx}."}

        target_row = per_cycle[per_cycle["cycle_idx"] == cycle_idx].iloc[0]
        population = per_cycle[(per_cycle["cycle_idx"] != cycle_idx) & (per_cycle["cycle_valid"] == True)]  # noqa: E712
        population = population.set_index("cycle_idx", drop=False)

        if len(population) < 5:
            return {
                "error": (
                    f"Only {len(population)} other valid cycle(s) available for tool {tool_number} - "
                    "not enough history to compute a reliable statistical baseline (need at least 5). "
                    "Try a larger lookback_cycles, or omit it to use the whole dataset."
                )
            }

        per_column_results = {}
        cycle_flagged = False
        typicality = pd.Series(0.0, index=population["cycle_idx"])

        for col in columns:
            target_stats = self._derive_cycle_stats(target_row, col)
            pop_stats_per_cycle = population.apply(lambda r: self._derive_cycle_stats(r, col), axis=1)

            col_result = {}
            for stat_name, target_val in target_stats.items():
                pop_vals = pop_stats_per_cycle.apply(lambda d: d[stat_name]).dropna().astype(float)
                if target_val is None or pd.isna(target_val) or len(pop_vals) < 5:
                    continue
                pop_mean, pop_std = float(pop_vals.mean()), float(pop_vals.std())
                if not pop_std:
                    continue
                z = (float(target_val) - pop_mean) / pop_std
                flagged = abs(z) >= z_threshold
                cycle_flagged = cycle_flagged or flagged
                col_result[stat_name] = {
                    "target": round(float(target_val), 4),
                    "population_mean": round(pop_mean, 4),
                    "population_std": round(pop_std, 4),
                    "z_score": round(z, 2),
                    "flagged": flagged,
                }
                per_cycle_vals = pop_stats_per_cycle.apply(lambda d: d[stat_name])
                valid_idx = per_cycle_vals.dropna().index
                typicality.loc[valid_idx] += ((per_cycle_vals.loc[valid_idx].astype(float) - pop_mean) / pop_std) ** 2

            per_column_results[col] = col_result

        signals = turn_state.setdefault("signals", {})
        signals["checked_anomaly"] = True
        signals["anomaly_flagged"] = cycle_flagged
        signals["checked_tool_number"] = tool_number
        signals["checked_cycle_idx"] = cycle_idx

        result = {
            "tool_number": tool_number,
            "cycle_idx": cycle_idx,
            "population_size": int(len(population)),
            "z_threshold": z_threshold,
            "cycle_flagged_anomalous": cycle_flagged,
            "per_column": per_column_results,
            "note": (
                "z_score is (this cycle's value - population mean) / population std, computed "
                "across other valid cycles for this tool. flagged = |z_score| >= z_threshold. "
                "This is a statistical threshold, not a fixed engineering limit."
            ),
        }

        if not cycle_flagged:
            result["comparison_charts"] = "Not generated - cycle wasn't flagged, no anomaly to visualize."
            return result

        typical_cycle_idx = int(typicality.idxmin())
        select_cols = ", ".join(sorted(set(["ts_epoch", "tool_number", "cycle_idx"] + columns)))
        sql = f"SELECT {select_cols} FROM {self.table_name} WHERE tool_number = {int(tool_number)} AND cycle_idx = {{cid}}"

        try:
            df_baseline = self.run_query(sql.format(cid=typical_cycle_idx), glob_patterns=self.glob_patterns_for_cycles(typical_cycle_idx))
            df_target = self.run_query(sql.format(cid=cycle_idx), glob_patterns=self.glob_patterns_for_cycles(cycle_idx))
        except Exception as e:
            result["comparison_charts"] = f"Anomaly flagged, but fetching row-level data for charts failed: {e}"
            return result

        cache = session["query_cache"]
        baseline_query_id, target_query_id = uuid.uuid4().hex[:8], uuid.uuid4().hex[:8]
        cache[baseline_query_id], cache[target_query_id] = df_baseline, df_target
        max_cached = session.get("max_cached_queries", 8)
        for _ in range(max(0, len(cache) - max_cached)):
            del cache[next(iter(cache))]

        detail = compare_dataframes(df_baseline, df_target, columns, turn_state, mode="baseline_anomaly")
        result["reference_baseline_cycle_idx"] = typical_cycle_idx
        result["baseline_query_id"] = baseline_query_id
        result["target_query_id"] = target_query_id
        result["comparison"] = detail["comparison"]
        result["chart_added"] = detail["chart_added"]
        if detail["chart_added"]:
            signals["chart_shown"] = True
        return result