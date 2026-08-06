"""
Generic "DuckDB queries a folder of parquet files" datasource.

This is the reusable base: point it at a different parquet dataset by
passing different config (data dir, table/view name, schema description,
"sensor"/queryable columns) and you get get_dataset_overview / get_schema /
run_sql tools for free, with the same SELECT-only validation, row capping,
and auto-charting behavior as the original SMT_0415 setup - no new tool
code needed for a same-shape dataset (one row per timestamp, one or more
parquet files).

For a dataset with genuinely different structure/concepts (e.g. per-entity
grouping like SMT's "cycles"), subclass this and add datasource-specific
tools on top - see smt_parquet.py.
"""
import glob
import os
import re
import uuid
import zipfile
from datetime import datetime, timedelta

import duckdb
import pandas as pd

from datasource import DataSource
from charting import (
    chart_label, numeric_stats, point_anomaly_mask_and_summary, make_chart,
    ANOMALY_Z_THRESH,
)


class ParquetDuckDBDataSource(DataSource):
    """
    Parameters
    ----------
    name: registry key, e.g. "smt_parquet".
    data_dir_env: env var pointing at the extracted parquet folder. Falls
        back to default_data_dir if unset.
    default_data_dir: default folder path (relative to this file's caller,
        or absolute).
    table_name: name of the DuckDB view queries run against.
    sensor_columns: queryable/plottable numeric columns (excludes pure
        metadata like timestamps/ids used only for filtering/labeling).
    sensor_column_categories: {category label: [columns]} for a
        human-friendly grouping shown to the model.
    schema_description: free-text schema block shown to the model via
        get_schema (include column names/types/meanings and any filtering
        gotchas, e.g. "always filter on ts_epoch not ts_utc").
    zip_path_env: optional env var pointing at a zip to auto-extract into
        data_dir on first use (dev convenience).
    default_row_limit: cap applied to any SELECT without its own LIMIT.
    """

    def __init__(self, name: str, data_dir_env: str, default_data_dir: str,
                 table_name: str, sensor_columns: list, sensor_column_categories: dict,
                 schema_description: str, zip_path_env: str = None,
                 default_row_limit: int = 50_000, overview_hint: str = "",
                 vibration_columns: list = None):
        self.name = name
        self.data_dir_env = data_dir_env
        self.default_data_dir = default_data_dir
        self.table_name = table_name
        self.sensor_columns = sensor_columns
        self.sensor_column_categories = sensor_column_categories
        self.schema_description = schema_description
        self.zip_path_env = zip_path_env
        self.default_row_limit = default_row_limit
        self._overview_hint = overview_hint
        # Optional: columns treated as "vibration data" for the purposes of
        # signaling a follow-up envelope-analysis suggestion. Dataset-
        # specific concept, empty by default - a dataset without vibration
        # sensors just never sets this signal.
        self.vibration_columns = vibration_columns or []

    # -- filesystem / DuckDB plumbing ----------------------------------

    def data_dir(self) -> str:
        return os.environ.get(self.data_dir_env, self.default_data_dir)

    def _parquet_glob(self) -> str:
        return os.path.join(self.data_dir(), "*.parquet")

    def _filenames(self):
        return sorted(glob.glob(self._parquet_glob()))

    def ensure_extracted(self):
        data_dir = self.data_dir()
        if os.path.isdir(data_dir) and glob.glob(os.path.join(data_dir, "*.parquet")):
            return
        zip_path = os.environ.get(self.zip_path_env) if self.zip_path_env else None
        if zip_path and os.path.exists(zip_path):
            os.makedirs(data_dir, exist_ok=True)
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(data_dir)

    def init(self):
        self.ensure_extracted()
        if not self._filenames():
            raise FileNotFoundError(
                f"No parquet files found at {self._parquet_glob()}. Set {self.data_dir_env} "
                f"to the extracted data folder"
                + (f" (or {self.zip_path_env} to a zip, for local/dev auto-extraction)." if self.zip_path_env else ".")
            )

    def _connect(self):
        con = duckdb.connect(database=":memory:")
        mem_limit = os.environ.get("DUCKDB_MEMORY_LIMIT")
        if mem_limit:
            con.execute(f"PRAGMA memory_limit='{mem_limit}'")
        return con

    def narrow_glob_patterns(self, args: dict):
        """Hook for narrowing which parquet files DuckDB opens, based on
        tool-call args (e.g. a time range). Default: no narrowing (open
        everything) - override in a subclass for a dataset where the
        relevant window can be inferred cheaply (e.g. date/id in the
        filename), which matters a lot once the dataset is large."""
        return None

    def run_query(self, sql: str, glob_patterns=None) -> pd.DataFrame:
        patterns = glob_patterns or [self._parquet_glob()]
        pattern_sql = "[" + ", ".join("'" + p.replace("'", "''") + "'" for p in patterns) + "]"
        con = self._connect()
        try:
            con.execute(f"""
                CREATE OR REPLACE VIEW {self.table_name} AS
                SELECT * FROM read_parquet({pattern_sql}, union_by_name=true)
            """)
            df = con.execute(sql).fetchdf()
        finally:
            con.close()
        return df

    def data_summary(self) -> dict:
        files = self._filenames()
        return {
            "num_files": len(files),
            "note": (
                f"Filename-derived overview for '{self.name}'. Call get_schema for column "
                "details before writing SQL."
            ),
        }

    # -- SQL safety ------------------------------------------------------

    def validate_sql(self, sql: str):
        lowered = sql.strip().lower()
        if not lowered.startswith("select"):
            raise ValueError("Query must be a single SELECT statement.")
        forbidden = [
            "insert ", "update ", "delete ", "drop ", "alter ", "attach ", "pragma ",
            "install ", "load ", "copy ", "export ", "read_parquet(", "read_csv(",
            "glob(", ";--", "--", ";",
        ]
        if any(f in lowered for f in forbidden):
            raise ValueError("Query contains disallowed keywords (writes, multiple statements, or direct file access).")
        if self.table_name not in lowered:
            raise ValueError(f"Query must select from the '{self.table_name}' view, not read files directly.")
        return True

    def enforce_row_limit(self, sql: str) -> str:
        inner = sql.strip().rstrip(";")
        if re.search(r"\blimit\s+\d+", inner.lower()):
            return inner
        order = " ORDER BY ts_epoch" if "ts_epoch" in inner.lower() else ""
        return f"SELECT * FROM ({inner}) AS _capped{order} LIMIT {self.default_row_limit}"

    # -- DataSource interface --------------------------------------------

    def get_overview_hint(self) -> str:
        return self._overview_hint or f"A dataset named '{self.name}' is available via SQL over a `{self.table_name}` view."

    def get_tools(self) -> list:
        return [
            {"type": "function", "function": {
                "name": "get_dataset_overview",
                "description": (
                    "Cheap, filename-derived facts about the dataset. Call this if you don't "
                    "already know what's in the dataset - never assume."
                ),
                "parameters": {"type": "object", "properties": {}, "required": []},
            }},
            {"type": "function", "function": {
                "name": "get_schema",
                "description": (
                    f"The column schema of the `{self.table_name}` view, the full queryable "
                    "column list, and a human-friendly grouping of those columns by category. "
                    "Call this before writing SQL if you don't already know the columns."
                ),
                "parameters": {"type": "object", "properties": {}, "required": []},
            }},
            {"type": "function", "function": {
                "name": "run_sql",
                "description": (
                    f"Run a SELECT query against the `{self.table_name}` view. Returns a "
                    "query_id plus a 5-row preview and per-column summary stats (min/max/mean/"
                    "std/count) - not the full result, which can be huge. Reference query_id in "
                    "run_analysis/run_custom_code/compare_periods to reuse this result without "
                    "re-querying. If your SELECT includes queryable column(s) plus ts_epoch, a "
                    "plain raw time-series chart is rendered and attached automatically - you "
                    "don't need to (and shouldn't) call make_chart for that same view afterwards. "
                    "It is NOT anomaly-highlighted by default; pass highlight_outliers=true only "
                    "when the user is specifically asking about anomalies/outliers/faults."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sql": {"type": "string", "description": f"A single SELECT statement against `{self.table_name}`."},
                        "highlight_outliers": {
                            "type": "boolean",
                            "description": (
                                "Set true only when the user explicitly asked to check for "
                                "anomalies/outliers/faults in this data. Marks statistically "
                                "flagged points in red on the chart. Leave false/omitted for a "
                                "plain 'show me the data' request - defaults to false."
                            ),
                        },
                    },
                    "required": ["sql"],
                },
            }},
        ]

    def get_dispatch(self) -> dict:
        return {
            "get_dataset_overview": self._tool_get_dataset_overview,
            "get_schema": self._tool_get_schema,
            "run_sql": self._tool_run_sql,
        }

    def get_system_prompt_section(self) -> str:
        return f"""
Dataset '{self.name}' (structured/SQL):
1. If you don't already know this dataset's contents from earlier in this conversation, call
   get_dataset_overview.
2. If you don't already know the column schema, call get_schema before writing SQL.
3. Call run_sql to pull the rows you need - a single SELECT against `{self.table_name}`. Always
   include ts_epoch in your SELECT list if you want a chart or time/frequency-domain analysis.
4. For general "what's the data like" questions, pull a representative window with run_sql (this
   auto-renders a plain raw time-series chart and gives you min/max/mean/std) and describe it in
   plain language - overall level and spread, any obvious trend.
5. Only pass highlight_outliers=true on run_sql (or call make_chart/run_analysis with anomaly
   highlighting) when the user is specifically asking about anomalies, outliers, or faults in this
   data - not on a plain "show me"/"what does this look like" request. Red dots on every chart by
   default is distracting and implies a problem that may not be there.
"""

    # -- tool implementations ---------------------------------------------

    def _tool_get_dataset_overview(self, session, args, turn_state):
        return self.data_summary()

    def _tool_get_schema(self, session, args, turn_state):
        return {
            "schema_description": self.schema_description,
            "queryable_columns": self.sensor_columns,
            "column_categories": self.sensor_column_categories,
        }

    def _tool_run_sql(self, session, args, turn_state):
        sql = (args.get("sql") or "").strip()
        try:
            self.validate_sql(sql)
        except ValueError as e:
            return {"error": str(e)}

        sql_capped = self.enforce_row_limit(sql)
        glob_patterns = self.narrow_glob_patterns(args)

        try:
            df = self.run_query(sql_capped, glob_patterns=glob_patterns)
        except Exception as e:
            return {"error": f"Query failed: {e}"}

        query_id = uuid.uuid4().hex[:8]
        cache = session["query_cache"]
        cache[query_id] = df
        max_cached = session.get("max_cached_queries", 8)
        if len(cache) > max_cached:
            del cache[next(iter(cache))]  # evict oldest

        turn_state["queries"].append({"sql": sql_capped, "row_count": int(len(df))})

        numeric_cols = [c for c in df.columns if c in self.sensor_columns]
        highlight_outliers = bool(args.get("highlight_outliers"))

        chart_added = False
        point_anomalies = {}
        if numeric_cols and not df.empty and "ts_epoch" in df.columns:
            anomaly_mask = None
            if highlight_outliers:
                anomaly_mask, point_anomalies = point_anomaly_mask_and_summary(df, numeric_cols)
            label = chart_label(df)
            turn_state["charts"].append({
                "title": f"{label} \u2014 {', '.join(numeric_cols)}" if label else ", ".join(numeric_cols),
                "base64": make_chart(df, numeric_cols, anomaly_mask=anomaly_mask),
            })
            chart_added = True

        signals = turn_state.setdefault("signals", {})
        signals["last_query_id"] = query_id
        signals["last_columns"] = numeric_cols
        signals["datasource"] = self.name
        if chart_added:
            signals["chart_shown"] = True
        if self.vibration_columns and set(self.vibration_columns) & set(numeric_cols):
            signals["vibration_queried"] = True
            if not df.empty and "tool_number" in df.columns and df["tool_number"].nunique() == 1:
                signals["last_tool_number"] = int(df["tool_number"].iloc[0])
            if not df.empty and "cycle_idx" in df.columns and df["cycle_idx"].nunique() == 1:
                signals["last_cycle_idx"] = int(df["cycle_idx"].iloc[0])

        return {
            "query_id": query_id,
            "row_count": int(len(df)),
            "columns": list(df.columns),
            "preview_first_5_rows": _json_safe(df.head(5).to_dict(orient="records")) if not df.empty else [],
            "summary_stats": numeric_stats(df, numeric_cols),
            "chart_added": chart_added,
            "highlight_outliers": highlight_outliers,
            "point_anomalies": point_anomalies,
            "note": (
                "The raw time-series chart was already rendered and attached automatically - "
                "don't call make_chart again for the same columns/query_id. "
                + (
                    f"point_anomalies gives, per column, how many points in this window were "
                    f"statistical outliers (|z-score| >= {ANOMALY_Z_THRESH:g} against this "
                    "window's own mean/std); those points are already colored red directly on "
                    "the line in the chart - describe them in plain language rather than "
                    "repeating the raw numbers."
                    if highlight_outliers else
                    "highlight_outliers was false, so this chart is plain/unhighlighted (no red "
                    "points) - re-run with highlight_outliers=true only if the user specifically "
                    "wants an anomaly/outlier check."
                )
                + " Full result is cached under query_id - reference it in run_analysis/"
                  "run_custom_code rather than re-querying."
            ),
        }


def _json_safe(obj):
    import json
    return json.loads(json.dumps(obj, default=str))


def dates_in_range(start_time: str, end_time: str, fmt: str = "%Y-%m-%d %H:%M:%S", stamp_fmt: str = "%Y%m%d"):
    """Shared helper for subclasses that narrow parquet globs by a date
    encoded in the filename (see smt_parquet.py)."""
    start_dt = datetime.strptime(start_time, fmt)
    end_dt = datetime.strptime(end_time, fmt)
    dates, d = [], start_dt.date()
    while d <= end_dt.date():
        dates.append(d.strftime(stamp_fmt))
        d += timedelta(days=1)
    return dates