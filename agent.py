import base64
import io
import json
import os
import uuid
import re

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from openai import OpenAI

from db import (
    run_query, known_tools, SCHEMA_DESCRIPTION, SENSOR_COLUMNS,
    SENSOR_COLUMN_CATEGORIES, data_summary, glob_patterns_for_range,
    glob_patterns_for_cycles, TABLE,
)
from analysis import (
    list_registry_for_prompt, run_registered_analysis,
    fft_analysis, infer_sample_rate_hz, boxplot_stats,
    run_custom_analysis, UnsafeCodeError,
)

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY") or "not-set",
)

MODEL = os.environ.get("OPENROUTER_MODEL", "openai/gpt-4o-mini")

VALID_COLUMNS = SENSOR_COLUMNS
DEFAULT_ROW_LIMIT = 50_000
CHART_ANALYSIS_TYPES = {"fft", "boxplot", "histogram"}


MAX_TOOL_ITERATIONS = 6      #hard stop on tool-call ping-pong within one turn
MAX_CACHED_QUERIES = 8       #per-session query_id -> DataFrame cache, oldest evicted first
MAX_HISTORY_MESSAGES = 60    #trimmed on whole-turn boundaries, see _trim_history

# session_id -> {"messages": [...raw OpenAI-style messages, no system prompt...], "query_cache": {query_id: DataFrame}}
sessions = {}


def get_session(session_id: str):
    if session_id not in sessions:
        sessions[session_id] = {"messages": [], "query_cache": {}}
    return sessions[session_id]


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(json|sql|python)?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text).strip()
    return text


def _json_safe(obj):
    """Round-trip through json.dumps(default=str) so numpy/pandas types
    (Timestamp, int64, etc.) in tool results never blow up serialization."""
    return json.loads(json.dumps(obj, default=str))


def _trim_history(messages: list, max_len: int) -> list:
    """Trim only at user-message boundaries so we never cut an assistant
    tool_calls message apart from the tool responses that answer it - doing
    that would produce an invalid message sequence on the next API call."""
    if len(messages) <= max_len:
        return messages
    user_idxs = [i for i, m in enumerate(messages) if m["role"] == "user"]
    for idx in user_idxs:
        if len(messages) - idx <= max_len:
            return messages[idx:]
    return messages[user_idxs[-1]:] if user_idxs else messages




def validate_sql(sql: str):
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

    if TABLE not in lowered:
        raise ValueError(f"Query must select from the '{TABLE}' view, not read files directly.")

    return True


def enforce_row_limit(sql: str, max_rows: int = DEFAULT_ROW_LIMIT) -> str:
    inner = sql.strip().rstrip(";")
    if re.search(r"\blimit\s+\d+", inner.lower()):
        return inner
    return f"SELECT * FROM ({inner}) AS _capped ORDER BY ts_epoch LIMIT {max_rows}"




def make_chart(df: pd.DataFrame, columns: list, tool_number) -> str:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ts = pd.to_datetime(df["ts_utc"]) if "ts_utc" in df.columns else pd.to_datetime(df["ts_epoch"], unit="s")
    for col in columns:
        if col in df.columns:
            ax.plot(ts, df[col], label=col, linewidth=1.0)

    ax.set_title(f"Tool {tool_number} — {', '.join(columns)}")
    ax.set_xlabel("Time")
    ax.set_ylabel(", ".join(columns))
    ax.legend()
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    return _fig_to_b64(fig)


def make_fft_chart(fft_result: dict, column: str) -> str:
    fig, ax = plt.subplots(figsize=(9, 4.0))
    ax.plot(fft_result["freqs"], fft_result["magnitude"], linewidth=1.0)
    if fft_result.get("dominant_frequency_hz") is not None:
        ax.axvline(fft_result["dominant_frequency_hz"], color="red", linestyle="--", alpha=0.6,
                   label=f"dominant: {fft_result['dominant_frequency_hz']:.2f} Hz")
        ax.legend()
    ax.set_title(f"{column} — frequency spectrum")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude")
    ax.grid(alpha=0.3)
    return _fig_to_b64(fig)


def make_boxplot_chart(values, column: str) -> str:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.boxplot(values, vert=True, patch_artist=True,
               boxprops=dict(facecolor="#8ecae6", alpha=0.7),
               medianprops=dict(color="#e63946", linewidth=1.5),
               flierprops=dict(marker="o", markersize=3, alpha=0.5))
    ax.set_title(f"{column} — boxplot")
    ax.set_ylabel(column)
    ax.set_xticks([])
    ax.grid(alpha=0.3, axis="y")
    return _fig_to_b64(fig)


def make_histogram_chart(values, column: str) -> str:
    fig, ax = plt.subplots(figsize=(9, 4.0))
    ax.hist(values, bins=min(50, max(10, len(values) // 20)), color="#8ecae6", edgecolor="white")
    ax.set_title(f"{column} — histogram")
    ax.set_xlabel(column)
    ax.set_ylabel("count")
    ax.grid(alpha=0.3, axis="y")
    return _fig_to_b64(fig)


def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")



#custom-analysis sandbox glue (code-gen + run_custom_analysis unchanged in analysis.py; this just wraps it for tool use).

def generate_custom_analysis_code(description: str, columns: list) -> str:
    system_prompt = f"""Write a short Python SCRIPT (top-level statements - not wrapped in a
function unless you want a helper function) that implements the requested analysis or chart.

Pre-bound and ready to use, don't import any of these:
- `data` - a dict mapping column name to a 1-D numpy array, with exactly these keys: {columns}
- `np` (numpy), `stats` (scipy.stats), `plt` (matplotlib.pyplot)

When you have an answer, assign it to a variable named `result`:
- A plain statistic/comparison/summary (a correlation coefficient, a difference between two
  columns, a count, etc.) -> result = a float, int, or a small flat dict of floats/ints/strings.
- A CHART/PLOT/HEATMAP was requested -> just draw it, e.g. `fig, ax = plt.subplots(); ax.imshow(...)`
  for a heatmap, or `ax.scatter(...)`, `ax.plot(...)`, etc. - don't call plt.savefig or plt.show,
  leave the figure open and it's captured automatically. `result` is optional if you're only
  drawing a chart; feel free to also set it to a small dict of the numbers you plotted.
- Both at once are fine - draw a chart AND assign `result` with the underlying numbers.

Rules:
- Don't import numpy/scipy/matplotlib again - they're already bound as above. No other imports,
  no file/network/system access, no exec/eval/open, no dunder attribute access.
- Feel free to define a helper function if that's the natural way to structure the computation
  (e.g. a function that builds a correlation matrix, called from the main script body).
- Convert numpy scalars to native Python (float(...), int(...)) before putting them in `result`.
- Output ONLY the script. No markdown fences, no explanation, no example usage."""

    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Requested analysis: {description}"},
        ],
        temperature=0,
    )
    return _strip_code_fence(resp.choices[0].message.content)


def attempt_custom_analysis(description: str, data: dict) -> dict:
    """Never raises - always returns something displayable. `data` is
    {column_name: np.ndarray}, one or more columns, row-aligned by the
    caller - see _tool_run_custom_code for why alignment matters for
    cross-column analyses like correlation."""
    try:
        code = generate_custom_analysis_code(description, list(data.keys()))
        result = run_custom_analysis(code, data)
    except UnsafeCodeError as e:
        return {"description": description, "ok": False, "error": f"Couldn't safely compute this: {e}"}
    except Exception as e:
        return {"description": description, "ok": False, "error": f"Computation failed: {e}"}

    chart_b64 = None
    if isinstance(result, dict) and "chart_base64" in result:
        chart_b64 = result.pop("chart_base64")

    return {"description": description, "result": result, "ok": True, "chart_base64": chart_b64}



# returns a small JSON-serializable dict, sent back to the model.


def _numeric_stats(df: pd.DataFrame, columns: list) -> dict:
    out = {}
    for col in columns:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue
        out[col] = {
            "min": round(float(series.min()), 4),
            "max": round(float(series.max()), 4),
            "mean": round(float(series.mean()), 4),
            "std": round(float(series.std()), 4) if len(series) > 1 else 0.0,
            "count": int(series.count()),
        }
    return out


def _tool_get_dataset_overview(session, args, turn_state):
    return data_summary()


def _tool_get_schema(session, args, turn_state):
    return {
        "schema_description": SCHEMA_DESCRIPTION,
        "sensor_columns": SENSOR_COLUMNS,
        "sensor_column_categories": SENSOR_COLUMN_CATEGORIES,
        "known_tool_numbers": known_tools(),
    }


def _tool_get_available_analyses(session, args, turn_state):
    return {
        "registry": list_registry_for_prompt(),
        "chart_analyses": sorted(CHART_ANALYSIS_TYPES),
        "note": "For anything not listed here, use run_custom_code with a plain-language description.",
    }


def _tool_run_sql(session, args, turn_state):
    sql = (args.get("sql") or "").strip()
    try:
        validate_sql(sql)
    except ValueError as e:
        return {"error": str(e)}

    sql_capped = enforce_row_limit(sql)

    if args.get("cycle_start") is not None:
        glob_patterns = glob_patterns_for_cycles(args["cycle_start"], args.get("cycle_end"))
    elif args.get("start_time") and args.get("end_time"):
        glob_patterns = glob_patterns_for_range(args["start_time"], args["end_time"])
    else:
        glob_patterns = None  #falls back to the full glob inside run_query

    try:
        df = run_query(sql_capped, glob_patterns=glob_patterns)
    except Exception as e:
        return {"error": f"Query failed: {e}"}

    query_id = uuid.uuid4().hex[:8]
    cache = session["query_cache"]
    cache[query_id] = df
    if len(cache) > MAX_CACHED_QUERIES:
        del cache[next(iter(cache))]  #evict oldest

    turn_state["queries"].append({"sql": sql_capped, "row_count": int(len(df))})

    numeric_cols = [c for c in df.columns if c in VALID_COLUMNS]

  
    chart_added = False
    if numeric_cols and not df.empty and "ts_epoch" in df.columns:
        tool_number = df["tool_number"].iloc[0] if "tool_number" in df.columns else "?"
        turn_state["charts"].append({
            "title": f"Tool {tool_number} — {', '.join(numeric_cols)}",
            "base64": make_chart(df, numeric_cols, tool_number),
        })
        chart_added = True

    return {
        "query_id": query_id,
        "row_count": int(len(df)),
        "columns": list(df.columns),
        "preview_first_5_rows": _json_safe(df.head(5).to_dict(orient="records")) if not df.empty else [],
        "summary_stats": _numeric_stats(df, numeric_cols),
        "chart_added": chart_added,
        "note": (
            "The raw time-series chart for these sensor column(s) was already rendered "
            "automatically - don't call make_chart again for the same columns/query_id. Only use "
            "make_chart if you specifically need a different view (a subset of these columns, or "
            "re-charting a different query_id). Full result is cached under query_id - reference "
            "it in run_analysis/run_custom_code rather than re-querying."
        ),
    }


def _tool_run_analysis(session, args, turn_state):
    df = session["query_cache"].get(args.get("query_id"))
    if df is None:
        return {"error": "Unknown or expired query_id - call run_sql again."}
    column = args.get("column")
    if column not in df.columns:
        return {"error": f"Column '{column}' isn't in that query result. Columns: {list(df.columns)}"}
    values = pd.to_numeric(df[column], errors="coerce").dropna().to_numpy()
    if len(values) == 0:
        return {"error": f"No numeric data in column '{column}' for that result."}

    name = (args.get("analysis") or "").strip().lower()

    if name == "fft":
        if "ts_epoch" not in df.columns:
            return {"error": "FFT needs ts_epoch in the query result - include it in your SELECT and re-run run_sql."}
        sample_rate = infer_sample_rate_hz(df["ts_epoch"].to_numpy())
        result = fft_analysis(values, sample_rate)
        if not result:
            return {"error": "Not enough samples for FFT."}
        turn_state["charts"].append({
            "title": f"{column} — frequency spectrum",
            "base64": make_fft_chart(result, column),
        })
        return {"dominant_frequency_hz": result["dominant_frequency_hz"], "chart_added": True}

    if name == "boxplot":
        stats = boxplot_stats(values)
        turn_state["charts"].append({
            "title": f"{column} — boxplot",
            "base64": make_boxplot_chart(values, column),
        })
        return {**stats, "chart_added": True}

    if name == "histogram":
        turn_state["charts"].append({
            "title": f"{column} — histogram",
            "base64": make_histogram_chart(values, column),
        })
        return {"chart_added": True, "n": int(len(values))}

    val = run_registered_analysis(name, values)
    if val is None:
        return {"error": f"Unknown analysis '{name}'. Call get_available_analyses, or use run_custom_code for anything else."}
    return {"result": val}


def _tool_run_custom_code(session, args, turn_state):
    df = session["query_cache"].get(args.get("query_id"))
    if df is None:
        return {"error": "Unknown or expired query_id - call run_sql again."}
    columns = [c for c in (args.get("columns") or []) if c in df.columns]
    if not columns:
        return {"error": f"None of the requested columns are in that query result. Columns: {list(df.columns)}"}


    sub = df[columns].apply(pd.to_numeric, errors="coerce").dropna(how="any")
    if sub.empty:
        return {"error": f"No rows with numeric data in all of {columns} at once for that result."}
    data = {col: sub[col].to_numpy() for col in columns}

    label = ", ".join(columns)
    outcome = attempt_custom_analysis(args.get("description") or "", data)
    if outcome.get("chart_base64"):
        turn_state["charts"].append({
            "title": f"{label} — {outcome['description']}"[:80],
            "base64": outcome.pop("chart_base64"),
        })
        outcome["chart_added"] = True
    else:
        outcome.pop("chart_base64", None)
    return outcome


def _tool_make_chart(session, args, turn_state):
    df = session["query_cache"].get(args.get("query_id"))
    if df is None:
        return {"error": "Unknown or expired query_id - call run_sql again."}
    columns = [c for c in (args.get("columns") or []) if c in df.columns]
    if not columns:
        return {"error": f"None of the requested columns are in that query result. Columns: {list(df.columns)}"}
    tool_number = df["tool_number"].iloc[0] if "tool_number" in df.columns and not df.empty else "?"
    turn_state["charts"].append({
        "title": f"Tool {tool_number} — {', '.join(columns)}",
        "base64": make_chart(df, columns, tool_number),
    })
    return {"chart_added": True, "columns": columns}


TOOL_DISPATCH = {
    "get_dataset_overview": _tool_get_dataset_overview,
    "get_schema": _tool_get_schema,
    "get_available_analyses": _tool_get_available_analyses,
    "run_sql": _tool_run_sql,
    "run_analysis": _tool_run_analysis,
    "run_custom_code": _tool_run_custom_code,
    "make_chart": _tool_make_chart,
}

TOOLS = [
    {"type": "function", "function": {
        "name": "get_dataset_overview",
        "description": (
            "Cheap, filename-derived facts about the dataset: which tool numbers exist, the "
            "cycle index range, number of cycle files, and covered dates/time range. Call this "
            "if you don't already know what's in the dataset - never assume."
        ),
        "parameters": {"type": "object", "properties": {}, "required": []},
    }},
    {"type": "function", "function": {
        "name": "get_schema",
        "description": (
            "The column schema of the `readings` view, the full sensor column list, and a "
            "human-friendly grouping of those columns by category. Call this before writing SQL "
            "if you don't already know the columns."
        ),
        "parameters": {"type": "object", "properties": {}, "required": []},
    }},
    {"type": "function", "function": {
        "name": "get_available_analyses",
        "description": "What run_analysis supports out of the box, so you know when to use it vs run_custom_code.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    }},
    {"type": "function", "function": {
        "name": "run_sql",
        "description": (
            "Run a SELECT query against the `readings` view. Returns a query_id plus a 5-row "
            "preview and per-column summary stats (min/max/mean/std/count) - not the full result, "
            "which can be huge. Reference query_id in run_analysis/run_custom_code to reuse this "
            "result without re-querying. If your SELECT includes sensor column(s) plus ts_epoch, "
            "a raw time-series chart of them is rendered and attached automatically - you don't "
            "need to (and shouldn't) call make_chart for that same view afterwards. Always include "
            "ts_epoch and tool_number in your SELECT list. For a human time range, filter like: "
            "ts_epoch BETWEEN epoch(TIMESTAMP '2026-04-15 02:00:00') AND epoch(TIMESTAMP '2026-04-15 02:10:00'). "
            "ALSO pass start_time/end_time or cycle_start(+cycle_end) as separate arguments below, "
            "matching your WHERE clause - this lets the system skip opening irrelevant files "
            "instead of scanning the whole dataset, which matters a lot at this data size."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "sql": {"type": "string", "description": "A single SELECT statement against `readings`."},
                "start_time": {"type": "string", "description": "YYYY-MM-DD HH:MM:SS (UTC), if filtering by time range."},
                "end_time": {"type": "string", "description": "YYYY-MM-DD HH:MM:SS (UTC), if filtering by time range."},
                "cycle_start": {"type": "integer", "description": "If filtering by cycle number/range instead of time."},
                "cycle_end": {"type": "integer", "description": "End of cycle range, if applicable."},
            },
            "required": ["sql"],
        },
    }},
    {"type": "function", "function": {
        "name": "run_analysis",
        "description": "Run a built-in analysis (see get_available_analyses) on a column from a previous run_sql result. Chart-type analyses (fft/boxplot/histogram) render and attach a chart automatically.",
        "parameters": {
            "type": "object",
            "properties": {
                "query_id": {"type": "string"},
                "column": {"type": "string"},
                "analysis": {"type": "string", "description": "e.g. 'rms', 'kurtosis', 'crest_factor', 'fft', 'boxplot', 'histogram'"},
            },
            "required": ["query_id", "column", "analysis"],
        },
    }},
    {"type": "function", "function": {
        "name": "run_custom_code",
        "description": (
            "For an analysis that ISN'T built-in - describe it in plain language and this writes "
            "and safely sandbox-runs a small numpy/scipy/matplotlib computation on one or more "
            "columns from a previous run_sql result. Rows are aligned across the given columns, so "
            "this is the right tool for cross-sensor analyses: correlation between two or more "
            "columns, a correlation-matrix heatmap across several sensors, a scatter of one column "
            "against another. (To compare two different TIME PERIODS rather than two columns, call "
            "run_sql once per period and compare the two results yourself - or run this once per "
            "query_id and compare its output.) Can produce a chart, drawn directly with matplotlib, "
            "as well as or instead of numbers."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query_id": {"type": "string"},
                "columns": {
                    "type": "array", "items": {"type": "string"},
                    "description": "One or more columns from that query result. For anything comparing/correlating across sensors, include all of them here.",
                },
                "description": {"type": "string", "description": "Plain-language description of the analysis/chart wanted."},
            },
            "required": ["query_id", "columns", "description"],
        },
    }},
    {"type": "function", "function": {
        "name": "make_chart",
        "description": (
            "Render a time-series line chart of one or more columns from a previous run_sql "
            "result. NOTE: run_sql already auto-charts the sensor columns it queried - only use "
            "this for a DIFFERENT view of already-fetched data: a subset of columns, or "
            "re-charting a query_id whose auto-chart isn't what's needed anymore."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query_id": {"type": "string"},
                "columns": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["query_id", "columns"],
        },
    }},
]

SYSTEM_PROMPT = """You are a conversational analyst.

You don't have this dataset's schema, tool numbers, or contents memorized - a deployment could
point at a completely different dataset. Always use the tools below to find out what's actually
there instead of guessing or carrying assumptions over from a different conversation.

Typical flow:
1. If you don't already know the dataset's tools/cycles/date range from earlier in this
   conversation, call get_dataset_overview.
2. If you don't already know the column schema, call get_schema before writing SQL.
3. Call run_sql to pull the rows you need - you write the SQL yourself against a view named
   `readings` (SELECT only). Always filter by tool_number and a time/cycle range, and always
   include ts_epoch in your SELECT list.
4. For real statistics beyond what you can eyeball (kurtosis, FFT, boxplot/histogram, custom
   signal processing), use run_analysis or run_custom_code - don't guess numbers. But for simple
   arithmetic on numbers you already have - a difference between two means, a percent change,
   which of two periods ran hotter - just compute it yourself; don't reach for a tool for that.
   run_sql can be called more than once (e.g. one call per time period) if a request needs
   comparing different slices of data - each gets its own query_id you can reference separately.
5. run_sql automatically renders a time-series chart of the sensor columns it fetched - you don't
   need to call anything extra for that. Only use make_chart if you specifically need a different
   view of already-fetched data (a subset of columns, or a different query_id).

Reply to the user in your own words, conversationally - there's no fixed format to follow. Be
concise but don't compress real findings into a rigid template; explain what you found the way a
helpful engineer would, not a report generator. If something's missing (which tool, which time
range, etc.) just ask naturally instead of listing every possible field.

This is a plain-text chat interface, not a markdown renderer - don't use markdown syntax like
**bold**, # headers, or numbered/bulleted lists with * or -. Write in plain sentences and
paragraphs instead; if you're listing several stats, weave them into prose or separate them with
line breaks and plain labels (e.g. "Mean: 20.78°C") rather than list markup.

Never state a tool number, column, or value you haven't actually verified via a tool this
conversation. Never write anything except SELECT statements. If a tool call errors, read the
error and adjust your next call rather than giving up.

"""


def handle_message(session_id: str, user_message: str) -> dict:
    session = get_session(session_id)
    session["messages"].append({"role": "user", "content": user_message})

    turn_state = {"charts": [], "queries": [], "tool_log": []}
    messages_for_api = [{"role": "system", "content": SYSTEM_PROMPT}] + session["messages"]
    final_text = None

    for _ in range(MAX_TOOL_ITERATIONS):
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages_for_api,
            tools=TOOLS,
            temperature=0.4,
        )
        msg = resp.choices[0].message

        if not msg.tool_calls:
            final_text = msg.content or "I'm not sure how to answer that - could you rephrase?"
            session["messages"].append({"role": "assistant", "content": final_text})
            break

        assistant_msg = {
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ],
        }
        session["messages"].append(assistant_msg)
        messages_for_api.append(assistant_msg)

        for tc in msg.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}

            fn = TOOL_DISPATCH.get(name)
            if fn is None:
                result = {"error": f"Unknown tool '{name}'"}
            else:
                try:
                    result = fn(session, args, turn_state)
                except Exception as e:
                    result = {"error": f"Tool failed: {e}"}

            turn_state["tool_log"].append({"tool": name, "args": args})
            tool_msg = {
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(_json_safe(result), default=str),
            }
            session["messages"].append(tool_msg)
            messages_for_api.append(tool_msg)
    else:
        final_text = "I ran into trouble finishing that - could you narrow down the request a bit?"
        session["messages"].append({"role": "assistant", "content": final_text})

    session["messages"] = _trim_history(session["messages"], MAX_HISTORY_MESSAGES)

    return {
        "reply": final_text,
        "charts": turn_state["charts"],
        "queries": turn_state["queries"],
        "tool_log": turn_state["tool_log"],
    }