import json
import re
import time
import uuid

import pandas as pd

from llm_provider import get_llm_provider, LLMProviderError
from config import ACTIVE_DATASOURCE_NAMES
import datasources  # noqa: F401 - import triggers datasource registration (see datasources/__init__.py)
from datasource import get_active_datasources

from analysis import (
    list_registry_for_prompt, run_registered_analysis, fft_analysis,
    infer_sample_rate_hz, boxplot_stats, envelope_analysis, run_custom_analysis,
    UnsafeCodeError,
)
from charting import (
    chart_label, point_anomaly_mask_and_summary, make_chart, make_fft_chart,
    make_boxplot_chart, make_histogram_chart, compare_dataframes, ANOMALY_Z_THRESH,
)

MAIN_LLM = get_llm_provider("main")
CODEGEN_LLM = get_llm_provider("codegen")

ACTIVE_DATASOURCES = get_active_datasources(ACTIVE_DATASOURCE_NAMES)

CHART_ANALYSIS_TYPES = {"fft", "boxplot", "histogram", "envelope"}

MAX_TOOL_ITERATIONS = 8  # bumped from 6 as a safety margin now that run_analysis batches - see below
MAX_CACHED_QUERIES = 8
MAX_HISTORY_MESSAGES = 30
MAX_REPLY_TOKENS = 900
MAX_CODEGEN_TOKENS = 900

# session_id -> {"messages": [...OpenAI-style messages, no system prompt...],
#                "query_cache": {query_id: DataFrame}, "max_cached_queries": int}
sessions = {}


def get_session(session_id: str):
    if session_id not in sessions:
        sessions[session_id] = {"messages": [], "query_cache": {}, "max_cached_queries": MAX_CACHED_QUERIES}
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
    """Trim only at user-message boundaries so an assistant tool_calls
    message never gets separated from the tool responses that answer it."""
    if len(messages) <= max_len:
        return messages
    user_idxs = [i for i, m in enumerate(messages) if m["role"] == "user"]
    for idx in user_idxs:
        if len(messages) - idx <= max_len:
            return messages[idx:]
    return messages[user_idxs[-1]:] if user_idxs else messages


# ---------------------------------------------------------------------------
# Custom-analysis code generation (uses the "codegen" LLM role - can be a
# different/cheaper model+provider than the main chat loop, see config.py).
# ---------------------------------------------------------------------------

def generate_custom_analysis_code(description: str, columns: list) -> str:
    system_prompt = f"""Write a short Python SCRIPT (top-level statements, or a helper function if
that's the natural structure) that implements the requested analysis or chart using matplotlib.

Pre-bound and ready to use, don't import any of these:
- `data` - a dict mapping column name to a 1-D numpy array, with exactly these keys: {columns}
- `np` (numpy), `stats` (scipy.stats), `plt` (matplotlib.pyplot)

You have normal Python available: loops, comprehensions, lambdas, classes, helper functions,
whatever the analysis naturally needs. The only restrictions: no imports beyond numpy/scipy/
matplotlib (already bound, don't re-import), no file/network/system access, no exec/eval/open,
no dunder attribute access.

When you have an answer, assign it to a variable named `result`:
- A plain statistic/comparison/summary -> result = a float, int, or a small flat dict of
  floats/ints/strings. Convert numpy scalars to native Python first.
- A CHART/PLOT was requested -> draw it directly (`fig, ax = plt.subplots(); ax.plot(...)`, etc.)
  and leave the figure open - it's captured automatically, don't call plt.savefig/show. If the
  analysis has a natural anomaly/outlier notion (e.g. points beyond some threshold), mark those
  points or regions on the chart (e.g. a red ax.scatter of the outlier indices, or ax.axvspan for
  a flagged region) rather than only plotting the raw series.
- Both at once are fine.

Output ONLY the script. No markdown fences, no explanation, no example usage."""

    resp = CODEGEN_LLM.chat(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Requested analysis: {description}"},
        ],
        tools=None,
        temperature=0,
        max_tokens=MAX_CODEGEN_TOKENS,
    )
    return _strip_code_fence(resp.content)


def attempt_custom_analysis(description: str, data: dict, label: str) -> dict:
    """Never raises - always returns something displayable."""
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


# ---------------------------------------------------------------------------
# Generic tools: dataset-agnostic - they operate on whatever DataFrame is
# sitting in session["query_cache"], regardless of which active datasource's
# run_sql (or future retrieval tool) put it there. This is what makes them
# reusable across datasources without modification.
# ---------------------------------------------------------------------------

def _tool_get_available_analyses(session, args, turn_state):
    return {
        "registry": list_registry_for_prompt(),
        "chart_analyses": sorted(CHART_ANALYSIS_TYPES),
        "envelope_analysis_note": (
            "envelope (Hilbert-transform demodulation) is specifically for early-stage bearing "
            "defect detection - it extracts the amplitude-modulation pattern riding on a "
            "structural resonance and reports its repetition rate. Best on vibration columns, "
            "optionally with a low_hz/high_hz band around the resonance region."
        ),
        "note": "For anything not listed here, use run_custom_code with a plain-language description.",
    }


def _run_one_analysis(name: str, df: pd.DataFrame, values, column: str, args: dict, turn_state: dict, signals: dict) -> dict:
    if name == "fft":
        if "ts_epoch" not in df.columns:
            return {"error": "FFT needs ts_epoch in the query result - include it in your SELECT and re-run."}
        sample_rate = infer_sample_rate_hz(df["ts_epoch"].to_numpy())
        result = fft_analysis(values, sample_rate)
        if not result:
            return {"error": "Not enough samples for FFT."}
        turn_state["charts"].append({
            "title": f"{column} \u2014 frequency spectrum",
            "base64": make_fft_chart(result, column, chart_label(df)),
        })
        signals["ran_fft"] = True
        signals["chart_shown"] = True
        return {"dominant_frequency_hz": result["dominant_frequency_hz"], "chart_added": True}

    if name == "envelope":
        if "ts_epoch" not in df.columns:
            return {"error": "Envelope analysis needs ts_epoch in the query result - include it in your SELECT and re-run."}
        sample_rate = infer_sample_rate_hz(df["ts_epoch"].to_numpy())
        low_hz, high_hz = args.get("low_hz"), args.get("high_hz")
        result = envelope_analysis(values, sample_rate, low_hz=low_hz, high_hz=high_hz)
        if not result:
            return {"error": "Not enough samples for envelope analysis."}
        from charting import make_envelope_chart
        turn_state["charts"].append({
            "title": f"{column} \u2014 envelope analysis",
            "base64": make_envelope_chart(result, column, chart_label(df)),
        })
        signals["ran_envelope"] = True
        signals["chart_shown"] = True
        return {
            "dominant_envelope_frequency_hz": result["dominant_envelope_frequency_hz"],
            "band_applied_hz": result["band_applied_hz"],
            "chart_added": True,
            "note": (
                "This is the fault repetition rate, not the vibration frequency itself. Compare it "
                "against known bearing fault-frequency formulas (BPFO/BPFI/BSF/FTF) if the user has "
                "the bearing geometry - otherwise report the Hz value and let them judge "
                "significance. If no low_hz/high_hz band was given, this ran unfiltered - a tighter "
                "band around the structural resonance usually gives a cleaner result."
            ),
        }

    if name == "boxplot":
        stats = boxplot_stats(values)
        turn_state["charts"].append({
            "title": f"{column} \u2014 boxplot",
            "base64": make_boxplot_chart(values, column, chart_label(df)),
        })
        signals["chart_shown"] = True
        return {**stats, "chart_added": True}

    if name == "histogram":
        turn_state["charts"].append({
            "title": f"{column} \u2014 histogram",
            "base64": make_histogram_chart(values, column, chart_label(df)),
        })
        signals["chart_shown"] = True
        return {"chart_added": True, "n": int(len(values))}

    val = run_registered_analysis(name, values)
    if val is None:
        return {"error": f"Unknown analysis '{name}'. Call get_available_analyses, or use run_custom_code for anything else."}
    return {"result": val}


def _tool_run_analysis(session, args, turn_state):
    df = session["query_cache"].get(args.get("query_id"))
    if df is None:
        return {"error": "Unknown or expired query_id - run a query tool again."}
    column = args.get("column")
    if column not in df.columns:
        return {"error": f"Column '{column}' isn't in that query result. Columns: {list(df.columns)}"}
    values = pd.to_numeric(df[column], errors="coerce").dropna().to_numpy()
    if len(values) == 0:
        return {"error": f"No numeric data in column '{column}' for that result."}

    # Accept either a single name ("analysis") or a batch ("analyses") -
    # batching multiple registry stats (mean/std/rms/kurtosis/...) on the
    # same column into ONE tool call instead of one call per stat matters a
    # lot given the iteration cap on the tool-calling loop.
    requested = args.get("analyses")
    if requested is None:
        requested = args.get("analysis")
    if isinstance(requested, str):
        requested = [requested]
    requested = [str(a).strip().lower() for a in (requested or []) if str(a).strip()]
    if not requested:
        return {"error": "Provide 'analyses' (a name, or a list of names to batch in one call) - call get_available_analyses if unsure what's available."}

    signals = turn_state.setdefault("signals", {})
    results = {name: _run_one_analysis(name, df, values, column, args, turn_state, signals) for name in requested}

    if len(requested) == 1:
        return results[requested[0]]  # keep the simple single-analysis shape when only one was asked for
    return {"results": results}


def _tool_run_custom_code(session, args, turn_state):
    df = session["query_cache"].get(args.get("query_id"))
    if df is None:
        return {"error": "Unknown or expired query_id - run a query tool again."}
    columns = [c for c in (args.get("columns") or []) if c in df.columns]
    if not columns:
        return {"error": f"None of the requested columns are in that query result. Columns: {list(df.columns)}"}

    # Row-align across all requested columns (drop a row if ANY selected
    # column is NaN there) - independent per-column dropna would desync the
    # arrays, silently corrupting anything that compares across columns.
    sub = df[columns].apply(pd.to_numeric, errors="coerce").dropna(how="any")
    if sub.empty:
        return {"error": f"No rows with numeric data in all of {columns} at once for that result."}
    data = {col: sub[col].to_numpy() for col in columns}

    label = ", ".join(columns)
    outcome = attempt_custom_analysis(args.get("description") or "", data, label)
    if outcome.get("chart_base64"):
        turn_state["charts"].append({
            "title": f"{label} \u2014 {outcome['description']}"[:80],
            "base64": outcome.pop("chart_base64"),
        })
        outcome["chart_added"] = True
    else:
        outcome.pop("chart_base64", None)
    turn_state.setdefault("signals", {})["ran_custom"] = True
    if outcome.get("chart_added"):
        turn_state["signals"]["chart_shown"] = True
    return outcome


def _tool_compare_periods(session, args, turn_state):
    cache = session["query_cache"]
    df_a = cache.get(args.get("query_id_a"))
    df_b = cache.get(args.get("query_id_b"))
    if df_a is None or df_b is None:
        return {"error": "Unknown or expired query_id for period A and/or period B - run a query tool for both periods first (one call each)."}

    if "ts_epoch" not in df_a.columns or "ts_epoch" not in df_b.columns:
        return {"error": "Both query results need ts_epoch in their SELECT list for a time/frequency comparison."}

    columns = [c for c in (args.get("columns") or []) if c in df_a.columns and c in df_b.columns]
    if not columns:
        return {"error": f"None of the requested columns are present in both query results. Period A columns: {list(df_a.columns)}. Period B columns: {list(df_b.columns)}."}

    result = compare_dataframes(df_a, df_b, columns, turn_state, mode="neutral")
    signals = turn_state.setdefault("signals", {})
    signals["compared_periods"] = True
    if result["chart_added"]:
        signals["chart_shown"] = True

    return {
        "query_id_a": args.get("query_id_a"),
        "query_id_b": args.get("query_id_b"),
        "columns_compared": columns,
        "comparison": result["comparison"],
        "chart_added": result["chart_added"],
        "note": (
            "This is a neutral comparison of two periods - period_a/period_b just reflect which "
            "query_id you passed as which, NOT a claim that either one is normal or faulty. Don't "
            "call one 'the baseline' or 'the anomaly' in your answer unless the user themselves "
            "framed it that way. pct_change is (period_b - period_a) / period_a * 100 for each "
            "time-domain stat. new_frequency_peaks_in_period_b_hz lists frequencies with a "
            "significant peak in period B's spectrum but no comparable energy there in period A's. "
            "flagged_points_in_period_b is how many points in period B are statistical outliers "
            "within that window - they're marked red on the chart (period A's own outliers, if "
            "any, are marked too)."
        ),
    }


def _tool_make_chart(session, args, turn_state):
    df = session["query_cache"].get(args.get("query_id"))
    if df is None:
        return {"error": "Unknown or expired query_id - run a query tool again."}
    columns = [c for c in (args.get("columns") or []) if c in df.columns]
    if not columns:
        return {"error": f"None of the requested columns are in that query result. Columns: {list(df.columns)}"}

    highlight_outliers = bool(args.get("highlight_outliers"))
    anomaly_mask, point_anomalies = (None, {})
    if highlight_outliers:
        anomaly_mask, point_anomalies = point_anomaly_mask_and_summary(df, columns)

    label = chart_label(df)
    turn_state["charts"].append({
        "title": f"{label} \u2014 {', '.join(columns)}" if label else ", ".join(columns),
        "base64": make_chart(df, columns, anomaly_mask=anomaly_mask),
    })
    turn_state.setdefault("signals", {})["chart_shown"] = True
    return {"chart_added": True, "columns": columns, "highlight_outliers": highlight_outliers, "point_anomalies": point_anomalies}


GENERIC_TOOLS = [
    {"type": "function", "function": {
        "name": "get_available_analyses",
        "description": "What run_analysis supports out of the box, so you know when to use it vs run_custom_code.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    }},
    {"type": "function", "function": {
        "name": "run_analysis",
        "description": (
            "Run one or more built-in analyses (see get_available_analyses) on a column from a "
            "previous query result. IMPORTANT: if you need several stats on the same column (e.g. "
            "mean, std, rms, kurtosis), request them all in ONE call via 'analyses' - a list - "
            "rather than one call per stat; each call costs a full round trip and there's a cap on "
            "how many tool calls fit in one turn. Chart-type analyses (fft/boxplot/histogram/"
            "envelope) render and attach a chart automatically and can be mixed into the same "
            "'analyses' list as plain stats. 'envelope' is Hilbert-transform envelope/demodulation "
            "analysis for detecting early-stage bearing defects - it reports a fault repetition "
            "rate, not a vibration frequency; optionally pass low_hz/high_hz to bandpass to the "
            "structural resonance region first, which usually gives a cleaner result than running "
            "unfiltered."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query_id": {"type": "string"},
                "column": {"type": "string"},
                "analyses": {
                    "type": "array", "items": {"type": "string"},
                    "description": "One or more of: 'mean', 'std', 'variance', 'rms', 'peak_to_peak', 'kurtosis', 'skewness', 'crest_factor', 'mean_abs_deviation', 'fft', 'boxplot', 'histogram', 'envelope'. Prefer this over 'analysis' whenever more than one stat is needed.",
                },
                "analysis": {"type": "string", "description": "Shorthand for analyses=[this] when only one stat is needed."},
                "low_hz": {"type": "number", "description": "Only used for 'envelope' - lower bound of an optional bandpass filter applied before demodulation."},
                "high_hz": {"type": "number", "description": "Only used for 'envelope' - upper bound of the optional bandpass filter."},
            },
            "required": ["query_id", "column"],
        },
    }},
    {"type": "function", "function": {
        "name": "run_custom_code",
        "description": (
            "For an analysis that ISN'T built-in - describe it in plain language and this writes "
            "and sandbox-runs a small numpy/scipy/matplotlib script on one or more columns from a "
            "previous query result. Rows are aligned across the given columns, so this is the "
            "right tool for cross-sensor analyses: correlation between columns, a correlation-"
            "matrix heatmap, a scatter of one column against another. (To compare two different "
            "TIME PERIODS against each other - use compare_periods instead, it's purpose-built for "
            "that.) Can produce a chart, drawn directly with matplotlib, as well as or instead of "
            "numbers."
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
        "name": "compare_periods",
        "description": (
            "Compare two periods against each other on the same column(s) - a neutral side-by-side "
            "comparison, NOT an assertion that one is normal and the other is faulty. Returns "
            "time-domain stats (mean, std, rms, crest_factor, kurtosis, skewness, peak_to_peak) "
            "with percent change, plus FFT for both periods with any frequency peaks unique to "
            "period B flagged. Renders two side-by-side charts per column: a time-aligned waveform "
            "comparison and an FFT spectrum comparison, with statistically-flagged points marked on "
            "whichever panel(s) have them. Run the query tool twice first - once per period - and "
            "pass both query_ids here. Use this when the user names two SPECIFIC periods/entities "
            "they want compared directly."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query_id_a": {"type": "string", "description": "query_id covering the first period."},
                "query_id_b": {"type": "string", "description": "query_id covering the second period."},
                "columns": {
                    "type": "array", "items": {"type": "string"},
                    "description": "Column(s) to compare, present in both query results.",
                },
            },
            "required": ["query_id_a", "query_id_b", "columns"],
        },
    }},
    {"type": "function", "function": {
        "name": "make_chart",
        "description": (
            "Render a time-series line chart of one or more columns from a previous query result. "
            "Plain by default. NOTE: run_sql-style query tools already auto-chart the columns "
            "they queried - only use this for a DIFFERENT view of already-fetched data: a subset "
            "of columns, or re-charting a query_id whose auto-chart isn't what's needed anymore."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query_id": {"type": "string"},
                "columns": {"type": "array", "items": {"type": "string"}},
                "highlight_outliers": {
                    "type": "boolean",
                    "description": (
                        "Set true only when the user explicitly asked to check for anomalies/"
                        "outliers/faults. Marks statistically flagged points in red. Defaults to "
                        "false (plain chart)."
                    ),
                },
            },
            "required": ["query_id", "columns"],
        },
    }},
]

GENERIC_DISPATCH = {
    "get_available_analyses": _tool_get_available_analyses,
    "run_analysis": _tool_run_analysis,
    "run_custom_code": _tool_run_custom_code,
    "compare_periods": _tool_compare_periods,
    "make_chart": _tool_make_chart,
}


def _build_tools_and_dispatch():
    """Merge the generic tools with whatever the active datasource(s)
    contribute. A tool-name collision between two active datasources (or
    between a datasource and the generic set) is treated as a config error
    rather than silently overwritten."""
    tools = list(GENERIC_TOOLS)
    dispatch = dict(GENERIC_DISPATCH)
    for ds in ACTIVE_DATASOURCES:
        ds_tools = ds.get_tools()
        ds_dispatch = ds.get_dispatch()
        for name in ds_dispatch:
            if name in dispatch:
                raise ValueError(f"Tool name collision: '{name}' is defined by more than one active datasource/generic tool set.")
        tools.extend(ds_tools)
        dispatch.update(ds_dispatch)
    return tools, dispatch


TOOLS, TOOL_DISPATCH = _build_tools_and_dispatch()


def _build_system_prompt() -> str:
    overview_hints = "\n".join(f"- {ds.get_overview_hint()}" for ds in ACTIVE_DATASOURCES if ds.get_overview_hint())
    datasource_sections = "\n".join(ds.get_system_prompt_section() for ds in ACTIVE_DATASOURCES)

    return f"""You are a conversational analyst for a predictive maintenance solution.

Available data this conversation:
{overview_hints}

Always use the tools below to find out what's actually in the datasets on request instead of
guessing or carrying assumptions over from a different conversation.
{datasource_sections}
For real statistics beyond what you can eyeball (kurtosis, FFT, boxplot/histogram, custom signal
processing), use run_analysis or run_custom_code - don't guess numbers. When several stats are
wanted on the same column, request them together in one run_analysis call via 'analyses' (a list)
instead of one call per stat - there's a cap on tool calls per turn, and one-per-stat wastes it.
For simple arithmetic on numbers you already have - a difference between two means, a percent
change - just compute it yourself. A query tool can be called more than once (one call per time
period) when a request needs comparing different slices of data - each gets its own query_id.

Charts are plain (no red highlighting) by default - only turn on outlier highlighting
(highlight_outliers=true on run_sql/make_chart, or check_cycle_anomaly) when the user is
specifically asking to check for anomalies, outliers, or faults. Don't highlight outliers on a
plain "show me the data"/"what does this look like" request, and especially not on the first
chart of a conversation unless anomalies were what was actually asked about - unprompted red
markings read as "something's wrong here" even when nothing was. When a chart DOES have
red-colored points or segments (because highlighting was on), those are statistical outliers
(|z-score| >= {ANOMALY_Z_THRESH:g} within that window) - mention them and roughly where they fall
in your answer rather than just saying "there were some anomalies".

After answering, it's often useful to mention in your own words what a natural follow-up would be
(comparing against a baseline period, running FFT on a specific axis, a custom cross-sensor check)
rather than just stopping - but don't pad the reply with a formal list of options; the UI already
surfaces one-tap suggestions for common follow-ups.

Reply to the user in your own words, conversationally - there's no fixed format to follow. Be
concise but don't compress real findings into a rigid template; explain what you found the way a
helpful engineer would, not a report generator. If something's missing (which tool, which time
range, etc.) just ask naturally instead of listing every possible field.

This is a plain-text chat interface, not a markdown renderer - don't use markdown syntax like
**bold**, # headers, or numbered/bulleted lists with * or -. Write in plain sentences and
paragraphs instead; if you're listing several stats, weave them into prose or separate them with
line breaks and plain labels (e.g. "Mean: 20.78\u00b0C") rather than list markup.

Never state a fact, column, or value you haven't actually verified via a tool this conversation.
Never write anything except SELECT statements when a tool calls for SQL. If a tool call errors,
read the error and adjust your next call rather than giving up.
"""


SYSTEM_PROMPT = _build_system_prompt()


MAX_SUGGESTED_ACTIONS = 4  # UI real estate cap, not a relevance cap - see ordering below


def _build_suggested_actions(signals: dict) -> list:
    """Deterministic, not model-authored - leaving 'what's a good next step'
    to the model produced inconsistent results, so this reads a few clear
    signals the tools recorded this turn and picks from a fixed rule table.
    Fires whenever any chart was shown or a cycle was checked, not just for
    vibration data, so a plain 'show me the data' turn still gets offered
    FFT/custom-analysis follow-ups. Anything already run this turn is
    excluded rather than re-offered."""
    if not (signals.get("chart_shown") or signals.get("checked_anomaly")):
        return []

    candidates = []

    if signals.get("anomaly_flagged"):
        if not signals.get("ran_envelope"):
            candidates.append(("Run envelope analysis", "run envelope analysis on this cycle to check for bearing faults"))
        candidates.append(("Check the next cycle too", "check the next cycle for this tool for anomalies as well"))

    if not signals.get("checked_anomaly"):
        candidates.append(("Check for anomalies", "check this data for anomalies against its baseline"))
    elif not signals.get("anomaly_flagged"):
        candidates.append(("Check another cycle", "check another cycle for this tool for anomalies"))

    if not signals.get("ran_fft"):
        candidates.append(("Run FFT", "run FFT analysis on this data"))

    if signals.get("vibration_queried") and not signals.get("ran_envelope"):
        candidates.append(("Run envelope analysis", "run envelope analysis on this data to check for bearing faults"))

    if not signals.get("compared_periods"):
        candidates.append(("Compare to another period", "compare this data to a different time period or cycle"))

    if not signals.get("ran_custom"):
        candidates.append(("Custom analysis", "run a custom analysis on this data - I'll describe what I want"))

    seen, suggestions = set(), []
    for label, prompt in candidates:
        if label in seen:
            continue
        seen.add(label)
        suggestions.append({"label": label, "prompt": prompt})

    return suggestions[:MAX_SUGGESTED_ACTIONS]


def _debug_summary(result: dict, limit: int = 220) -> str:
    """Short human-readable line for the debug stream, not the full (often
    large, nested) tool result."""
    if not isinstance(result, dict):
        return str(result)[:limit]
    if "error" in result:
        return f"error: {result['error']}"[:limit]
    keys_of_interest = [
        "row_count", "query_id", "chart_added", "dominant_frequency_hz",
        "dominant_envelope_frequency_hz", "cycle_flagged_anomalous",
        "reference_baseline_cycle_idx", "columns_compared", "point_anomalies",
    ]
    parts = [f"{k}={result[k]}" for k in keys_of_interest if k in result]
    text = ", ".join(parts) if parts else json.dumps(result, default=str)
    return text[:limit] + ("\u2026" if len(text) > limit else "")


def handle_message_stream(session_id: str, user_message: str):
    """Generator version of handle_message - yields debug events as the
    tool-calling loop runs (one per LLM call and per tool call/result), then
    a final event with the payload handle_message returns directly. Powers
    the live debug panel."""
    session = get_session(session_id)
    session["messages"].append({"role": "user", "content": user_message})

    turn_state = {"charts": [], "queries": [], "tool_log": [], "signals": {}}
    messages_for_api = [{"role": "system", "content": SYSTEM_PROMPT}] + session["messages"]
    final_text = None

    for iteration in range(MAX_TOOL_ITERATIONS):
        t0 = time.perf_counter()
        yield {"event": "llm_call", "iteration": iteration + 1, "max_iterations": MAX_TOOL_ITERATIONS}
        try:
            resp = MAIN_LLM.chat(
                messages=messages_for_api,
                tools=TOOLS,
                temperature=0.4,
                max_tokens=MAX_REPLY_TOKENS,
            )
        except LLMProviderError as e:
            # Upstream/provider failure (rate limit, overload, routing error)
            # rather than a bug in the request - surface it to the user as a
            # normal reply instead of crashing the stream, and log the full
            # detail for debugging via the debug event.
            duration_ms = round((time.perf_counter() - t0) * 1000)
            yield {"event": "llm_error", "iteration": iteration + 1, "duration_ms": duration_ms, "detail": str(e)}
            final_text = (
                "The model backend didn't return a usable response just now - this is usually a "
                "temporary rate-limit or overload issue upstream, not something wrong with your "
                "question. Please try again in a moment."
            )
            session["messages"].append({"role": "assistant", "content": final_text})
            break
        duration_ms = round((time.perf_counter() - t0) * 1000)

        if not resp.tool_calls:
            final_text = resp.content or "I'm not sure how to answer that - could you rephrase?"
            session["messages"].append({"role": "assistant", "content": final_text})
            yield {"event": "llm_response", "iteration": iteration + 1, "tool_calls": 0, "duration_ms": duration_ms}
            break

        yield {
            "event": "llm_response", "iteration": iteration + 1,
            "tool_calls": len(resp.tool_calls), "duration_ms": duration_ms,
        }

        assistant_msg = {
            "role": "assistant",
            "content": resp.content or "",
            "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)}}
                for tc in resp.tool_calls
            ],
        }
        session["messages"].append(assistant_msg)
        messages_for_api.append(assistant_msg)

        for tc in resp.tool_calls:
            name = tc.name
            args = tc.arguments

            yield {"event": "tool_start", "tool": name, "args": args}
            t1 = time.perf_counter()

            fn = TOOL_DISPATCH.get(name)
            if fn is None:
                result = {"error": f"Unknown tool '{name}'"}
            else:
                try:
                    result = fn(session, args, turn_state)
                except Exception as e:
                    result = {"error": f"Tool failed: {e}"}

            tool_duration_ms = round((time.perf_counter() - t1) * 1000)
            turn_state["tool_log"].append({"tool": name, "args": args})
            yield {
                "event": "tool_end", "tool": name, "duration_ms": tool_duration_ms,
                "ok": "error" not in result, "summary": _debug_summary(result),
            }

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
        yield {"event": "max_iterations_reached", "max_iterations": MAX_TOOL_ITERATIONS}

    session["messages"] = _trim_history(session["messages"], MAX_HISTORY_MESSAGES)

    yield {
        "event": "final",
        "data": {
            "reply": final_text,
            "charts": turn_state["charts"],
            "queries": turn_state["queries"],
            "tool_log": turn_state["tool_log"],
            "suggested_actions": _build_suggested_actions(turn_state["signals"]),
        },
    }


def handle_message(session_id: str, user_message: str) -> dict:
    """Non-streaming entry point, kept for any direct/test callers - drains
    handle_message_stream and returns the final payload."""
    for event in handle_message_stream(session_id, user_message):
        if event["event"] == "final":
            return event["data"]
    raise RuntimeError("handle_message_stream ended without a final event")