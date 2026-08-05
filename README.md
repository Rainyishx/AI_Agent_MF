# CNC Sensor Chat Agent

Conversational agent over per-cycle parquet sensor files (SMT_0415 dataset).
Clarifies missing info, writes its own SQL (via DuckDB, running directly
against the parquet files), and returns a chart.

## Architecture

```
User message
     |
     v
Router (LLM) --> meta_question? --> answered directly from filename-derived
     |                              dataset context (tools, cycle range, dates)
     | data_query, not ready?  --> clarifying question --> back to user
     | data_query, ready
     v
SQL generator (LLM, schema-aware, given precomputed epoch bounds)
     |
     v
validate_sql()  -- SELECT-only, blocks read_parquet/read_csv/glob/PRAGMA/etc,
     |              requires the query to touch the `readings` view
     v
enforce_row_limit()  -- hard cap (default 50,000 rows) even if the LLM forgot LIMIT
     |
     v
glob_patterns_for_range()  -- narrows which parquet files DuckDB even opens,
     |                         based on the date(s) embedded in the filenames
     v
DuckDB query over parquet  --> DataFrame
     |
     v
matplotlib chart --> base64 PNG
     |
     v
Summarizer (LLM) --> natural-language reply
```

## What changed from the SQLite version

- **`db.py` is a full rewrite.** DuckDB queries the parquet files directly
  (`read_parquet`) instead of loading into SQLite. Nothing outside `db.py`
  needed to know that changed - `agent.py` only calls `run_query()`,
  `data_summary()`, `known_tools()`.
- **`machine_id` → `tool_number`.** This dataset tracks one machine, two
  tools (301 / 502), not multiple machines - the concept it replaces.
- **Time filtering is now epoch-based, not string-based.** `ts_utc`'s exact
  on-disk format isn't guaranteed, so all filtering uses `ts_epoch`
  (integer). The epoch bounds are computed in Python and handed to the LLM
  as literal integers in the prompt - it's told not to recompute them. This
  removes an entire class of "LLM parsed the date wrong" bugs.
- **Column list changed** - `SENSOR_COLUMNS` in `db.py` now lists the real
  columns (`x_g`, `y_g`, `z_g`, `temp_c`, `spindle_rpm`, axis positions,
  alarm/status flags, etc.) instead of the old synthetic set.

## Handling "the files are very large"

Three things address this directly, none of them optional:

1. **DuckDB never loads the whole dataset into memory.** `read_parquet`
   does column pruning and predicate pushdown automatically - a query for
   one tool's temperature over an hour only touches the relevant
   columns/row-groups, not the full file set.
2. **`glob_patterns_for_range()`** parses the date out of the *filename*
   (`..._20260415_...`) and restricts DuckDB to only the file(s) for the
   requested date(s), before any query even runs. For a dataset spanning
   many days, this avoids DuckDB having to open thousands of irrelevant
   files just to check their footers.
3. **`data_summary()` (used for "what tools/cycles are there" answers) reads
   filenames only, never parquet content.** So meta-questions stay cheap
   regardless of file size. Trade-off: it can't tell you exact row counts or
   verified timestamp bounds - only what's derivable from the filename
   convention. If that convention ever changes, this needs to change too.

**`enforce_row_limit()` is a blunt instrument, not a downsample.** It caps
at the first 50,000 rows in `ts_epoch` order. A query spanning a huge range
will silently show only the *start* of that range, not a representative
thin-out of the whole thing. Fine as a safety net against a runaway query;
not fine as a way to "just chart everything." If you routinely need wide
time ranges, add real downsampling (e.g. `SAMPLE` in DuckDB, or bucket/
aggregate by minute) rather than relying on this cap.

## Setup

```bash
cd cnc_chat_agent
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
cp .env.example .env
# edit .env and paste your OpenRouter key
```

Point at your data - DuckDB reads parquet off disk, **not from inside a
zip**, so extract first:

```bash
unzip SMT_0415.zip -d ./SMT_0415
export SMT_DATA_DIR=$(pwd)/SMT_0415   # or set in .env
```

For local/dev convenience, `SMT_ZIP_PATH` + `ensure_extracted()` will
auto-extract on first run if `SMT_DATA_DIR` isn't populated yet - but for a
genuinely large archive, do the extraction once yourself ahead of time
rather than relying on that.

Optional: `DUCKDB_MEMORY_LIMIT` (e.g. `4GB`) to cap DuckDB's memory use.

Run it:

```bash
uvicorn main:app --reload
```

## Data analysis (RMS, FFT, kurtosis, crest factor, etc.)

Two layers, `analysis.py`:

1. **Fixed registry** (`ANALYSIS_REGISTRY`) - vetted numpy/scipy functions for
   mean, std, variance, RMS, peak-to-peak, kurtosis, skewness, crest factor,
   mean absolute deviation, plus FFT handled separately (it produces its own
   frequency-domain chart, not a scalar). The router LLM is given this list
   with descriptions and asked to map open-ended phrasing ("how spiky is
   it" -> crest_factor/kurtosis, "vibration signature" -> fft) onto these
   keys - the same pattern already used to map "temperature" -> `temp_c`.
   This path is fast, deterministic, and has no code-execution risk.

2. **Sandboxed fallback** (`run_custom_analysis`) - triggered only when the
   router can't match the request to anything in the registry. It asks the
   LLM to write a `compute(x)` function using only numpy/scipy, AST-validates
   it (no imports, no exec/eval/file/network access, no dunder access, no
   `while` loops), and runs it in an **isolated subprocess with a hard
   timeout that can actually terminate a hung process** - a thread-based
   timeout can't do that for CPU-bound code, which is why this uses
   `multiprocessing.Process` + `.terminate()` instead.

   This is the same trust pattern as `generate_sql()` + `validate_sql()`:
   let the LLM produce something dynamic, keep it inside a validated fence.
   It's a real reduction of risk, not a guarantee - it stops the obvious
   attacks (file/network/import access) but is not a full sandbox. For
   anything beyond a prototype, run this in a properly locked-down container
   or dedicated code-execution service instead.

Both paths are optional and never block the base query - if the user just
asks for temperature data with no analysis mentioned, they get exactly what
they got before. `analysis_type` and `custom_analysis_request` are additive
slots that don't participate in the `ready` check.

Response shape when analysis was requested:
```json
{
  "reply": "...",
  "analysis": {"temp_c": {"rms": 41.2, "kurtosis": 3.1}},
  "fft_chart_base64": "...",       // only present if "fft" was requested
  "custom_analysis": {             // only present if a request fell through to the sandbox
    "description": "...", "ok": true, "result": {...}
  }
}
```

## Testing

```bash
pytest tests/ -v
```

Runs against a small synthetic parquet dataset (`tests/fixtures.py`) that
matches the real naming convention and schema exactly
(`SIM_SMT_cycle0034_20260415_000140.parquet`, all 32 real columns) - built
because the real SMT_0415 zip wasn't available to test against directly.
**This has not been validated against the actual data** - things worth
double-checking once you have it:

- Whether `ts_utc` is stored as a native timestamp type or a string (affects
  nothing in the query logic since we filter on `ts_epoch`, but worth
  confirming `pd.to_datetime(df["ts_utc"])` in `make_chart()` parses cleanly)
- Whether `cycle_invalid_reasons` is a string, list, or null - unused in the
  current pipeline but will matter if you ever surface it
- Real value ranges for `x_g`/`y_g`/`z_g`/`temp_c`/etc - the synthetic data
  uses arbitrary plausible ranges, so anomaly-flagging behavior in
  `summarize_and_reply()` is untested against real spike magnitudes

Two tiers, same split as before: tests not needing an API key (SQL guard,
row-limit guard, glob narrowing, chart rendering, meta-question plumbing)
always run; tests calling the real LLM are skipped unless
`OPENROUTER_API_KEY` is set.

## Known limitations

- `validate_sql()` blocks `read_parquet`/`read_csv`/`glob`/`PRAGMA`/write
  keywords and requires the query to reference the `readings` view - a real
  guard against the LLM reading arbitrary files off disk, but still a
  blocklist, not a sandboxed execution environment. Fine for parquet on
  local disk; if this ever points at cloud storage (S3 etc. via DuckDB's
  httpfs), revisit this.
- Sessions are in-memory (`sessions` dict in `agent.py`) - restart the
  server and all context is gone.
- No auth, no rate limiting on `/chat`.
- Each turn is 2-3 LLM calls (route/extract, SQL generation, summary).
