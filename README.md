## Setup

```bash
cd chat_agent_v2
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
cp .env.example .env
# edit .env and paste your OpenRouter key


```bash
unzip SMT_0415.zip -d ./SMT_0415
export SMT_DATA_DIR=$(pwd)/SMT_0415   # or set in .env
```

Run it:

```bash
uvicorn main:app --reload
```

## Architecture
 
```
main.py            FastAPI app - /chat, /chat/stream, /health. Starts up
                    only the datasource(s) listed in ACTIVE_DATASOURCES.
config.py           Reads env vars into LLM_CONFIG + ACTIVE_DATASOURCE_NAMES.
llm_provider.py      LLMProvider interface. OpenAICompatibleProvider (OpenRouter/
                    OpenAI/etc) and AnthropicProvider (native Claude) both
                    translate to/from one internal OpenAI-style message format.
agent.py             The ReAct tool-calling loop: session/history management,
                    generic dataset-agnostic tools (run_analysis, run_custom_code,
                    compare_periods, make_chart), and merges in whatever tools
                    the active datasource(s) contribute.
analysis.py          Signal-processing functions (FFT, envelope, kurtosis, etc)
                    and the sandboxed subprocess runner for LLM-written custom
                    analysis code.
charting.py          matplotlib chart rendering, shared by agent.py's generic
                    tools and any datasource's own tools.
datasource.py        The DataSource plug interface: get_tools() / get_dispatch()
                    / get_system_prompt_section(). This is the extension point.
datasources/
  parquet_duckdb.py   Generic "DuckDB over a parquet folder" datasource -
                      reusable for any similarly-shaped dataset via config.
  smt_parquet.py       The SMT_0415 dataset: subclasses parquet_duckdb and adds
                      the cycle/tool_number-specific check_cycle_anomaly tool.
  rag_stub.py          Unimplemented skeleton showing how a future document-
                      search (RAG) datasource would plug in alongside SQL.
```
 
**How a request flows:** `/chat` hands the message to `agent.py`'s loop,
which calls the configured LLM with the merged tool list. Tool calls run
against `TOOL_DISPATCH` (built from active datasources + generic tools),
results get cached (query_id -> DataFrame) and fed back to the model, and
charts accumulate in `turn_state` until the model produces a final text
reply. The whole thing repeats up to `MAX_TOOL_ITERATIONS` times per
message.
 
**Extending it:** to add a dataset, either instantiate
`ParquetDuckDBDataSource` with new config (same shape, no new code) or
subclass `DataSource` for something structurally different, then register it in `datasources/__init__.py` and list it
in `ACTIVE_DATASOURCES`. To add an LLM backend, subclass `LLMProvider` and
register it in `llm_provider.PROVIDER_REGISTRY`. Neither requires touching
`agent.py`.
