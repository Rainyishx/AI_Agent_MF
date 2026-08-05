"""
Pluggable-datasource interface.

Each DataSource is a self-contained bundle of: tool schemas (OpenAI
function-calling format), the dispatch functions that implement them, and a
system-prompt section explaining how/when the model should use them. The
agent's tool-calling loop (agent.py) never has SQL/DuckDB/parquet-specific
logic in it - it just merges whatever the *active* datasources contribute.

This is the extension point for:
  - Pointing the same agent at a different database/dataset (new columns,
    schema, storage format) - implement/instantiate a new DataSource.
  - Adding a RAG-backed datasource later (e.g. searching maintenance
    manuals/SOPs) alongside the existing structured-data source - it just
    registers its own tools (e.g. "search_documents") the same way; no
    changes needed to agent.py's loop, session handling, or streaming.
  - Running multiple datasources at once (config.ACTIVE_DATASOURCES) - the
    model sees the union of everyone's tools and prompt sections.

Tool dispatch functions all share the same signature used throughout the
app: fn(session: dict, args: dict, turn_state: dict) -> dict (JSON-safe).
"""
from abc import ABC, abstractmethod


class DataSource(ABC):
    name: str = "unnamed_datasource"

    def init(self):
        """Called once at process startup (verify files/connections exist,
        etc). Default no-op - override if there's setup work to do."""
        pass

    @abstractmethod
    def get_tools(self) -> list:
        """OpenAI-style tool schemas, e.g.
        [{"type": "function", "function": {"name": ..., "description": ..., "parameters": {...}}}]
        """
        raise NotImplementedError

    @abstractmethod
    def get_dispatch(self) -> dict:
        """{tool_name: callable(session, args, turn_state) -> dict}. Names
        must match get_tools() exactly and be globally unique across all
        active datasources (the agent merges dispatch dicts - a name
        collision between two active datasources is a config error)."""
        raise NotImplementedError

    @abstractmethod
    def get_system_prompt_section(self) -> str:
        """A block of guidance text inserted into the system prompt: what
        this datasource covers, its core concepts, and the tool-call flow
        the model should typically follow."""
        raise NotImplementedError

    def get_overview_hint(self) -> str:
        """Optional one-line summary added near the top of the system
        prompt so the model knows this datasource exists at a glance."""
        return ""


_REGISTRY: dict = {}


def register_datasource(ds: DataSource):
    _REGISTRY[ds.name] = ds


def get_datasource(name: str) -> DataSource:
    if name not in _REGISTRY:
        raise KeyError(f"No datasource registered as '{name}'. Registered: {list(_REGISTRY)}")
    return _REGISTRY[name]


def all_registered() -> dict:
    return dict(_REGISTRY)


def get_active_datasources(names: list) -> list:
    return [get_datasource(n) for n in names]