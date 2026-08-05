"""
Registers all built-in datasources with the global datasource registry
(datasource.py) at import time. Registration is cheap/no-I/O; each
datasource's .init() (which touches the filesystem/DB) is only called for
the datasources actually listed in config.ACTIVE_DATASOURCES, from
main.py's startup handler.

To add a new datasource:
  1. Implement it (subclass DataSource directly, or ParquetDuckDBDataSource
     for another "DuckDB over parquet" dataset - see smt_parquet.py and
     rag_stub.py for two different shapes of example).
  2. Register an instance below.
  3. Add its name to ACTIVE_DATASOURCES (env var) to turn it on - no other
     code changes needed; agent.py picks it up automatically.
"""
from datasource import register_datasource
from datasources.smt_parquet import SMTParquetDataSource

register_datasource(SMTParquetDataSource())

# Future example - see datasources/rag_stub.py for the skeleton. Register
# it here (and add "maintenance_docs" to ACTIVE_DATASOURCES) once it has a
# real vector store behind it:
#
# from datasources.rag_stub import RAGDataSource
# register_datasource(RAGDataSource(name="maintenance_docs", ...))
