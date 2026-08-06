"""
Registers all built-in datasources with the global datasource registry
(datasource.py) at import time.

To add a new datasource:
  1. Implement it (subclass DataSource directly, or ParquetDuckDBDataSource
     for another "DuckDB over parquet" dataset - see smt_parquet.py).
  2. Register an instance below.
  3. Add its name to ACTIVE_DATASOURCES (env var) to turn it on. No other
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
