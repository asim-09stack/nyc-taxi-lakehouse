"""NYC Taxi Lakehouse -- shared transformation library.

Everything the pipeline does to data lives in this package as plain
``DataFrame -> DataFrame`` functions. Notebooks and DLT files are thin wrappers
that wire these functions to tables. That separation is what makes the logic
unit-testable on a local SparkSession without a Databricks workspace.
"""

__version__ = "1.0.0"
