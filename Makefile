# =============================================================================
# Developer entry points. `make help` lists everything.
#
# PySpark needs a JVM, and Spark 3.5 does not fully support Java 21, so JAVA_HOME
# is pinned to 17 where available. Mismatched Java is the most common cause of
# "it works in CI but not on my machine" for a Spark project.
# =============================================================================
.DEFAULT_GOAL := help
.PHONY: help venv install lint format test test-fast build clean \
        validate validate-structure deploy run-pipeline run-job sample-data

PYTHON      ?= python3.11
VENV        := .venv
BIN         := $(VENV)/bin
TARGET      ?= dev

# Spark 3.5 on Java 17: these --add-opens are what the Databricks runtime sets.
# Without them Arrow conversion fails with an InaccessibleObjectException.
JAVA_OPENS := --add-opens=java.base/java.lang=ALL-UNNAMED \
              --add-opens=java.base/java.lang.invoke=ALL-UNNAMED \
              --add-opens=java.base/java.io=ALL-UNNAMED \
              --add-opens=java.base/java.nio=ALL-UNNAMED \
              --add-opens=java.base/java.util=ALL-UNNAMED \
              --add-opens=java.base/sun.nio.ch=ALL-UNNAMED

export JAVA_TOOL_OPTIONS := $(JAVA_OPENS)
export SPARK_LOCAL_IP    := 127.0.0.1

help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
	  | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

venv: ## Create the virtualenv
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip

install: venv ## Install the package and dev dependencies
	$(BIN)/pip install -r requirements-dev.txt
	$(BIN)/pip install -e .
	@echo
	@echo "Note: PySpark unpacks to roughly 1GB including its JARs."

lint: ## Lint and check formatting (what CI runs)
	$(BIN)/ruff check src tests scripts
	$(BIN)/ruff format --check src tests scripts

format: ## Apply formatting and auto-fixes
	$(BIN)/ruff check src tests scripts --fix
	$(BIN)/ruff format src tests scripts

test: ## Run the full test suite with coverage
	$(BIN)/pytest -v --cov --cov-report=term-missing

test-fast: ## Run only the tests that need no SparkSession
	$(BIN)/pytest -v -m "not spark"

build: ## Build the wheel the Workflow tasks install
	$(BIN)/pip install build
	$(BIN)/python -m build --wheel
	@ls -lh dist/

sample-data: ## Generate synthetic TLC data in local_data/ (no dependencies)
	$(PYTHON) scripts/generate_sample_data.py --rows 50000 --out local_data --days 28

# -- Databricks -------------------------------------------------------------
# These need the Databricks CLI on PATH and an authenticated profile:
#   brew tap databricks/tap && brew install databricks
#   databricks auth login --host https://<your-workspace>

validate-structure: ## Validate bundle structure (no credentials needed)
	$(BIN)/python scripts/validate_bundle.py

validate: ## Validate the Asset Bundle via the CLI (TARGET=dev|staging|prod)
	databricks bundle validate -t $(TARGET)

deploy: ## Deploy the Asset Bundle (TARGET=dev|staging|prod)
	databricks bundle deploy -t $(TARGET)

run-pipeline: ## Trigger the DLT pipeline
	databricks bundle run -t $(TARGET) taxi_medallion_pipeline

run-job: ## Trigger the orchestration Workflow
	databricks bundle run -t $(TARGET) taxi_medallion_job

clean: ## Remove build, test and Spark scratch artefacts
	rm -rf $(VENV) dist build *.egg-info src/*.egg-info
	rm -rf .pytest_cache .ruff_cache .coverage coverage.xml htmlcov
	rm -rf spark-warehouse metastore_db derby.log local_data
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
