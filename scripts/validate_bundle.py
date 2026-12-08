#!/usr/bin/env python3
"""Structural validation of the Asset Bundle, without workspace credentials.

`databricks bundle validate` is the authoritative check, but it needs to reach a
workspace: the dev target interpolates `${workspace.current_user.userName}`, so
it cannot run on a pull request from a fork. Full validation therefore happens
in the deploy workflow, where credentials exist.

This script covers the failures that are cheap to catch without auth and
expensive to discover during a deploy:

1. Every YAML file parses.
2. Every `${var.X}` reference has a declared variable.
3. Every `${resources.X}` reference points at a defined resource.
4. Every notebook and library path referenced by a job or pipeline exists.
5. Every `python_wheel_task` entry point is declared in pyproject.

Requires PyYAML only.
"""

from __future__ import annotations

import pathlib
import re

import tomllib
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
BUNDLE = ROOT / "databricks.yml"
RESOURCES = ROOT / "resources"


def _resource_keys(docs: list[dict]) -> set[str]:
    """Collect `<type>.<name>` for every resource defined across the bundle."""
    keys: set[str] = set()
    for doc in docs:
        for res_type, entries in (doc.get("resources") or {}).items():
            for name in entries or {}:
                keys.add(f"{res_type}.{name}")
    return keys


def main() -> int:
    errors: list[str] = []
    yaml_files = [BUNDLE, *sorted(RESOURCES.glob("*.yml"))]

    # ---- 1. YAML parses -------------------------------------------------
    docs: list[dict] = []
    for path in yaml_files:
        try:
            docs.append(yaml.safe_load(path.read_text()) or {})
        except yaml.YAMLError as exc:
            errors.append(f"{path.relative_to(ROOT)}: invalid YAML -- {exc}")
            docs.append({})

    combined = "\n".join(p.read_text() for p in yaml_files)
    root = docs[0]

    # ---- 2. Variable references ----------------------------------------
    declared = set(root.get("variables") or {})
    # Strip comments first: the docs in databricks.yml mention ${var.name}
    # illustratively, and that is not a real reference.
    uncommented = "\n".join(line.split("#", 1)[0] for line in combined.splitlines())
    used = set(re.findall(r"\$\{var\.([A-Za-z0-9_]+)\}", uncommented))

    for name in sorted(used - declared):
        errors.append(f"${{var.{name}}} is referenced but not declared in databricks.yml")
    for name in sorted(declared - used):
        print(f"  note: variable '{name}' is declared but never referenced")

    # ---- 3. Resource references ----------------------------------------
    defined = _resource_keys(docs)
    for ref in sorted(set(re.findall(r"\$\{resources\.([A-Za-z0-9_.]+)\}", uncommented))):
        # e.g. "jobs.taxi_ml_job.id" -> "jobs.taxi_ml_job"
        parts = ref.split(".")
        if len(parts) < 2:
            errors.append(f"${{resources.{ref}}} is malformed")
            continue
        key = f"{parts[0]}.{parts[1]}"
        if key not in defined:
            errors.append(f"${{resources.{ref}}} points at undefined resource '{key}'")

    # ---- 4. Referenced files exist --------------------------------------
    for match in sorted(set(re.findall(r"\.\./([A-Za-z0-9_./*-]+)", uncommented))):
        if "*" in match:
            continue  # build globs (dist/*.whl) do not exist before `make build`
        if not (ROOT / match).exists():
            errors.append(f"referenced path does not exist: {match}")

    # ---- 5. Wheel entry points are declared ----------------------------
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    scripts = set(pyproject.get("project", {}).get("scripts") or {})
    for entry_point in sorted(set(re.findall(r"entry_point:\s*([A-Za-z0-9_-]+)", combined))):
        if entry_point not in scripts:
            errors.append(
                f"entry_point '{entry_point}' is used by a job but not declared "
                "in pyproject [project.scripts]"
            )

    # ---- report ---------------------------------------------------------
    print()
    if errors:
        print(f"Bundle validation FAILED with {len(errors)} problem(s):")
        for err in errors:
            print(f"  - {err}")
        return 1

    print(
        f"Bundle validation passed: {len(yaml_files)} file(s), "
        f"{len(declared)} variable(s), {len(defined)} resource(s)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
