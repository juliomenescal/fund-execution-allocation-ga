"""The README tables must be exactly what the published CSV files give."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_readme_tables_match_the_csv_files():
    path = ROOT / "experiments" / "summarize_results.py"
    spec = importlib.util.spec_from_file_location("summarize_results", path)
    summarize = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(summarize)

    readme = (ROOT / "README.md").read_text(encoding="utf-8").replace("*", "").splitlines()
    for rows in summarize.tables(ROOT / "results"):
        start = readme.index(rows[0])
        assert readme[start : start + len(rows)] == rows
