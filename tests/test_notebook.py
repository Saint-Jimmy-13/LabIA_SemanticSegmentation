"""Validation tests for the lightweight demo notebook."""

from __future__ import annotations

import ast
import json
from pathlib import Path


def test_demo_notebook_is_valid_and_lightweight() -> None:
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "demo_pipeline.ipynb"
    assert nb_path.is_file()
    # Must stay well below GitHub rendering thresholds
    assert nb_path.stat().st_size < 100_000

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 4

    for idx, cell in enumerate(code_cells):
        source = "".join(cell["source"])
        # Ensure pure valid Python (no stray IPython !pip magics)
        ast.parse(source, filename=f"demo_pipeline.ipynb:cell_{idx}")
        for output in cell.get("outputs", []):
            assert output.get("output_type") != "error"
