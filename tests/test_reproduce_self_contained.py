"""rwml.bench.reproduce ships in the public package: none of its modules may import a research script."""
import ast
from pathlib import Path

import rwml.bench.reproduce as R

RESEARCH = ("stage", "rw_styles", "build_", "fault_injection", "global_lstm", "lead_", "bdg2_", "exp2_")


def test_reproduce_imports_no_research_script():
    bad = []
    for f in Path(R.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            bad += [(f.name, n) for n in names if n.split(".")[0].startswith(RESEARCH)]
    assert not bad, bad
