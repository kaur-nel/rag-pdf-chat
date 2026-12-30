import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_readme.py"
spec = importlib.util.spec_from_file_location("build_readme", SCRIPT)
build_readme = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_readme)


def test_render_rejects_price_for_another_model():
    with pytest.raises(ValueError):
        build_readme.render({"model": "a"}, {}, {"model": "b"})