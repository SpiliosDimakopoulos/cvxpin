import json
from pathlib import Path

import pytest

DATA = Path(__file__).parent / "data"


@pytest.fixture
def data():
    return lambda name: json.loads((DATA / name).read_text(encoding="utf-8"))


@pytest.fixture
def diag_recipe(data):
    return data("diag_chain.json")["recipe"]
