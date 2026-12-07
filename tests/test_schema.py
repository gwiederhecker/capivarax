import glob
import json
import os
from importlib import resources

import pytest
import yaml

SCHEMA = json.loads(resources.files("brillouinx").joinpath("schema/input.schema.json").read_text())
EXAMPLES = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "examples", "*.yaml")))


def test_schema_top_level_keys_cover_examples():
    allowed = set(SCHEMA["properties"])
    for ex in EXAMPLES:
        cfg = yaml.safe_load(open(ex))
        assert set(cfg) <= allowed, (ex, set(cfg) - allowed)


@pytest.mark.parametrize("ex", EXAMPLES)
def test_examples_validate(ex):
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.validate(yaml.safe_load(open(ex)), SCHEMA)
