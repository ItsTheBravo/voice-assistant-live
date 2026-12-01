import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))


# This clean copy has no weekly extract (data/brief.json) and some tests were written against real names. Those tests are
# listed in needs_private_inputs.txt and skipped; test_file_flow_audio.py needs the deploy tooling, which is not included.
import pytest

collect_ignore = ["test_file_flow_audio.py"]
_NEEDS_PRIVATE = {
    line.strip()
    for line in Path(__file__).with_name("needs_private_inputs.txt").read_text(encoding="utf-8-sig").splitlines()
    if line.strip()
}


def pytest_collection_modifyitems(config, items):
    skip = pytest.mark.skip(reason="needs private data or real names (not in this copy)")
    for item in items:
        if item.nodeid in _NEEDS_PRIVATE:
            item.add_marker(skip)
