import ast
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("push", REPO / "kaggle" / "push.py")
push = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(push)

COMMIT = "a" * 40


@pytest.mark.parametrize("job", ["prepare-data", "check"])
def test_rendered_job_is_private_and_pinned(job, tmp_path):
    folder = push.render(job, "someone", "https://github.com/x/y", COMMIT, tmp_path)
    meta = json.loads((folder / "kernel-metadata.json").read_text())
    assert meta["is_private"] is True and meta["id"] == f"someone/lfmri-{job}"
    # Kaggle derives the slug from the title, so the two must agree.
    assert meta["title"].replace(" ", "-") == meta["id"].split("/")[1]
    assert (meta["machine_shape"] == "NvidiaTeslaT4") == meta["enable_gpu"]

    cells = json.loads((folder / "run.ipynb").read_text())["cells"]
    source = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    assert COMMIT in source[0] and "@@" not in "".join(source)
    for text in source:
        ast.parse(text)


def test_timeouts_stay_below_the_session_limit(tmp_path):
    command = push.push_command("prepare-data", tmp_path)
    assert int(command[command.index("--timeout") + 1]) < 12 * 3600
    assert "--accelerator" not in command
    assert "NvidiaTeslaT4" in push.push_command("check", tmp_path)
