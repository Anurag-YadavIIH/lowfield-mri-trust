import ast
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("push", REPO / "kaggle" / "push.py")
push = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(push)

COMMIT = "a" * 40


@pytest.mark.parametrize("job", ["prepare-data", "check", "timing", "train-1", "train-3-more"])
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


def test_training_jobs_cover_every_model_once_and_need_the_protocol(monkeypatch):
    jobs = yaml.safe_load((REPO / "kaggle" / "jobs.yaml").read_text())
    for suffix in ("", "-more"):
        text = " ".join(jobs[f"train-{n}{suffix}"]["commands"][-1] for n in (1, 2, 3))
        for kind in ("unet", "unrolled"):
            for seed in (0, 1, 2):
                assert text.count(f"configs/{kind}.yaml --seed {seed}") == 1
    monkeypatch.setattr(push, "PROTOCOL_TAG", "no-such-tag")
    for name, job in jobs.items():
        assert job["timeout_hours"] < 12
        if name.startswith("train"):
            with pytest.raises(SystemExit, match="approve protocol"):
                push.check_protocol(name)
        else:
            push.check_protocol(name)


def test_gpu_work_reads_from_the_local_copy():
    jobs = yaml.safe_load((REPO / "kaggle" / "jobs.yaml").read_text())
    paired = [j["commands"] for j in jobs.values() if "pair.py" in j["commands"][-1]]
    assert len(paired) == 7
    for first, last in paired:
        assert first == "lfmri stage /tmp/shards"
        assert last.startswith("LFMRI_DATA_ROOT=/tmp/shards python kaggle/pair.py ")


def test_timeouts_stay_below_the_session_limit(tmp_path):
    command = push.push_command("prepare-data", tmp_path)
    assert int(command[command.index("--timeout") + 1]) < 12 * 3600
    assert "--accelerator" not in command
    assert "NvidiaTeslaT4" in push.push_command("check", tmp_path)


def test_pair_uses_one_gpu_each_and_a_failure_does_not_stop_the_other(tmp_path):
    script = tmp_path / "job.py"
    script.write_text(
        "import os, sys, time\n"
        "time.sleep(float(sys.argv[1]))\n"
        "print('saw gpu', os.environ['CUDA_VISIBLE_DEVICES'])\n"
        "sys.exit(int(sys.argv[2]))\n"
    )
    commands = [f'"{sys.executable}" "{script}" 0 3', f'"{sys.executable}" "{script}" 1 0']
    done = subprocess.run(
        [sys.executable, str(REPO / "kaggle" / "pair.py"), *commands],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 1
    assert "[gpu 0] saw gpu 0" in done.stdout and "[gpu 1] saw gpu 1" in done.stdout
    assert "[gpu 0] exit code 3" in done.stdout and "[gpu 1] exit code 0" in done.stdout


def test_hand_uploaded_notebook_is_ready_to_use():
    """No placeholders, and training must run the tagged protocol version."""
    cells = json.loads((REPO / "kaggle" / "lfmri_kaggle.ipynb").read_text(encoding="utf-8"))[
        "cells"
    ]
    source = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    for text in source:
        ast.parse(text)
    everything = "\n".join(source)
    assert "@@" not in everything
    assert source[0].strip() == 'STEP = "prepare-data"'
    assert f'version = "{push.PROTOCOL_TAG}" if training else "main"' in everything
    jobs = yaml.safe_load((REPO / "kaggle" / "jobs.yaml").read_text())
    # The notebook recognises training by name, so no other job may need the protocol.
    assert {n for n in jobs if n.startswith("train")} == {
        n for n, job in jobs.items() if job.get("needs_protocol")
    }
