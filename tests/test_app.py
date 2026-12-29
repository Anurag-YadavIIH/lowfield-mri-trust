import json

import numpy as np
import pytest
import torch

pytest.importorskip("fastapi")
from app.main import create_app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from lfmri.data.repack import encode  # noqa: E402
from lfmri.models import build_model  # noqa: E402

from .phantom import acquire, phantom  # noqa: E402

STUDY = "2022061203"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """The real app on a phantom scan with tiny untrained networks."""
    from lfmri.config import ExperimentConfig

    bundle = tmp_path_factory.mktemp("bundle")
    (bundle / "models").mkdir()
    settings = {
        "unet": {"kind": "unet", "channels": 4, "pools": 1},
        "unrolled": {"kind": "unrolled", "cascades": 1, "channels": 4, "pools": 1},
    }
    configs = {k: {"name": k, "model": v} for k, v in settings.items()}
    for kind, values in configs.items():
        for seed in range(2):
            torch.manual_seed(seed)
            model = build_model(ExperimentConfig(**values).model)
            for p in model.parameters():
                if p.ndim == 4 and not p.any():
                    torch.nn.init.normal_(p, std=0.02)  # members must differ
            torch.save({"model": model.state_dict()}, bundle / "models" / f"{kind}-seed{seed}.pt")

    image, maps = phantom(1)
    clean = acquire(image, maps, "T2")
    g = torch.Generator().manual_seed(0)
    arrays, scales = {}, []
    for i in range(3):
        noise = torch.view_as_complex(torch.randn(*clean.shape, 2, generator=g))
        array, scale = encode((clean + noise * (clean != 0)).numpy()[0])
        arrays[f"a/{i}"] = array
        scales.append(scale)
    arrays["a/head"] = np.packbits((image[0] > 10).numpy())
    np.savez(bundle / "cases.npz", **arrays)
    case = {"label": "Phantom, T2", "study": STUDY, "contrast": "T2", "slice": 0}
    case |= {"center": [128, 150], "scales": scales, "shifts": [[0, 0], [0, 0]], "peak": 100.0}
    limits = {"ssim": 0.5, "flag": 0.001}
    methods = ("unrolled", "unet", "cs", "zero_filled")
    info = {
        "rehearsal": True,
        "configs": configs,
        "cs_weights": {"T2": {"2": 0.02, "4": 0.02}},
        "thresholds": {f"{m}/T2/{a}x": limits for m in methods for a in (2, 4)},
        "cases": {"a": case},
    }
    (bundle / "bundle.json").write_text(json.dumps(info))
    with TestClient(create_app(bundle)) as c:
        yield c


def test_page_and_options(client):
    page = client.get("/")
    assert page.status_code == 200 and "not for medical use" in page.text
    assert client.get("/api/health").json() == {"status": "ok"}
    options = client.get("/api/options").json()
    assert options["rehearsal"] is True and options["cases"][0]["id"] == "a"
    assert options["changes"]["T1"] == [-10, -20, -40]


@pytest.mark.parametrize("method", ["unrolled", "unet", "cs", "zero_filled"])
def test_every_method_answers_and_only_networks_flag(client, method):
    r = client.get("/api/run", params={"case": "a", "method": method, "size": 8, "level": 2})
    assert r.status_code == 200
    r = r.json()
    assert r["reference"].startswith("data:image/png;base64,")
    assert 0 < r["ssim"] <= 1 and r["lesion"]["visible"] and 0.2 < r["lesion"]["kept"] < 1.5
    network = method in ("unrolled", "unet")
    assert (r["flags"] is not None) == network == ("flagged" in r["lesion"])


def test_small_lesions_fade_more_and_no_lesion_is_possible(client):
    def kept(size):
        query = {"case": "a", "method": "zero_filled", "size": size}
        return client.get("/api/run", params=query).json()["lesion"]["kept"]

    assert kept(3) < 0.6 < kept(12)
    assert client.get("/api/run", params={"case": "a", "size": 0}).json()["lesion"] is None


@pytest.mark.parametrize(
    "bad",
    [
        {"case": "../secrets"},
        {"case": "a", "method": "other"},
        {"case": "a", "acc": 3},
        {"case": "a", "size": 7},
        {"case": "a", "level": 9},
        {"case": "a", "size": "x"},
        {},
    ],
)
def test_only_preset_choices_are_accepted(client, bad):
    assert client.get("/api/run", params=bad).status_code == 422
