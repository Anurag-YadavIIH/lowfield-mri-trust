import numpy as np
import pytest
import torch

from lfmri.baselines import zero_filled
from lfmri.config.schema import MaskConfig
from lfmri.data.cases import Case
from lfmri.eval.analysis import Plan, Table, analyse, fit_thresholds, loss_in_good_slices
from lfmri.eval.ensemble import disagreement
from lfmri.eval.lesion_table import subject_tables
from lfmri.eval.stats import auc, holm, per_subject, sign_flip_p, subject_bootstrap
from lfmri.lesions.measure import local_contrast, local_noise

from .phantom import acquire, phantom


def test_auc_matches_pair_counting_with_ties():
    rng = np.random.default_rng(0)
    score, positive = rng.integers(0, 6, 60).astype(float), rng.random(60) < 0.4
    a, b = score[positive][:, None], score[~positive][None]
    assert auc(score, positive) == pytest.approx(((a > b) + 0.5 * (a == b)).mean())
    assert np.isnan(auc(score, np.zeros(60, bool)))


def test_sign_flip_is_exact_for_few_subjects_and_agrees_with_sampling():
    assert sign_flip_p(np.array([1.0, 1.0, 1.0])) == 1 / 8
    assert sign_flip_p(np.zeros(5)) == 1.0
    d = np.random.default_rng(1).normal(0.4, 1, 16)
    sampled = sign_flip_p(np.concatenate([d, [0.0]]), draws=50_000)  # 17 values: sampled
    assert sampled == pytest.approx(sign_flip_p(d), abs=0.01)


def test_tests_keep_their_false_alarm_rate():
    """With no effect, about 5% of experiments may give p < 0.05."""
    rng = np.random.default_rng(2)
    flips = [sign_flip_p(rng.normal(0, 1, 12)) < 0.05 for _ in range(600)]
    assert 0.02 < np.mean(flips) < 0.08


def test_bootstrap_treats_a_subject_as_one_unit():
    """Copying every lesion ten times adds no information, so the interval must not shrink."""
    rng = np.random.default_rng(3)
    values, subjects = rng.normal(0, 1, 20), np.arange(20)
    many, repeated = np.repeat(values, 10), np.repeat(subjects, 10)
    a = subject_bootstrap(lambda r: values[r].mean(), subjects, 0.0, 2000)
    b = subject_bootstrap(lambda r: many[r].mean(), repeated, 0.0, 2000)
    assert (a.low, a.high) == pytest.approx((b.low, b.high))
    assert per_subject(many, repeated)[1] == pytest.approx(values)


def test_holm_known_example():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.04, float("nan")]) == pytest.approx([0.08, 1.0])


def test_disagreement_is_zero_for_equal_members_and_ignores_scale():
    g = torch.Generator().manual_seed(0)
    image = torch.rand(2, 64, 64, generator=g)
    assert disagreement(torch.stack([image] * 3)).abs().max() < 1e-6
    members = torch.rand(3, 2, 64, 64, generator=g)
    assert torch.allclose(disagreement(members), disagreement(50 * members), rtol=1e-4)
    with pytest.raises(ValueError):
        disagreement(members[:1])


def test_local_measures_on_a_known_disc():
    y, x = torch.meshgrid(torch.arange(64.0) - 32, torch.arange(64.0) - 32, indexing="ij")
    disc = (torch.sqrt(y**2 + x**2) * 0.9375 <= 4).float()
    assert local_contrast(100 + 20 * disc, (32, 32), 8) == pytest.approx(0.2, abs=0.01)
    noise = torch.randn(64, 64, generator=torch.Generator().manual_seed(1))
    ramp = 100 + y  # a smooth trend is not noise
    assert local_noise(ramp + 2 * noise, (32, 32), 8) == pytest.approx(2, rel=0.25)


def test_subject_table_has_every_lesion_and_finds_the_blurred_ones():
    image, maps = phantom(1)
    y, x = torch.meshgrid(torch.arange(256) - 128.0, torch.arange(256) - 128.0, indexing="ij")
    white = (torch.hypot(y, x - 32) < 18) | (torch.hypot(y, x + 32) < 18)
    radius = torch.sqrt(y**2 + (x * 1.25) ** 2)
    flat = 60 * torch.sigmoid((95 - radius) / 1.5)[None]
    cases = {}
    for i, name in enumerate(("T1", "T2", "FLAIR")):
        picture = flat * (0.5 if name == "T2" else 1) if name != "T2" else flat * (1 - 0.5 * white)
        volume = acquire(picture.repeat(6, 1, 1), maps, name)
        g = torch.Generator().manual_seed(i)
        noisy = [volume + torch.randn(*volume.shape, 2, generator=g).mul(0.3).select(-1, 0)] * 2
        cases[name] = Case("2022061001", name, volume, noisy, [])

    def zf(k, m, name, acc):
        return zero_filled(k, m), None

    def pair(k, m, name, acc):
        members = torch.stack([zero_filled(k, m), 1.1 * zero_filled(k, m)])
        return members.mean(0), disagreement(members) + 9.0 * (radius > 85)  # scalp

    tables = subject_tables(
        cases, {"zero_filled": zf, "pair": pair}, MaskConfig(), sizes=(3, 12), slices=(3,)
    )
    # 3 contrasts x 2 accelerations x 2 methods x 2 sizes x 3 levels x 2 sites
    assert len(tables.lesions) == 144 and len(tables.clean) == 12
    rows = Table.of(tables.lesions)
    small = rows.select(method="zero_filled", size=3, acc=4)["kept"]
    large = rows.select(method="zero_filled", size=12, acc=4)["kept"]
    assert small.max() < 0.6 < large.min()
    assert np.isnan(rows.select(method="zero_filled")["disagreement"]).all()
    assert (rows.select(method="pair")["disagreement"] > 0).all()
    # Disagreement in the scalp must not raise the limit for flags inside the brain.
    assert (Table.of(tables.clean).select(method="pair")["disagreement_p95"] < 1).all()
    # Both signs of lesion must read as positive contrast once they are strong and large.
    strong = rows.select(method="zero_filled", size=12, level=2, acc=2)
    assert (strong["local_contrast"] > 0.2).all()


def synthetic(loss: float, link: float, subjects=25, seed=0):
    """A table with a known loss rate and a known link between disagreement and loss."""
    rng = np.random.default_rng(seed)
    rows, clean = [], []
    for s in range(subjects):
        for contrast in ("T1", "T2", "FLAIR"):
            base = {"study": f"s{s}", "contrast": contrast, "acc": 4, "method": "unrolled"}
            clean.append(base | {"slice": 3, "ssim": 0.7, "psnr": 28, "disagreement_p95": 1.6})
            for site in range(6):
                lost = rng.random() < loss
                rows.append(
                    base
                    | {"size": 3, "level": 2, "slice": 3, "site": site, "cnr": 5}
                    | {"kept": 0.3 if lost else 0.8, "ssim": 0.7 + 0.01 * (site % 2)}
                    | {"disagreement": rng.normal(link * lost, 1), "local_contrast": rng.random()}
                )
    return Table.of(rows), Table.of(clean)


def test_analysis_finds_a_planted_effect_and_not_an_absent_one():
    plan = Plan(draws=500)
    lesions, clean = synthetic(loss=0.4, link=2.0)
    thresholds = fit_thresholds(clean)
    result = analyse(lesions, thresholds, plan)
    one, two = result["primary_1_loss_in_good_slices"], result["primary_2_disagreement"]
    assert one["loss_rate"] == pytest.approx(0.4, abs=0.08) and one["p_holm"] < 0.01
    assert two["auc"] > 0.85 and two["useful"] and two["p_holm"] < 0.01
    assert two["lost_flagged"] > two["kept_flagged"]

    # Local contrast nearly defines "lost", so losing to it must not decide usefulness.
    lesions.columns["local_contrast"] = lesions["kept"].copy()
    two = analyse(lesions, thresholds, plan)["primary_2_disagreement"]
    assert two["local_contrast_auc"] == 1 and two["gain_high"] < 0 and two["useful"]

    lesions, _ = synthetic(loss=0.05, link=0.0, seed=1)
    result = analyse(lesions, thresholds, plan)
    assert result["primary_1_loss_in_good_slices"]["p_holm"] > 0.05
    assert not result["primary_2_disagreement"]["useful"]


def test_bad_slices_and_invisible_lesions_are_left_out():
    lesions, clean = synthetic(loss=0.4, link=0.0, subjects=4)
    lesions.columns["ssim"][lesions["site"] == 0] = 0.1
    lesions.columns["cnr"][lesions["site"] == 1] = 1.0
    out = analyse(lesions, fit_thresholds(clean), Plan(draws=50))
    # Contrast kept is 0.3 or 0.8 here, so moving the limit must not change the loss rate.
    rates = [v["loss_rate"][0] for v in out["other_cut_offs"].values()]
    assert rates == [out["primary_1_loss_in_good_slices"]["loss_rate"]] * 2
    one = out["primary_1_loss_in_good_slices"]
    assert (one["lesions"], one["visible"], one["in_good_slices"]) == (72, 60, 48)


def test_loss_rate_interval_has_the_width_theory_predicts():
    """Subjects drawn twice must count twice, or the interval comes out too narrow."""
    rng = np.random.default_rng(3)
    rows = []
    for s in range(40):
        for kept in np.where(rng.random(6) < rng.uniform(0.1, 0.9), 0.2, 0.9):
            row = {"study": f"s{s:02d}", "method": "unrolled", "contrast": "T2", "acc": 4}
            rows.append(row | {"cnr": 9, "kept": kept, "ssim": 0.9})
    table = Table.of(rows)
    limits = {"unrolled/T2/4x": {"ssim": 0.5, "flag": None}}
    out = loss_in_good_slices(table, limits, Plan(draws=4000))
    rates = per_subject((table["kept"] < 0.5).astype(float), table["study"])[1]
    expected = 2 * 1.96 * rates.std() / np.sqrt(len(rates))
    assert out["loss_rate"] == pytest.approx(rates.mean())
    assert out["high"] - out["low"] == pytest.approx(expected, rel=0.08)
