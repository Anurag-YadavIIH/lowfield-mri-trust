# lowfield-mri-trust

Faster brain scans from a low-field MRI scanner, with a check for small lesions that the usual quality score may miss.

**Research project. Not for medical use.**

## At a glance

- **What:** rebuilds brain images from a sped-up 0.3T scan and marks areas where the result may be wrong.
- **Question:** can an image score well on quality and still lose a small lesion, and can disagreement between models warn about it?
- **Result so far:** no final answer yet, because the full training has not run. In a pilot on 5 people, a classic method at 4x speed kept 45% of the contrast of synthetic 3 mm lesions on average, against 82% at 12 mm.
- **How:** real raw scanner data from 183 volunteers, split by person, with 25 people locked away for one final test under a written protocol.
- **Built with:** Python, PyTorch, FastAPI, Docker, Kaggle GPUs, pytest.

![Average lesion contrast kept at 4x speed, by lesion width](report/figures/pilot_contrast.png)

*Pilot: 5 training subjects, 90 lesions per point, medium contrast. Bars span the middle 80% of lesions. Small lesions fade most. Neither method here uses a neural network.*

## In plain words

An MRI scanner collects an image line by line, which takes minutes. Skipping lines makes the scan faster, and software then fills in what is missing. Low-field scanners are cheaper than the usual ones, but their images are noisier, so filling in is harder. The software can produce a clean picture in which a small lesion has quietly faded. I add artificial lesions to real scans, so I know exactly what should be there. Then I measure what is left of them, and whether the software gives any sign that something was lost.

## What I found so far

**Skipping lines weakens small lesions most.** At 4x speed and medium contrast, compressed sensing (a classic reconstruction method) kept 45% of the contrast of 3 mm lesions on average, 58% at 5 mm and 82% at 12 mm. I count a lesion as lost when less than half of its contrast is left. By that rule 75 of 90 lesions of 3 mm were lost, and 5 of 90 at 5 mm. The count depends heavily on the rule: with a limit of 40% it would be 17 of 90 at 3 mm. The final analysis therefore reports several limits. This pilot was used to choose lesion sizes. It is not a test of the main question.

**A better quality score did not mean better lesions.** At 2x speed, compressed sensing scored higher than simple zero-filling in all 15 validation subjects. Yet in the pilot it kept less lesion contrast than zero-filling in 1,079 of 1,080 cases.

**The quality score itself can mislead on noisy scans.** Compressed sensing at 2x scored higher than the complete scan it was made from (T1 SSIM 0.822 against 0.785, where 1 is a perfect match). Smoothing away noise raises the score, even though no information was added.

The networks have only been trained on two people, to check that the code works. Their numbers are not results, so they are not shown here.

## Why you can trust it

- **Split by person.** No patient ID appears in two groups. The 25 test subjects are locked by [code](src/lfmri/data/lock.py) that needs a tagged protocol before it opens them.
- **Rules before results.** The [protocol](protocol.md) sets lesion sizes, thresholds and statistical tests before full training. It is fixed by the git tag `protocol-v1`.
- **Tested.** The physics is checked against phantoms with known answers. Training is killed and resumed on purpose, and must give the same result as a run without a break.
- **A negative answer counts.** [Earlier work](report/related_work.md) gives reasons to expect that model disagreement is a weak warning. The analysis reports that outcome just as clearly.

## Worth a closer look

- **A bug that looked like physics.** T1 images at 4x lost 11% of their signal. The cause was coil sensitivity maps that were too coarse in one direction. Fixing it raised compressed sensing from 24.8 to 28.5 dB. See [coils.py](src/lfmri/physics/coils.py).
- **Honest speed-up factors.** The scanner fills only 195 to 198 of 256 columns. Counting the empty ones would inflate "4x", so only acquired lines count. See [masks.py](src/lfmri/physics/masks.py).
- **Lesions in the raw data.** Lesions are added before lines are skipped, in every coil and every repeat, so each method has to recover them from the same incomplete data. See [insert.py](src/lfmri/lesions/insert.py).
- **The input never grades itself.** The reference image is built only from the repeats that were not used as input, after aligning them. See [cases.py](src/lfmri/data/cases.py).

## Quick start

Tested on Windows 11 with Python 3.12, PowerShell and [uv](https://docs.astral.sh/uv/). PyTorch is a download of several gigabytes.

```powershell
git clone https://github.com/Anurag-YadavIIH/lowfield-mri-trust.git
cd lowfield-mri-trust
uv venv --python 3.12
uv pip install -e ".[nn,app,dev]"
uv run --no-sync pytest
```

The 104 tests need no dataset and took under 3 minutes on a laptop. To work with real scans, copy `paths.example.yaml` to `paths.local.yaml`, set your folders, and run `uv run --no-sync lfmri download val`.

The demo needs trained models, which are not published yet. With models in place, `python scripts/make_space.py` builds the demo folder and `uvicorn app.main:app` starts it.

## Repository map

| Folder | Contents |
|---|---|
| `src/lfmri` | The core package: data, physics, baselines, networks, training, lesions, evaluation |
| `configs` | One settings file per network |
| `scripts` | Baselines, lesion pilot, evaluation, analysis, demo assembly |
| `kaggle` | Thin notebook and job list for GPU training at a fixed commit |
| `app` | The FastAPI demo and its Dockerfile |
| `report` | Report draft, related work, figures |
| `tests` | Automated tests |

## Status and limitations

| Part | State |
|---|---|
| Data handling, splits, classic baselines | Done, checked on real scans |
| Networks and resumable training | Done, tried on 2 people only |
| Evaluation and statistics | Rehearsed on 15 validation subjects with test models, waiting for trained models |
| Demo | Runs locally with test models. The Docker image has not been built yet, and nothing is deployed |
| Protocol | Fixed, tagged `protocol-v1` |
| Full training, test set, final report | Not done |

- The lesions are artificial discs in healthy brains. Real lesions vary more.
- No radiologist has looked at the images.
- All scans come from one dataset and one field strength.
- 25 test subjects can show a medium-sized effect, not a small one.

## How this was built

I set the research question, the limits and the decisions. An AI coding assistant (Claude) wrote much of the code and text under my direction.

## Data, credits and licence

Raw scans: M4Raw, [doi:10.5281/zenodo.8056074](https://doi.org/10.5281/zenodo.8056074), CC BY 4.0. Thank you to the volunteers and the authors who shared it. This repository holds no scan data.

The code is under the [MIT licence](LICENSE). The scans keep their own licence, CC BY 4.0.

## Contact

Anurag Yadav, [GitHub](https://github.com/Anurag-YadavIIH)
