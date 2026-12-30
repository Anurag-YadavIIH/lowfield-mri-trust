# Related work (first pass, week 1)

Read from arXiv abstracts and HTML pages. Items marked * were read partly through
a summary and must be re-read before they are cited in the report.

| Paper | Data | Lesions or signals | SSIM against detection | Uncertainty as a lost-lesion flag |
|---|---|---|---|---|
| [Herman et al. 2022](https://arxiv.org/abs/2210.12161) | fastMRI FLAIR brain | Synthetic, added in k-space | Yes: SSIM favoured 3x, human observers 2x | No |
| [Yu et al. 2026](https://arxiv.org/abs/2602.22535)* | Simulated brain | Synthetic, white matter | Yes: U-Net gains SSIM, loses task performance | No |
| [Trautmann et al. 2025](https://arxiv.org/abs/2503.10527) | Calgary-Campinas T1 | None (structure volumes) | No | No: voxelwise variance was a weak proxy for volume variability |
| [Eldaly et al. 2026](https://arxiv.org/abs/2606.17343)* | Includes M4Raw T2 | None | No | No: compared with overall error only |
| [Morshuis et al. 2025](https://arxiv.org/abs/2507.00670) | fastMRI+ knee | Real, annotated | No | No: diverse outputs used to raise recall |
| [Caliva et al. 2020](https://arxiv.org/abs/2011.00070) | fastMRI knee | Real and adversarial | No | No |

## Lesion sizes

Found through PubMed; the size statements were checked in the open full texts.

| Paper | What it says |
|---|---|
| [Filippi et al. 2019](https://doi.org/10.1093/brain/awz144) | Multiple sclerosis lesions should generally be at least 3 mm along the long axis |
| [Wardlaw et al. 2013](https://doi.org/10.1016/S1474-4422(13)70124-8) | Lacunes are 3 to about 15 mm wide |
| [Arnold et al. 2022](https://doi.org/10.1016/j.nicl.2022.103101) | Smallest lesions found by hand: 5.7 ± 1.3 mm at 64 mT, 2.1 ± 0.6 mm at 3T (36 adults) |

## Lesion brightness

[Donnay et al. 2024](https://doi.org/10.3389/fneur.2024.1330203), found through PubMed, report
lesion conspicuity in FLAIR at 64 mT for ten people with known or suspected multiple sclerosis.
Conspicuity c is (lesion - white matter) / (lesion + white matter), so the signal change is
2c / (1 - c).

| Image | c (mean ± SD) | Mean signal change |
|---|---|---|
| Axial | 0.11 ± 0.06 | +25% |
| Coronal | 0.13 ± 0.07 | +30% |

The values are from Table 2. The abstract gives 0.13 ± 0.07 for the axial image instead, so the
two may be swapped somewhere. The number of lesions is not stated. The changes simulated here,
+15%, +30% and +60%, correspond to c = 0.07, 0.13 and 0.23.

Still missing: values for T1 and T2, and any measured at 0.3T.

## What this means for the project

- "SSIM can hide lost signals" is **not new** in general. We test whether it holds
  at 0.3T with four coils, across three contrasts and with subjects as the unit.
- The likely new part is the second question: does ensemble disagreement flag
  *individual lost lesions* at low field? No paper found so far tests this.
- Trautmann et al. give a reason to expect a weak or negative result. The
  protocol must make a negative result as informative as a positive one.

This was a limited search. Do not claim novelty in the report before a fuller one.
