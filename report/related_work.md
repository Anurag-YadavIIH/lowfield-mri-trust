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

## What this means for the project

- "SSIM can hide lost signals" is **not new** in general. We test whether it holds
  at 0.3T with four coils, across three contrasts and with subjects as the unit.
- The likely new part is the second question: does ensemble disagreement flag
  *individual lost lesions* at low field? No paper found so far tests this.
- Trautmann et al. give a reason to expect a weak or negative result. The
  protocol must make a negative result as informative as a positive one.

This was a limited search. Do not claim novelty in the report before a fuller one.
