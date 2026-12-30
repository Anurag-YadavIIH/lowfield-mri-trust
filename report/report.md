# Do good SSIM scores hide lost lesions in accelerated 0.3T brain MRI?

**Draft.** Methods and baselines are complete. Everything that depends on trained
networks or the test set is marked *pending*. No network result is reported here.

## Summary

*Pending. To be written after the test set has been evaluated once under `protocol.md`.*

## 1. Introduction

Low-field scanners are cheaper than conventional ones, but noisier. Skipping k-space lines
shortens the scan and makes reconstruction harder. Reconstructions are usually compared by
SSIM or PSNR, averaged over the image. A lesion a few pixels wide hardly affects such an
average.

That image scores and lesion detection can disagree is known. Herman et al. (2022) showed
it with synthetic lesions in FLAIR brain data. Two questions are studied here at 0.3T with
four coils:

1. Are small visible lesions lost in slices with a good SSIM?
2. Does disagreement between networks trained from different seeds flag those losses?

Trautmann et al. (2025) found voxelwise variance to be a weak proxy for variability in
structure volumes. A negative answer to the second question is therefore plausible, and the
analysis is built to report it clearly.

See `related_work.md` for the search so far. It was limited, so no claim of novelty is made.

## 2. Methods

### 2.1 Data

M4Raw v1.6 contains raw four-coil 0.3T data from healthy volunteers: 18 slices per volume,
256 x 256 samples, 0.94 mm pixels. Training and validation subjects have three repetitions
for T1 and T2 and two for FLAIR. Test subjects have six, six and four. Subjects are split
into 128 for training, 15 for choosing checkpoints (Val-A), 15 for setting thresholds
(Val-B) and 25 for the final test. Another 25 with deliberate motion are set aside.

One repetition is the input. The reference is the magnitude of the complex mean of the other
repetitions after sub-pixel in-plane alignment. The input never contributes to its own
reference.

### 2.2 Undersampling

The scanner acquired 195 of 256 columns for T1 and T2 and 198 for FLAIR. Acceleration counts
acquired lines only. Masks are random in one direction with a fully sampled centre of 16% at
2x and 8% at 4x.

### 2.3 Reconstruction

- **Zero-filled:** missing lines set to zero, coils combined with sensitivity maps.
- **Compressed sensing:** L1 wavelet penalty solved with FISTA. The weight was tuned on
  Val-A per contrast and acceleration.
- **U-Net:** 1.94 million parameters, corrects the zero-filled image.
- **Unrolled network:** 2.91 million parameters, six cascades, each with data consistency.

Sensitivity maps come from the sampled centre alone, for every method. Each network is
trained with three seeds on mixed 2x and 4x data, the U-Net for 50 epochs and the unrolled
network for 41. That is what fits in seven hours on one Kaggle T4, with a maximum of 50.

### 2.4 Lesions, metrics and statistics

Fixed in `protocol.md`. In short: discs of 3 to 12 mm are added to white matter in k-space
before undersampling. A lesion is visible if its contrast-to-noise ratio in the reference is
at least 3. It is lost if less than half of its contrast remains. The subject is the unit of
every test.

## 3. Results

### 3.1 Baselines

Mean over 15 Val-A subjects, inside the head. "Full" is the input repetition without
undersampling.

| Contrast | Speed-up | Method | SSIM | PSNR (dB) |
|---|---|---|---|---|
| T1 | 1x | full | 0.785 | 29.98 |
| T1 | 2x | zero-filled | 0.774 | 28.77 |
| T1 | 2x | compressed sensing | 0.822 | 30.30 |
| T1 | 4x | zero-filled | 0.641 | 24.06 |
| T1 | 4x | compressed sensing | 0.766 | 28.45 |
| T2 | 1x | full | 0.782 | 28.10 |
| T2 | 2x | zero-filled | 0.751 | 27.02 |
| T2 | 2x | compressed sensing | 0.794 | 28.15 |
| T2 | 4x | zero-filled | 0.600 | 23.69 |
| T2 | 4x | compressed sensing | 0.713 | 26.16 |
| FLAIR | 1x | full | 0.720 | 27.33 |
| FLAIR | 2x | zero-filled | 0.689 | 26.40 |
| FLAIR | 2x | compressed sensing | 0.727 | 27.55 |
| FLAIR | 4x | zero-filled | 0.555 | 22.96 |
| FLAIR | 4x | compressed sensing | 0.667 | 26.15 |

The weights were tuned on these same subjects, so the compressed sensing values are slightly
optimistic. At 2x, compressed sensing scores a higher SSIM than the full scan. It cannot
contain more information. The gain comes from smoothing noise, which is one way a good score
can mislead.

### 3.2 Lesion pilot

Five training subjects, compressed sensing and zero-filling, 1,080 lesions. The pilot was
used to choose lesion sizes and contrasts, not to test a hypothesis. All lesions are counted
here, whether or not they were visible in the reference.

![Contrast kept by lesion width](figures/pilot_contrast.png)

Mean contrast kept at 4x with the medium signal change (10th to 90th percentile):

| Method | 3 mm | 5 mm | 8 mm | 12 mm |
|---|---|---|---|---|
| Zero-filled | 47% (45 to 49) | 56% (53 to 59) | 68% (65 to 71) | 77% (74 to 80) |
| Compressed sensing | 45% (38 to 51) | 58% (52 to 65) | 73% (67 to 78) | 82% (78 to 88) |

Share lost with compressed sensing at 4x:

| Signal change | 3 mm | 5 mm | 8 mm | 12 mm |
|---|---|---|---|---|
| Faint | 82/90 | 9/90 | 0/90 | 0/90 |
| Medium | 75/90 | 5/90 | 0/90 | 0/90 |
| Strong | 49/90 | 0/90 | 0/90 | 0/90 |

These counts depend strongly on the 50% limit, because the contrast kept at 3 mm lies close
to it. For the medium change, 17, 75 and 90 of 90 lesions fall below 40%, 50% and 60%.

Zero-filling at 4x lost every 3 mm lesion at every contrast, and none that was larger. At 2x
neither method lost a lesion of 5 mm or more, and compressed sensing kept less contrast than
zero-filling in 1,079 of 1,080 cases.

### 3.3 Networks

*Pending: full training.*

### 3.4 Loss despite good SSIM (primary analysis 1)

*Pending: test set.*

### 3.5 Disagreement as a flag (primary analysis 2)

*Pending: test set.*

## 4. Limitations

- Lesions are synthetic discs in healthy brains, extend through the slice, and have a uniform
  signal change.
- Only the FLAIR signal changes could be compared with published lesions, at 64 mT (Donnay et
  al. 2024). There, medium is typical and strong is brighter than most. The T1 and T2 changes
  are assumed.
- The reference is itself an average of a few noisy repetitions, aligned only in-plane.
- One dataset, one field strength, four coils. No reader study.
- Three seeds give a coarse estimate of disagreement.

## 5. Conclusion

*Pending.*

## References

- M4Raw dataset. Zenodo, [doi:10.5281/zenodo.8056074](https://doi.org/10.5281/zenodo.8056074).
- Herman et al. 2022, [arXiv:2210.12161](https://arxiv.org/abs/2210.12161).
- Trautmann et al. 2025, [arXiv:2503.10527](https://arxiv.org/abs/2503.10527).
- Filippi et al. 2019, *Brain* 142:1858, [doi:10.1093/brain/awz144](https://doi.org/10.1093/brain/awz144).
- Wardlaw et al. 2013, *Lancet Neurology* 12:822,
  [doi:10.1016/S1474-4422(13)70124-8](https://doi.org/10.1016/S1474-4422(13)70124-8).
- Donnay et al. 2024, *Frontiers in Neurology* 15:1330203,
  [doi:10.3389/fneur.2024.1330203](https://doi.org/10.3389/fneur.2024.1330203).
- Arnold et al. 2022, *NeuroImage: Clinical* 35:103101,
  [doi:10.1016/j.nicl.2022.103101](https://doi.org/10.1016/j.nicl.2022.103101).
