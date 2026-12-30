# Evaluation protocol

**Status: complete, binding once tagged.** It takes effect when its commit is
tagged `protocol-v1`. The tag must exist before the six full training runs start, and
the test lock (`src/lfmri/data/lock.py`) refuses to open the test set if this file
differs from the tagged version.

## Question

1. In accelerated 0.3T brain MRI, are small visible lesions lost in slices that have a
   good SSIM?
2. Does disagreement between networks trained from different seeds flag those losses?

A clear "no" to either question is a valid result and will be reported as such.

## Data

M4Raw v1.6 (doi:10.5281/zenodo.8056074, CC BY 4.0): healthy volunteers, 0.3T, four
coils, T1, T2 and FLAIR, 18 slices.

| Subset | Subjects | Use |
|---|---|---|
| train | 128 | training |
| Val-A | 15 | choosing checkpoints, tuning compressed sensing |
| Val-B | 15 | SSIM and flag thresholds, nothing else |
| motion | 25 | exploratory, only if time allows |
| test | 25 | one final evaluation |

No patient ID appears in more than one subset. Before the unlock, only the patient ID
field of test files has been read.

**Reference.** One repetition is undersampled and used as input. The reference is the
magnitude of the complex mean of all *other* repetitions, each aligned in-plane by a
sub-pixel shift. Rotation and through-plane motion are not corrected.

## Reconstruction

- 1D random undersampling with a fully sampled centre. "2x" and "4x" count only lines
  the scanner acquired (195 or 198), with centre fractions 0.16 and 0.08. Every method
  sees the same mask for a given subject, contrast and acceleration.
- Methods: zero-filled; compressed sensing (L1 wavelet, weight tuned on Val-A by head
  PSNR); U-Net; unrolled network with data consistency in every cascade.
- Networks: L1 loss, mixed 2x and 4x, three seeds each. The best checkpoint is the one
  with the highest mean head PSNR on Val-A.
- The reported network image is the mean of the three seeds.

## Lesions

Healthy scans contain no lesions, so lesions are synthetic.

- Discs of **3, 5, 8 and 12 mm** with a 1 mm soft edge, extending through the slice.
- Signal change relative to local white matter: **T1 -10, -20, -40%; T2 and FLAIR +15,
  +30, +60%**.
- Added to multi-coil k-space before undersampling, in the input and in every reference
  repetition, limited to the lines the scanner acquired.
- Two sites per slice in slices 3 to 5 (deep white matter), chosen by a fixed rule from
  fully sampled references. The same sites serve all methods, sizes and contrasts.

**Visible**: contrast-to-noise ratio of at least 3 in the reference. Lesions that are not
visible in the reference are counted and reported, but not tested.

**Contrast kept**: the change a lesion causes in the reconstruction divided by the change
it causes in the reference, averaged over the lesion.

**Lost**: less than 50% of the contrast is kept. In the pilot the contrast kept at 3 mm lay
close to this limit, so both primary analyses are also reported at 40% and 60%, together
with the mean contrast kept. The conclusion is taken from 50% and must mention it if the
other two disagree.

## Metrics and thresholds

- **SSIM**: 7x7 uniform window, averaged over the head, data range from the reference
  volume. SSIM depends on reference noise and test subjects have more repetitions. All
  SSIM values therefore use the validation number of references: two for T1 and T2, one
  for FLAIR.
- **Good SSIM**: at or above the Val-B median for the same method, contrast and
  acceleration, from slices without lesions.
- **Disagreement**: standard deviation over the three seeds, smoothed over 5 pixels,
  divided by the 99th percentile of the mean image, then averaged over the lesion.
- **Flag**: disagreement above the value that a typical Val-B slice exceeds in 5% of the
  inner brain (the head without its outer 22 mm). Scalp fat disagrees most, so a limit
  taken from the whole head would mark scalp and hardly anything else.
- **Local contrast** (for comparison only): mean inside the lesion against the ring around
  it, from the reconstruction alone.

Thresholds are written to `locks/thresholds.json` and committed before the unlock.

## Primary analysis

One cell: **unrolled network, 4x, 3 mm, strong contrast** (T1 -40%, T2 and FLAIR +60%),
all three contrasts together, visible lesions only. The unit is the subject.

1. **Loss despite good SSIM.** Loss rate per subject among lesions in good-SSIM slices,
   averaged over subjects. Tested against 10% with a one-sided sign-flip test
   (100,000 draws). 95% interval from resampling subjects.
2. **Disagreement as a flag.** AUC for separating lost from kept lesions, computed
   within each contrast and pooled by the number of pairs. Tested against 0.5 by
   resampling subjects (10,000 draws, one-sided).

Holm correction over these two tests at 0.05.

The flag is called **useful** only if the lower end of the 95% interval is at least 0.70.
Statistical significance alone is not enough.

Disagreement is also compared with local contrast, with an interval for the difference. This
is reported but is not a condition. All primary lesions of one contrast have the same
strength, so their contrast in the reconstruction is nearly the contrast kept, which defines
"lost". The comparison is therefore close to circular: on Val-A (4x, 3 mm, strong) local
contrast had an AUC of 0.89 for compressed sensing and 0.99 for a network trained on two
people. It also needs the position and sign of the lesion, which a reader does not have.
An earlier draft made it a condition. That was dropped after the rehearsal on Val-A showed the
circularity, before any full training. In that rehearsal disagreement itself had an AUC of
0.23, so the change did not turn a failing flag into a useful one.

If the cell has no lost lesion or no kept lesion, test 2 cannot be done. It then counts
as not significant and the reason is reported. The cell will not be changed.

## Secondary analysis

Reported with intervals, without claims of significance: all other sizes, contrasts,
accelerations and methods; the share of lost and of kept lesions that the flag marks;
each contrast alone; PSNR next to SSIM.

## Why 3 mm

A pilot on five **training** subjects simulated 90 lesions per size and signal change.
Compressed sensing at 4x lost 49 strong and 75 medium ones at 3 mm, none and 5 at 5 mm,
and none at 8 or 12 mm. At 5 mm there would be too few lost lesions to test the flag. The
original plan named 5 mm. The change was made before any network was fully trained and
before any validation or test lesion was computed.

Published sizes support it as a clinically relevant lower end:

- Multiple sclerosis lesions should generally measure at least 3 mm along their long axis
  to count for diagnosis ([Filippi et al. 2019](https://doi.org/10.1093/brain/awz144)).
- A lacune is defined as 3 to about 15 mm wide; smaller ones are more likely perivascular
  spaces ([Wardlaw et al. 2013](https://doi.org/10.1016/S1474-4422(13)70124-8)).
- In 36 adults with known or suspected multiple sclerosis, the smallest lesions found by
  hand averaged 5.7 mm at 64 mT and 2.1 mm at 3T
  ([Arnold et al. 2022](https://doi.org/10.1016/j.nicl.2022.103101)). The scanner here,
  0.3T, lies between the two, so 3 mm may be close to what it can show at all. The
  visibility rule (contrast-to-noise of at least 3) guards against testing lesions that
  nobody could see.

## Why strong contrast

Test 2 needs both lost and kept lesions. Compressed sensing at 4x lost these shares of the
270 lesions of 3 mm in the 15 Val-A subjects:

| Contrast | below 40% kept | below 50% (lost) | below 60% | visible |
|---|---|---|---|---|
| Medium | 21% | 79% | 99% | 9 of 270 |
| Strong | 7% | 52% | 96% | 269 of 270 |

Strong lesions split almost evenly at the 50% limit and are nearly all visible, even with the
few repetitions of the validation scans. The test scans have more repetitions, so most
medium lesions should be visible there too: visibility is not the reason for this choice.
Losing a strong lesion is also harder to explain away than losing a faint one. The trained
networks may split differently.

This has a cost: strong is brighter than a typical lesion. In ten people with known or
suspected multiple sclerosis, the FLAIR difference between lesion and white matter divided by
their sum averaged 0.11 to 0.13 at 64 mT, with a standard deviation of 0.06 to 0.07
([Donnay et al. 2024](https://doi.org/10.3389/fneur.2024.1330203)). That is a signal 25 to 30%
above white matter, so medium (+30%) is typical and strong (+60%, or 0.23) lies more than one
standard deviation higher. A loss of strong lesions would suggest that typical ones fare no
better. A finding that strong lesions survive would not show that typical ones do. Medium and
faint contrast are reported as secondary.

The choice rests on compressed sensing in training and Val-A subjects. It was made before
any network was fully trained and before any Val-B or test lesion was computed. A rehearsal
had already run networks trained on two people on Val-A; the choice does not use its numbers.

## Limits known in advance

- Synthetic discs are simpler than real lesions and extend through the 5 mm slice, which
  makes a 3 mm disc easier to see than a 3 mm sphere.
- The local signal change is known only for the simulated lesion. No radiologist reads
  the images.
- Only the FLAIR signal changes have a published comparison, at 64 mT and with other sequence
  timings. The T1 and T2 values are assumed. None was measured at 0.3T, so they may not match
  real lesions there. The report must say so.
- The 50% limit for "lost" and the 10% loss rate are choices, not published standards.
- Three seeds give a coarse estimate of disagreement.
- Repetitions are only aligned in-plane, so some blur remains in the reference.
- The lesion position is known when disagreement is scored. A reader would have to
  search the whole image.

## Unlocking the test set

1. All six models trained; `scripts/freeze.py` writes their hashes; hashes and thresholds
   are committed.
2. `scripts/evaluate.py test` runs once and logs the unlock in `locks/unlock_log.jsonl`.
3. `scripts/analyse.py test` runs unchanged.

Changes to this file are allowed only before the unlock. Each one gets a dated entry
below, with a reason, and a new tag.

## Amendments

None.
