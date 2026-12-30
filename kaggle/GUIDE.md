# Running on Kaggle by hand

You need one file: `kaggle/lfmri_kaggle.ipynb`. You upload it once per step and change one
line, `STEP`. No token, password or data upload is needed: the notebook downloads the scans
from Zenodo and the code from GitHub. Menu names may differ slightly on your screen.

Two rules save time and quota:

- Always start with **Save Version > Save & Run All (Commit)**. It runs in the background, so
  you can close the browser. Running cells in the editor stops when you leave.
- If the editor started a session, stop it with the power button. An open GPU session uses
  your weekly hours even when it does nothing.

## Step 0: Account, once

In your Kaggle account settings, verify your phone number. Without it, GPUs and internet
access stay locked.

## Step 1: Set up the data

1. On Kaggle choose **Create > New Notebook**, then **File > Import Notebook** and upload
   `lfmri_kaggle.ipynb`.
2. Rename the notebook at the top to exactly `lfmri-prepare-data`.
3. In the settings on the right, set **Accelerator: None** and **Internet: On**.
4. Leave the first cell as it is: `STEP = "prepare-data"`.
5. **Save Version > Save & Run All (Commit) > Save**.

It downloads 15.7 GB, checks it, and writes about 18.5 GB of training data. How long this
takes depends on Zenodo. It uses no GPU hours and must finish within 12 hours. The test
scans are never downloaded.

It worked if the log ends like this:

```
1264 volumes from 158 scan sessions, all complete
...
18.5 GB saved. prepare-data is finished.
```

Leave the notebook private. Its output is now your dataset, so there is nothing to upload.

## Step 2: Measure the speed

1. Import `lfmri_kaggle.ipynb` again as a new notebook and rename it `lfmri-timing`.
2. Change the first cell to `STEP = "timing"`.
3. **Add Input**, filter by your own work and notebooks, and add `lfmri-prepare-data`.
4. Set **Accelerator: GPU T4 x2** and **Internet: On**.
5. **Save Version > Save & Run All (Commit) > Save**.

Near the end of the log there are two lines per network. Copy these four lines:

```
[gpu 0] unet on Tesla T4, ...: ... slices/s, data wait ...
[gpu 0] epochs of 18,432 slices in 7 h: ...
[gpu 1] unrolled on Tesla T4, ...: ... slices/s, data wait ...
[gpu 1] epochs of 18,432 slices in 7 h: ...
```

## Step 3: Fix the epochs and the protocol

This happens on the laptop, before any training.

1. Set `epochs` in `configs/unet.yaml` and `configs/unrolled.yaml`: the measured number
   rounded down, at most 50.
2. If the unrolled network gets fewer than 15 epochs, set `cascades: 4` and repeat step 2. If
   the data wait is above 10%, fix the loading first.
3. Commit, tag `protocol-v1`, and push both to GitHub (see `RUNBOOK.md`, section 3).

Training always uses the code at that tag. That is why the epochs must be set first.

## Step 4: Train

Repeat this three times, with `train-1`, `train-2` and `train-3`:

1. Import `lfmri_kaggle.ipynb` as a new notebook and rename it, for example, `lfmri-train-1`.
2. Set `STEP = "train-1"`.
3. **Add Input:** `lfmri-prepare-data`.
4. **Accelerator: GPU T4 x2**, **Internet: On**.
5. **Save Version > Save & Run All (Commit) > Save**.

Each run trains two networks and stops by itself after about 7.5 hours. Check your remaining
GPU hours before each one.

If a run stopped before its last epoch, import the notebook once more with
`STEP = "train-1-more"` and add **two** inputs: `lfmri-prepare-data` and `lfmri-train-1`.

## Step 5: Bring the results home

Open each training notebook, go to **Output**, and download it. Place the folders in the
output folder of the laptop as `unet/seed0` to `unrolled/seed2`. Then continue with
`RUNBOOK.md`, section 5.

## If it stops

| Message | What to do |
|---|---|
| GitHub cannot be reached | Turn Internet on. If the switch is missing, verify your phone number |
| found 0 GPU, or found 1 GPU | Choose GPU T4 x2, not P100 |
| this step needs no GPU | Set the accelerator to None |
| the training data is not attached | Add the output of `lfmri-prepare-data` as input |
| protocol-v1 is not on GitHub yet | Do step 3 first |
| MD5 mismatch, or repeated retries | Zenodo had a problem. Run the same version again |
| several datasets found | `lfmri-prepare-data` is attached twice. Remove one |
