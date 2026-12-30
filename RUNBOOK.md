# Runbook: from here to the final result

Steps in order. Nothing here uploads by itself: `kaggle/push.py` only uploads with
`--push`. Run everything from the repository root with the environment active.

To use the Kaggle website instead of the command line, follow `kaggle/GUIDE.md` for steps 1
to 4. It needs no API token.

## 1. Kaggle set-up (once)

1. Install the Kaggle command-line tool: `uv pip install kaggle`.
2. Create your own API token in the Kaggle settings and save it where Kaggle tells you.
   Never paste it into a chat, a file in this repository or a notebook.
3. Verify your phone number on Kaggle. Internet access and GPUs need it.

Replace `USER` below with your Kaggle user name. The commit must be on GitHub, because
Kaggle installs the code from there.

## 2. Data and timing

```powershell
python kaggle/push.py prepare-data --owner USER --push   # no GPU quota
python kaggle/push.py check --owner USER --push          # a few minutes
python kaggle/push.py timing --owner USER --push         # at most 1 GPU hour
```

Wait for each one to finish before starting the next. Then set the epochs in both files in
`configs/`:

- Epochs = 7 hours divided by the time per epoch, at most 50. The timing log prints this.
- Under 15 epochs for the unrolled network: use 4 cascades and time it again.
- Data wait above 10%: fix the loading first.

## 3. Fix the protocol

Read `protocol.md` once more. After the tag, every change needs a dated entry and a new tag.
The launcher refuses to start full training before this tag exists.

```powershell
git tag protocol-v1
git push origin main protocol-v1
```

## 4. Full training

```powershell
python kaggle/push.py train-1 --owner USER --push
python kaggle/push.py train-2 --owner USER --push
python kaggle/push.py train-3 --owner USER --push
```

Each uses up to 9 of the 30 weekly GPU hours. Runs save as they go and stop by themselves
after 7.5 hours. If one stopped early, run the matching `train-N-more` job from the same
commit.

Download each output and place the folders as `<out_root>/unet/seed0` to
`<out_root>/unrolled/seed2`.

## 5. Freeze, then open the test set once

```powershell
lfmri extract val
python scripts/evaluate.py val_b
python scripts/analyse.py thresholds    # locks/thresholds.json
python scripts/freeze.py                # locks/checkpoints.json
git add locks
git commit -m "Freeze models and thresholds"
```

Then the one final evaluation. It needs about 10 GB of free disk space.

```powershell
lfmri download test
lfmri extract test
python scripts/evaluate.py test --confirm unlock-test-once --reason "Final evaluation"
python scripts/analyse.py test
```

Commit `locks/unlock_log.jsonl` afterwards. If the evaluation was interrupted, commit that
log first and run the same command again. It continues with the next subject.

## 6. Demo and report

```powershell
python scripts/make_space.py            # app/bundle and <out_root>/space
uvicorn app.main:app                    # http://127.0.0.1:8000
```

The `space` folder is ready for a Hugging Face Docker Space. Fill in the pending parts of
`report/report.md` last.
