# Handwriting recognition study: shared evaluation

Everything here is shared by all experiments so results are comparable.
No images are stored in Git (see `datasets/README.md`).

## One-time setup
```
python -m venv .venv && .venv\Scripts\activate        # Windows
pip install -r research/requirements.txt
```
1. Download **RxHandBD.zip** from Zenodo (DOI 10.5281/zenodo.18478741), unzip it so you have
   `research/datasets/RxHandBD/Train_Set`, `Test_Set`, `Train_Label.csv`, `Test_Labels.csv`.
   The folder is git-ignored. (`RxHand Original` is the same data; skip it.)
2. Optional check: `cd research/datasets && python check_rxhand.py`
3. The split file `research/splits/rxhandbd_splits.csv` is committed. **Do not regenerate it.**
   If it is missing, someone ran it wrongly; ask before running `make_splits`.

Run every command below from the **repository root**.

## The rules (so numbers can be compared)
- **Splits are fixed:** test = official 1,115 test words; val = last 10% of the official
  training set by file order; train = the rest.
- **Test slices:** `seen` = label also in train/val; `unseen` = label never in training.
  The `unseen` slice is the "does it read letters, or memorise brands" number.
- **The test split is locked.** Tune everything on `--split val`. Use `--split test --final`
  once per finished model. Never adjust a model after seeing test results.
- **One scoring rule:** `research/eval/normalize.py` (lowercase, collapse spaces, strip edge
  punctuation). Metrics: exact match and character error rate (CER), with 95% bootstrap
  intervals. Do not write your own scorer.
- **Raw output only:** no lexicon or post-correction in a recogniser. Post-correction is a
  separate experiment.

## Adding a recogniser (Stage 2 baselines or Stage 3 models)
1. Copy `research/baselines/_template.py` to `research/baselines/<your_model>.py`.
2. Set `NAME`, and in `load()` return `recognise(pil_image) -> text` (or `(text, confidence)`).
3. Try it on the validation split:
   ```
   python -m research.eval.run_baseline research.baselines.<your_model> --split val
   ```
   `--limit 20` runs a quick check on 20 images.
4. When the model is finished:
   ```
   python -m research.eval.run_baseline research.baselines.<your_model> --split test --final
   ```
5. Commit `research/results/<NAME>__test.csv` (and `__val.csv`). Then
   `python -m research.eval.score_results` prints the full comparison table.

`research/baselines/example_tesseract.py` is only an example of the format.

## Planned Stage 2 baselines (Kashvi)
Tesseract default, Tesseract tuned (`--psm 7`, whitelist), PaddleOCR recogniser,
TrOCR handwritten checkpoint off the shelf. One file per baseline.

## Stage 3: CRNN + CTC (`research/crnn/`)
Needs PyTorch (install it from pytorch.org/get-started/locally, choosing the CUDA build; it is not in
requirements.txt because the right build depends on your machine).
```
python -m research.crnn.train --name crnn_base                 # no augmentation
python -m research.crnn.train --name crnn_aug --augment        # with augmentation
```
Trains on `train`, picks the best epoch on `val` (`--select unseen` picks on the unseen slice instead),
never reads `test`. Writes `research/checkpoints/<name>_best.pt` and `<name>_log.csv` (git-ignored).
Then score it like any other recogniser:
```
$env:CRNN_CHECKPOINT = "research/checkpoints/crnn_aug_best.pt"      # PowerShell
python -m research.eval.run_baseline research.baselines.crnn_ctc --split val
```
Early in training the model may output only blanks (CER 1.0) for the first epochs; that is normal for CTC.
Other planned Stage 3 models: TrOCR-base fine-tuned.

## Layout
```
research/
  datasets/    download + check scripts, dataset notes
  splits/      rxhandbd_splits.csv  (fixed, committed)
  eval/        normalize, metrics, make_splits, run_baseline, score_results
  baselines/   one file per recogniser
  results/     per-model prediction CSVs and summary.csv
  tests/       python -m pytest research/tests
```

## Known limits
- No writer or prescription IDs in RxHandBD, so intervals are bootstrapped over words and
  are probably slightly optimistic. The same writer may appear in train and test.
- 128 x 128 low-resolution crops, some unreadable even to a person.
- Bangladeshi brand names: handwriting transfers, the vocabulary does not.
