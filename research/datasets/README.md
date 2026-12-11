# Datasets for the handwritten prescription study

Images are **not** stored in this repository. This folder holds the scripts and
notes needed to download and check them. Run the scripts from inside this folder.

## Datasets

| Dataset | What it is | Size | Licence | Role |
|---|---|---|---|---|
| MIRAGE-100 | Full-page simulated Indian prescriptions; one label per page: the list of medicines | 100 pages | CC BY-ND 4.0 | Indian test set |
| RxHandBD | Cropped single handwritten words from Bangladeshi prescriptions, with text labels | 5,578 words (4,463 train / 1,115 test) | MIT | Fine-tuning and word-level test |
| Doctor's Handwritten Prescription BD | Word crops, 78 medicine names, 60 images each | 4,680 words | ODbL (Kaggle); free for research use | Second word-level source; closed 78-class test (no unseen slice) |

### MIRAGE-100
- Source: huggingface.co/datasets/chaithanyakota/100-handwritten-medical-records
- Paper: Mankash, Kota, De, Prakash, Jadhav. *MIRAGE: Multimodal Identification and
  Recognition of Annotations in Indian General Prescriptions.* arXiv:2410.09729.
- Records are **simulated** (written by doctors), not real clinic prescriptions.
- Label format: one text field, `medicines`, comma-separated, capitals, e.g.
  `GLIMY TAB 4MG, TELMA 40MG TAB`. No word positions, doses or writer IDs.
- CC BY-ND 4.0 forbids distributing modified versions: do **not** commit the images
  or re-saved copies. Credit the authors. Fetch with `download_mirage100.py`.

### RxHandBD
- Source: zenodo.org/records/18478741 (DOI 10.5281/zenodo.18478741)
- Author: Md. Masudul Islam, Bangladesh University of Business and Technology.
- Files and md5 (from the Zenodo record):
  - `RxHandBD.zip`  c096859fcccb33655edaf34e4c1e7a06
  - `RxHand Original.zip`  993b64bdf2a6a08a036aeb9a958cc9a5
- Download both zips from Zenodo and unzip them into this folder.

## Findings from `check_rxhand.py` (run on the real data)

- 5,578 images, every one has a label, none empty.
- `RxHand Original` and `RxHandBD` are the same data: labels match on all 5,578 ids
  and 50 of 50 sampled images are byte-identical. Use `RxHandBD`.
- All 300 sampled images are 128 x 128 pixels.
- Official split is by file order (test = P0001-P1115, train = P1116 onwards).
  - 1,277 unique training labels, 449 unique test labels.
  - 684 of 1,115 test samples (61.3%) have a label that also appears in training.
  - **431 test samples (38.7%) have labels never seen in training**; these are the
    ones that test reading rather than memorising.
  - 822 of 1,277 training labels (64%) occur only once.
- Labels are not only drug names: they include dosage forms and instruction words
  (`tablet`, `diet`, `injection`). About 12% have two or more words and 3.6% contain digits.
- Writers are not identified, so the same doctor's handwriting may appear in both
  train and test.

## Planned evaluation slices (RxHandBD test set)
1. all 1,115 test words
2. 684 words whose label is also in training
3. 431 words whose label is not in training

Normalise labels (lowercase, collapse spaces, strip trailing punctuation) before comparing.

## Scripts

| Script | What it does |
|---|---|
| `download_mirage100.py` | Saves MIRAGE-100 images, `labels.csv` and a sha256 `manifest.csv`. Accepts a downloaded `.parquet` file as an argument if the Hub download fails. |
| `inspect_rxhand.py` | Read-only listing of the unzipped RxHandBD folders. |
| `check_rxhand.py` | Read-only integrity, duplicate and train/test overlap checks. |

Setup: `pip install pillow pyarrow datasets` (inside a virtual environment).

## Limitations recorded so far
- Bangladeshi brand names differ from Indian brands: handwriting transfers, vocabulary does not.
- MIRAGE-100 is simulated and small (100 pages).
- RxHandBD images are low-resolution (128 x 128), blurry, and some words are unreadable
  even to a person; a few crops include stray strokes from neighbouring text.
- No real clinic prescriptions are used.
