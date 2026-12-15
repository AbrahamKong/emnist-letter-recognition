# Handwritten letter recognition (EMNIST Letters)

**[Live demo: draw a letter in your browser](https://abrahamkong.github.io/emnist-letter-recognition/)**: a CNN running
client-side with ONNX Runtime Web, no server.

![demo](results/demo.png)

This is my from-scratch rewrite of a 2021 graduate-school **group project**,
[coryroyce/emnist_letter_exploration_and_prediction](https://github.com/coryroyce/emnist_letter_exploration_and_prediction)
(contributors: coryroyce, akanksha0911, AbrahamKong, Karishma-Kuria). In the original I worked on deploying the
Streamlit app to Heroku. Everything here (data pipeline, models, evaluation, browser demo) was rebuilt and re-run.

## What the original got wrong, and what changed

| # | Original | Why it matters | This repo |
|---|---|---|---|
| 1 | `fit(validation_data=(x_test, y_test))`: the test set was the validation set, and was used to compare model versions | The reported test accuracy (91.5% / 93.0%) is optimistic | 10% validation split carved from the training set picks the epoch; the official test split is used **once**, at the end |
| 2 | No seed for training | Results change every run | Fixed seed (`SEED = 0`) for Python, NumPy, PyTorch and the data split |
| 3 | Only CNNs, no baseline | Can't tell what the CNN adds | Logistic regression and HOG + random forest baselines |
| 4 | Class set changed between versions (26 → 37 classes, a `#TODO` to switch splits left in) | 91.5% and 93.0% aren't comparable | One fixed task: EMNIST **Letters**, 26 classes, official train / test split |
| 5 | Accuracy and a classification report only | Doesn't show *which* letters fail | Per-letter precision / recall, confusion matrix, most-confused pairs, gallery of mistakes |
| 6 | Demo resized the whole 200×200 canvas to 28×28 | Drawn letters look nothing like EMNIST training images | Browser preprocessing mirrors EMNIST: crop to the letter, centre, scale to EMNIST's mean letter size (23.68 of 28 px, measured), light blur |
| 7 | EMNIST's transposed image storage handled implicitly | Easy to train on sideways letters | Transposed back once in `src/data.py`; model, plots and demo all use upright images |
| 8 | Streamlit + Heroku; pinned `tensorflow-cpu==2.7.0` | Heroku app is gone (404); the pins don't install on Apple Silicon | Static page on GitHub Pages; ONNX model (1.9 MB) runs in the browser |
| 9 | The same 4 MB model file committed twice | Repo bloat | One ONNX file, produced by the training script |

## Data

[EMNIST Letters](https://www.nist.gov/itl/products-and-services/emnist-dataset): 28×28 grayscale handwritten letters,
26 classes with upper and lower case merged. Official split: 124,800 training images (4,800 per letter) and 20,800 test
images (800 per letter). Downloaded by torchvision on first run, not committed. Training was split
112,320 / 12,480 (train / validation, stratified).

## Methods

- **Logistic regression** on raw pixels (C = 0.1, 200 L-BFGS iterations).
- **Random forest** (300 trees) on HOG features (9 orientations, 7×7 cells).
- **CNN** (PyTorch): two blocks of Conv-BN-ReLU ×2 + max-pool (32, 64 channels), dense 128, dropout. Small random
  rotation / scale / shift augmentation, label smoothing 0.05, AdamW with one-cycle LR, 12 epochs on Apple-Silicon MPS.
  The epoch with the best validation accuracy (epoch 9, 95.49%) is kept.

## Results (official test split, 20,800 images)

| Model | Test accuracy | Train time |
|---|---|---|
| Logistic regression (pixels) | **72.36%** | 21 s |
| Random forest (HOG features) | **89.11%** | 87 s |
| CNN (PyTorch) | **95.25%** | 330 s |

Most confused letter pairs (CNN, test set, both directions):

| Pair | Errors | Direction |
|---|---|---|
| I/L | 336 | I→L: 189, L→I: 147 |
| G/Q | 151 | G→Q: 92, Q→G: 59 |
| U/V | 50 | U→V: 32, V→U: 18 |
| I/J | 31 | I→J: 8, J→I: 23 |
| D/O | 24 | D→O: 14, O→D: 10 |
| H/N | 21 | H→N: 11, N→H: 10 |
| V/Y | 19 | V→Y: 18, Y→V: 1 |
| X/Y | 18 | X→Y: 10, Y→X: 8 |
| A/Q | 18 | A→Q: 4, Q→A: 14 |
| C/E | 14 | C→E: 10, E→C: 4 |

Per-letter precision / recall (CNN): hardest 5 and easiest 3 by F1:

| Letter | Precision | Recall | F1 |
|---|---|---|---|
| I | 0.775 | 0.745 | 0.760 |
| L | 0.761 | 0.795 | 0.777 |
| G | 0.898 | 0.860 | 0.879 |
| Q | 0.877 | 0.897 | 0.887 |
| V | 0.947 | 0.939 | 0.943 |
| P | 0.989 | 0.994 | 0.991 |
| M | 0.986 | 0.994 | 0.990 |
| S | 0.991 | 0.989 | 0.990 |

<details><summary>All 26 letters</summary>

| Letter | Precision | Recall | F1 |
|---|---|---|---|
| A | 0.952 | 0.973 | 0.962 |
| B | 0.990 | 0.985 | 0.988 |
| C | 0.979 | 0.979 | 0.979 |
| D | 0.966 | 0.970 | 0.968 |
| E | 0.977 | 0.986 | 0.981 |
| F | 0.987 | 0.974 | 0.981 |
| G | 0.898 | 0.860 | 0.879 |
| H | 0.968 | 0.971 | 0.969 |
| I | 0.775 | 0.745 | 0.760 |
| J | 0.982 | 0.946 | 0.964 |
| K | 0.991 | 0.983 | 0.987 |
| L | 0.761 | 0.795 | 0.777 |
| M | 0.986 | 0.994 | 0.990 |
| N | 0.968 | 0.968 | 0.968 |
| O | 0.980 | 0.971 | 0.976 |
| P | 0.989 | 0.994 | 0.991 |
| Q | 0.877 | 0.897 | 0.887 |
| R | 0.977 | 0.971 | 0.974 |
| S | 0.991 | 0.989 | 0.990 |
| T | 0.981 | 0.985 | 0.983 |
| U | 0.961 | 0.945 | 0.953 |
| V | 0.947 | 0.939 | 0.943 |
| W | 0.991 | 0.988 | 0.989 |
| X | 0.969 | 0.980 | 0.975 |
| Y | 0.944 | 0.981 | 0.962 |
| Z | 0.982 | 0.998 | 0.990 |

</details>

![confusion matrix](results/confusion_cnn.png)

![mistakes](results/cnn_mistakes.png)

**Reading the errors.** The two big confusions are I/L (336 errors) and G/Q
(151). EMNIST Letters merges upper and lower case, so a lowercase *l* and an
uppercase *I* are often the same vertical stroke, and a handwritten *g* and *q* differ only in the tail; many of these
are ambiguous even to a person. Everything else is small by comparison.

**The browser model is the same model.** The exported ONNX file agrees with PyTorch on
100% of 2,000 test images. The page's built-in self-test
(`?selftest=1`) pushes real EMNIST test images through the full browser pipeline (scale up, crop, centre, resize,
classify): 51 of 52 correct; and 10 of 10 letters drawn with strokes (L T O C V X Z N E H) are recognised.

The full run took 7.3 minutes on an Apple Silicon laptop. Raw numbers: `results/metrics.json`.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/train.py           # trains all three, writes results/ and docs/model.onnx
.venv/bin/python src/train.py --quick   # small subset, ~15 s, to check the pipeline
.venv/bin/python src/report.py          # results/summary.md (the tables above)
cd docs && python3 -m http.server 8000  # demo at http://localhost:8000 ; self-test at /?selftest=1
```

## Known limitations

- **I/L and G/Q are partly unresolvable** in EMNIST Letters because upper and lower case share a label.
- **Logistic regression did not fully converge** in 200 iterations (scikit-learn warns); it is a floor, not a tuned model.
- **Not bit-for-bit reproducible on MPS.** Seeds are fixed, but some GPU kernels are non-deterministic; run-to-run
  variation was not measured.
- **Real-user accuracy is not measured.** The self-test covers EMNIST images and synthetic strokes; mouse or finger
  drawing differs from EMNIST's scanned pen strokes, so expect lower accuracy on unusual handwriting.
- One letter at a time; no words, digits or punctuation.
