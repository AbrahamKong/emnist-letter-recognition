"""Train and evaluate three letter classifiers on EMNIST Letters, then export the CNN to ONNX.

  python src/train.py            # full run (about 10 min on an Apple Silicon laptop)
  python src/train.py --quick    # small subset, to check the pipeline

The test split is used once, at the end. Model choices (CNN epoch) use a validation
split carved out of the training set.
"""

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from skimage.feature import hog  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

import data  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS, DOCS = ROOT / "results", ROOT / "docs"
SEED = 0


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ------------------------------------------------------------- baselines ---

def hog_features(x):
    return np.stack([hog(img, orientations=9, pixels_per_cell=(7, 7), cells_per_block=(2, 2)) for img in x])


def run_logreg(xtr, ytr, xte):
    clf = LogisticRegression(max_iter=200, C=0.1, random_state=SEED)
    clf.fit(xtr.reshape(len(xtr), -1) / 255.0, ytr)
    return clf.predict(xte.reshape(len(xte), -1) / 255.0)


def run_hog_rf(xtr, ytr, xte):
    clf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED)
    clf.fit(hog_features(xtr), ytr)
    return clf.predict(hog_features(xte))


# ------------------------------------------------------------------- CNN ---

class LetterCNN(nn.Module):
    """Input: (N, 1, 28, 28) floats in [0, 1], white letter on black. Output: 26 logits."""

    def __init__(self):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                nn.MaxPool2d(2), nn.Dropout(0.1))
        self.features = nn.Sequential(block(1, 32), block(32, 64))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(128, 26))

    def forward(self, x):
        return self.head(self.features((x - 0.17) / 0.33))


def augment(xb):
    """Small random rotation / scale / shift, so hand-drawn input in the demo is less of a shock."""
    n = xb.shape[0]
    ang = (torch.rand(n, device=xb.device) - 0.5) * (2 * np.pi * 12 / 360)
    sc = 1 + (torch.rand(n, device=xb.device) - 0.5) * 0.2
    tx, ty = ((torch.rand(2, n, device=xb.device) - 0.5) * 0.2)
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, xb.shape, align_corners=False)
    return F.grid_sample(xb, grid, align_corners=False)


def predict(model, x, device, bs=2048):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            xb = torch.tensor(x[i:i + bs], dtype=torch.float32, device=device).unsqueeze(1) / 255.0
            out.append(model(xb).argmax(1).cpu().numpy())
    return np.concatenate(out)


def run_cnn(xtr, ytr, xva, yva, epochs, device, log):
    model = LetterCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(xtr) / 256))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    xt = torch.tensor(xtr, dtype=torch.float32).unsqueeze(1) / 255.0
    yt = torch.tensor(ytr)
    g = torch.Generator().manual_seed(SEED)
    best, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xt), generator=g)
        for i in range(0, len(xt), 256):
            idx = perm[i:i + 256]
            xb, yb = augment(xt[idx].to(device)), yt[idx].to(device)
            loss = F.cross_entropy(model(xb), yb, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        val = accuracy_score(yva, predict(model, xva, device))
        log.append({"epoch": ep + 1, "val_accuracy": round(val, 4)})
        print(f"  epoch {ep + 1}/{epochs}  val acc {val:.4f}")
        if val > best:
            best, best_state = val, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


# ------------------------------------------------------------ reporting ---

def confused_pairs(cm, top=10):
    pairs = []
    for i in range(26):
        for j in range(i + 1, 26):
            pairs.append((int(cm[i, j] + cm[j, i]), data.LETTERS[i], data.LETTERS[j], int(cm[i, j]), int(cm[j, i])))
    return sorted(pairs, reverse=True)[:top]


def plot_confusion(cm, path, title):
    norm = cm / cm.sum(1, keepdims=True)
    off = norm.copy()
    np.fill_diagonal(off, np.nan)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(off, cmap="Reds", vmin=0, vmax=np.nanmax(off))
    ax.set_xticks(range(26), data.LETTERS)
    ax.set_yticks(range(26), data.LETTERS)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title + " (off-diagonal share of each true letter; diagonal hidden)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_errors(x, y, pred, path, n=32):
    wrong = np.where(y != pred)[0]
    wrong = np.sort(np.random.default_rng(SEED).choice(wrong, size=min(n, len(wrong)), replace=False))
    fig, axes = plt.subplots(4, 8, figsize=(10, 5.6))
    for ax, i in zip(axes.flat, wrong):
        ax.imshow(x[i], cmap="gray")
        ax.set_title(f"{data.LETTERS[y[i]]}→{data.LETTERS[pred[i]]}", fontsize=10)
        ax.axis("off")
    fig.suptitle("Random sample of CNN mistakes on the test set (true → predicted)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def export_onnx(model, x_test, y_test):
    model = model.cpu().eval()
    path = DOCS / "model.onnx"
    torch.onnx.export(model, torch.zeros(1, 1, 28, 28), path, input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17,
                      dynamo=False)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(path))
    xs = x_test[:2000].astype(np.float32)[:, None] / 255.0
    onnx_pred = sess.run(None, {"image": xs})[0].argmax(1)
    with torch.no_grad():
        torch_pred = model(torch.tensor(xs)).argmax(1).numpy()
    agree = float((onnx_pred == torch_pred).mean())
    # A few real test images for the page's self-test (?selftest=1).
    rng = np.random.default_rng(SEED)
    pick = [int(rng.choice(np.where(y_test == c)[0])) for c in range(26) for _ in range(2)]
    samples = [{"label": data.LETTERS[y_test[i]], "pixels": x_test[i].flatten().tolist()} for i in pick]
    (DOCS / "samples.json").write_text(json.dumps(samples))
    return agree, path.stat().st_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--epochs", type=int, default=12)
    a = ap.parse_args()
    seed_everything()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    t0 = time.time()
    x, y = data.load(train=True)
    x_test, y_test = data.load(train=False)
    if a.quick:
        rng = np.random.default_rng(SEED)  # random subsets: the files are not shuffled by class
        i, j = rng.choice(len(x), 12000, replace=False), rng.choice(len(x_test), 4000, replace=False)
        x, y, x_test, y_test = x[i], y[i], x_test[j], y_test[j]
        a.epochs = 2
    x_tr, x_va, y_tr, y_va = train_test_split(x, y, test_size=0.1, stratify=y, random_state=SEED)
    print(f"train {len(x_tr):,}  val {len(x_va):,}  test {len(x_test):,}  device {device}")
    # EMNIST letters fill most of the frame; the browser demo scales drawings to match this.
    nz = [(np.argwhere(im > 30)) for im in x[:5000]]
    box = float(np.mean([max(np.ptp(p[:, 0]), np.ptp(p[:, 1])) + 1 for p in nz if len(p)]))

    results, preds, log = {}, {}, []
    for name, fn in [("Logistic regression (pixels)", lambda: run_logreg(x_tr, y_tr, x_test)),
                     ("Random forest (HOG features)", lambda: run_hog_rf(x_tr, y_tr, x_test)),
                     ("CNN (PyTorch)", None)]:
        t = time.time()
        print(name)
        if fn is None:
            model = run_cnn(x_tr, y_tr, x_va, y_va, a.epochs, device, log)
            pred = predict(model, x_test, device)
        else:
            pred = fn()
        secs = time.time() - t
        preds[name] = pred
        results[name] = {"test_accuracy": round(accuracy_score(y_test, pred), 4), "train_seconds": round(secs, 1)}
        print(f"  test acc {results[name]['test_accuracy']:.4f}  ({secs:.0f}s)")

    cnn = preds["CNN (PyTorch)"]
    cm = confusion_matrix(y_test, cnn, labels=range(26))
    report = classification_report(y_test, cnn, labels=list(range(26)), target_names=data.LETTERS, output_dict=True, digits=4, zero_division=0)
    RESULTS.mkdir(exist_ok=True)
    DOCS.mkdir(exist_ok=True)
    plot_confusion(cm, RESULTS / "confusion_cnn.png", "CNN confusion matrix")
    plot_errors(x_test, y_test, cnn, RESULTS / "cnn_mistakes.png")
    agree, size = export_onnx(model, x_test, y_test)
    out = {
        "quick": a.quick, "seed": SEED, "device": str(device), "sizes": {"train": len(x_tr), "val": len(x_va),
                                                                       "test": len(x_test)},
        "models": results, "cnn_epochs": log,
        "cnn_per_letter": {k: {m: round(v[m], 4) for m in ("precision", "recall", "f1-score")}
                           for k, v in report.items() if k in data.LETTERS},
        "most_confused_pairs": [{"pair": f"{a_}/{b_}", "total": t_, f"{a_}->{b_}": ab, f"{b_}->{a_}": ba}
                                for t_, a_, b_, ab, ba in confused_pairs(cm)],
        "onnx": {"agreement_with_pytorch_on_2000_test_images": agree, "bytes": size},
        "mean_letter_box_px": round(box, 2), "total_seconds": round(time.time() - t0, 1),
    }
    (RESULTS / "metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("models", "most_confused_pairs", "onnx", "mean_letter_box_px",
                                          "total_seconds")}, indent=1))


if __name__ == "__main__":
    main()
