"""Turn results/metrics.json into the Markdown tables used in the README (results/summary.md)."""

import json
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "results"
m = json.loads((R / "metrics.json").read_text())
lines = ["| Model | Test accuracy | Train time |", "|---|---|---|"]
for name, v in m["models"].items():
    lines.append(f"| {name} | **{v['test_accuracy']:.2%}** | {v['train_seconds']:.0f} s |")
lines += ["", "Most confused letter pairs (CNN, test set, both directions):", "",
          "| Pair | Errors | Direction |", "|---|---|---|"]
for p in m["most_confused_pairs"]:
    a, b = p["pair"].split("/")
    lines.append(f"| {p['pair']} | {p['total']} | {a}→{b}: {p[f'{a}->{b}']}, {b}→{a}: {p[f'{b}->{a}']} |")
per = m["cnn_per_letter"]
worst = sorted(per.items(), key=lambda kv: kv[1]["f1-score"])[:5]
best = sorted(per.items(), key=lambda kv: -kv[1]["f1-score"])[:3]
lines += ["", "Per-letter precision / recall (CNN): hardest 5 and easiest 3 by F1:", "",
          "| Letter | Precision | Recall | F1 |", "|---|---|---|---|"]
lines += [f"| {k} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1-score']:.3f} |" for k, v in worst + best]
lines += ["", "<details><summary>All 26 letters</summary>", "", "| Letter | Precision | Recall | F1 |",
          "|---|---|---|---|"]
lines += [f"| {k} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1-score']:.3f} |" for k, v in per.items()]
lines += ["", "</details>", ""]
(R / "summary.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines[:20]))
