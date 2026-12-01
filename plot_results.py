import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# hopper-medium-v2: таблица 1 статьи IQL и CORL (последняя политика)
PUBLISHED = {
    "BC [IQL]": 52.9, "10%BC [IQL]": 56.9, "TD3+BC [IQL]": 59.3, "CQL [IQL]": 58.5, "IQL [IQL]": 66.3,
    "BC [CORL]": 53.51, "TD3+BC [CORL]": 60.37, "CQL [CORL]": 59.08, "IQL [CORL]": 67.53,
}
DATASET_MEAN = 44.3  # средний нормированный балл эпизодов hopper-medium-v2

parser = argparse.ArgumentParser()
parser.add_argument("--dir", default="results")
parser.add_argument("--env", default="hopper-medium-v2")
parser.add_argument("--out", default="figures")
args = parser.parse_args()

runs = []
for path in sorted(glob.glob(os.path.join(args.dir, f"iql_{args.env}_*.json"))):
    with open(path) as f:
        s = json.load(f)
    runs.append((s, pd.read_csv(path[:-5] + ".csv")))
if not runs:
    raise SystemExit(f"no results in {args.dir}")

# таблица 4
rows = []
for s, _ in runs:
    rows.append({"seed": s["seed"], "final": s["final_score"], "last10": s["last10_mean"],
                 "best": s["best_score"], "minutes": s["minutes"]})
table = pd.DataFrame(rows).sort_values("seed")
agg = table[["final", "last10", "best", "minutes"]]
mean_std = {c: f"{agg[c].mean():.1f} ± {agg[c].std(ddof=0):.1f}" for c in ["final", "last10", "best"]}
mean_std["minutes"] = f"{agg['minutes'].mean():.0f}"

os.makedirs(args.out, exist_ok=True)
with open(os.path.join(args.dir, "summary.md"), "w") as f:
    f.write(f"# IQL, {args.env}\n\n")
    f.write("| seed | final | last10 | best | minutes |\n|---|---|---|---|---|\n")
    for r in table.itertuples():
        f.write(f"| {r.seed} | {r.final:.1f} | {r.last10:.1f} | {r.best:.1f} | {r.minutes:.0f} |\n")
    f.write(f"| mean ± std | {mean_std['final']} | {mean_std['last10']} | {mean_std['best']} | {mean_std['minutes']} |\n\n")
    f.write("Опубликованные результаты (hopper-medium-v2):\n\n")
    for k, v in PUBLISHED.items():
        f.write(f"- {k}: {v}\n")
print(table.to_string(index=False))
print("mean ± std:", mean_std)

# рисунок 3
length = min(len(df) for _, df in runs)
steps = runs[0][1]["step"].values[:length] / 1e6
scores = np.stack([df["score_mean"].values[:length] for _, df in runs])
qs = [df["q_mean"].values[:length] for _, df in runs]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8))
for i, sc in enumerate(scores):
    ax1.plot(steps, sc, color="C0", alpha=0.25, lw=1, label="отдельные запуски" if i == 0 else None)
ax1.plot(steps, scores.mean(0), color="C0", lw=2, label="среднее по трем запускам")
ax1.axhline(PUBLISHED["IQL [IQL]"], ls="--", color="C3", label=f"IQL в статье, {PUBLISHED['IQL [IQL]']}")
ax1.axhline(PUBLISHED["BC [IQL]"], ls="--", color="C2", label=f"BC в статье, {PUBLISHED['BC [IQL]']}")
ax1.axhline(DATASET_MEAN, ls=":", color="gray", label=f"средний балл датасета, {DATASET_MEAN}")
ax1.set_xlabel("шаг обучения, млн")
ax1.set_ylabel("нормированный балл")
ax1.set_title("а) нормированный балл")
ax1.set_ylim(0, 75)
ax1.grid(alpha=0.3)
ax1.legend(fontsize=8, loc="lower right")

for (s, _), q in zip(runs, qs):
    ax2.plot(steps, q, lw=1, label=f"запуск {s['seed']}")
ax2.set_xlabel("шаг обучения, млн")
ax2.set_ylabel("средняя оценка Q")
ax2.set_title("б) средняя оценка Q на батче")
ax2.grid(alpha=0.3)
ax2.legend(fontsize=8, ncol=3)

fig.tight_layout()
path = os.path.join(args.out, "fig3_learning_curves.png")
fig.savefig(path, dpi=200)
print("saved", path, "and", os.path.join(args.dir, "summary.md"))
