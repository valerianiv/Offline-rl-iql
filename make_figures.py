"""Рисунки 2 и 4 записки: функция потерь экспектильной регрессии и баллы на наборах hopper."""
import os

import matplotlib.pyplot as plt
import numpy as np

OUT = "figures"
os.makedirs(OUT, exist_ok=True)

# рисунок 2
u = np.linspace(-2, 2, 400)
plt.figure(figsize=(7, 4.5))
for tau in [0.5, 0.7, 0.9]:
    loss = np.abs(tau - (u < 0)) * u ** 2
    plt.plot(u, loss, label=f"τ = {str(tau).replace('.', ',')}")
plt.xlabel("u = Q(s, a) − V(s)")
plt.ylabel("$L_2^\\tau(u)$")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig2_expectile_loss.png"), dpi=200)

# рисунок 4, таблица 1 статьи IQL
datasets = ["hopper-medium-v2", "hopper-medium-replay-v2", "hopper-medium-expert-v2"]
scores = {
    "BC": [52.9, 18.1, 52.5],
    "TD3+BC": [59.3, 60.9, 98.0],
    "CQL": [58.5, 95.0, 105.4],
    "IQL": [66.3, 94.7, 91.5],
}
x = np.arange(len(datasets))
w = 0.2
plt.figure(figsize=(9, 5))
for i, (name, vals) in enumerate(scores.items()):
    bars = plt.bar(x + (i - 1.5) * w, vals, w, label=name)
    plt.bar_label(bars, labels=[f"{v:.1f}".replace(".", ",") for v in vals], fontsize=8)
plt.xticks(x, datasets)
plt.ylabel("нормированный балл")
plt.ylim(0, 120)
plt.grid(axis="y", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig4_hopper_datasets.png"), dpi=200)
print("saved figures to", OUT)
