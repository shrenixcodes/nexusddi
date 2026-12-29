import json
import numpy as np
import matplotlib.pyplot as plt

# 1. Epoch vs. Loss from train.py log
with open("results/training_history.json") as f:
    hist = json.load(f)

epochs = [r["epoch"] for r in hist]
tr = [r["train_loss"] for r in hist]
va = [r["val_loss"] for r in hist]
best_idx = int(np.argmin(va))

fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
ax.plot(epochs, tr, label="Train Loss (BCE + 0.05·Sev)")
ax.plot(epochs, va, label="Val Loss")
ax.scatter([epochs[best_idx]], [va[best_idx]], zorder=5, label=f"Best Checkpoint (ep {epochs[best_idx]})")
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.set_title("NEXUSDDI Epoch vs. Loss")
ax.legend()
ax.grid(True, linestyle="--", alpha=0.4)
fig.tight_layout()
fig.savefig("results/epoch_vs_loss.png")
plt.close(fig)

# 2. Forest Plot from evaluated runs (replace with real outputs)
runs = [
    ("Logistic Regression", 0.75, 0.73, 0.77),
    ("MolGATEncoder-only", 0.81, 0.79, 0.83),
    ("KGRGCNEncoder-only", 0.80, 0.78, 0.82),
    ("NEXUSDDI (BioSNAP Val)", 0.86, 0.84, 0.88),
    ("NEXUSDDI (Cold-Start)", 0.79, 0.76, 0.82),
]
labels = [r[0] for r in runs][::-1]
means = np.array([r[1] for r in runs][::-1])
low = np.array([r[2] for r in runs][::-1])
high = np.array([r[3] for r in runs][::-1])
y = np.arange(len(labels))

fig, ax = plt.subplots(figsize=(7.8, 4.4), dpi=200)
ax.errorbar(means, y, xerr=[means - low, high - means], fmt="o", capsize=4)
ax.axvline(0.50, linestyle=":", color="gray", label="Random Chance (0.50)")
ax.set_yticks(y)
ax.set_yticklabels(labels)
ax.set_xlabel("AUROC (95% CI)")
ax.set_title("NEXUSDDI Forest Plot")
ax.legend(loc="lower right")
ax.grid(True, axis="x", linestyle="--", alpha=0.4)
fig.tight_layout()
fig.savefig("results/forest_plot.png")
plt.close(fig)