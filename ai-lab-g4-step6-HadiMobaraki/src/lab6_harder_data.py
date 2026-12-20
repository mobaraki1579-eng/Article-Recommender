"""
چالش توسعهٔ lab6 (من): «داده سخت‌تر».
همان تصویرهای کارتونی گربه/سگ و همان شبکهٔ دستی (۱۰۲۴ ← ۳۲ ← ۲) را نگه می‌داریم، فقط نویز دوربین و
جابه‌جایی سر را بیشتر می‌کنیم و می‌بینیم دقت چقدر می‌افتد. هر سطح با ۵ seed تکرار می‌شود (میانگین ± انحراف معیار).
اجرا:  python lab6_harder_data.py     (نیاز: opencv-python و scikit-learn)
"""
import os
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

OUT = "results"
os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)


def make_animal(kind, rng, shift=4, noise=25):
    """نسخهٔ lab6 با دو پارامتر: shift (بیشینهٔ جابه‌جایی سر) و noise (انحراف معیار نویز). مقدار پیش‌فرض = lab6 اصلی."""
    img = np.full((32, 32), 255, dtype=np.uint8)
    cx, cy = 16 + rng.integers(-shift, shift + 1), 17 + rng.integers(-shift, shift + 1)
    r = int(rng.integers(6, 11))
    shade = int(rng.integers(40, 170))
    cv2.circle(img, (cx, cy), r, shade, -1)
    for side in (-1, 1):
        if kind == 0:
            tip = int(rng.integers(3, 7))
            ear = np.array([[cx + side * r, cy - r // 3], [cx + side * (r - 4), cy - r - tip], [cx + side * (r - 9), cy - r // 2]])
            cv2.fillPoly(img, [ear], shade)
            if rng.random() < 0.6:
                cv2.line(img, (cx + side * 3, cy + 3), (cx + side * (r + 4), cy + 1), 0, 1)
                cv2.line(img, (cx + side * 3, cy + 5), (cx + side * (r + 4), cy + 7), 0, 1)
        else:
            cv2.ellipse(img, (cx + side * (r - 1), cy + 2), (3, int(rng.integers(4, 8))), 0, 0, 360, max(shade - 40, 0), -1)
    cv2.circle(img, (cx - 3, cy - 2), 1, 255, -1)
    cv2.circle(img, (cx + 3, cy - 2), 1, 255, -1)
    cv2.circle(img, (cx, cy + 4), 2 if kind == 0 else 3, 20, -1)
    return np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def manual_nn(X_train, y_train, X_test, y_test, rng, hidden=32, lr=0.1, epochs=401):
    """همان شبکهٔ دستی lab6 (ReLU + softmax + گرادیان کاهشی)."""
    W1 = rng.normal(0, 0.05, (1024, hidden)); b1 = np.zeros(hidden)
    W2 = rng.normal(0, 0.1, (hidden, 2)); b2 = np.zeros(2)
    rows_idx = np.arange(len(y_train))
    for _ in range(epochs):
        h = np.maximum(0, X_train @ W1 + b1)
        p = softmax(h @ W2 + b2)
        dz2 = p.copy(); dz2[rows_idx, y_train] -= 1; dz2 /= len(y_train)
        dW2, db2_ = h.T @ dz2, dz2.sum(axis=0)
        dh = dz2 @ W2.T; dh[h <= 0] = 0
        dW1, db1_ = X_train.T @ dh, dh.sum(axis=0)
        W1 -= lr * dW1; b1 -= lr * db1_; W2 -= lr * dW2; b2 -= lr * db2_
    pred = lambda X: softmax(np.maximum(0, X @ W1 + b1) @ W2 + b2).argmax(axis=1)
    return (pred(X_train) == y_train).mean(), (pred(X_test) == y_test).mean()


LEVELS = {"level 0 (lab6: noise 25, shift 4)": (25, 4), "level 1 (noise 50, shift 6)": (50, 6),
          "level 2 (noise 75, shift 8)": (75, 8), "level 3 (noise 100, shift 10)": (100, 10)}
SEEDS = (0, 1, 2, 3, 4)


def run_level(noise, shift, seed):
    rng = np.random.default_rng(seed)
    y = np.array([0, 1] * 300)
    images = np.array([make_animal(k, rng, shift, noise) for k in y])
    X = (255 - images.reshape(len(y), -1)) / 255.0
    order = rng.permutation(len(X)); n_train = int(0.7 * len(X))
    Xtr, ytr, Xte, yte = X[order[:n_train]], y[order[:n_train]], X[order[n_train:]], y[order[n_train:]]
    most_common = np.bincount(ytr).argmax()
    row = {"baseline": (yte == most_common).mean()}
    tr, te = manual_nn(Xtr, ytr, Xte, yte, rng)
    row["manual NN (32) test"], row["manual NN (32) train"] = te, tr
    row["k-NN (k=3)"] = KNeighborsClassifier(3).fit(Xtr, ytr).score(Xte, yte)
    row["logistic regression"] = LogisticRegression(max_iter=2000).fit(Xtr, ytr).score(Xte, yte)
    row["MLP scikit-learn (32)"] = MLPClassifier(hidden_layer_sizes=(32,), max_iter=1000, random_state=0).fit(Xtr, ytr).score(Xte, yte)
    return row, images[:10], y[:10]


if __name__ == "__main__":
    rows, samples = [], {}
    for level, (noise, shift) in LEVELS.items():
        for seed in SEEDS:
            row, imgs, ys = run_level(noise, shift, seed)
            rows.append({"level": level, "seed": seed, **row})
            if seed == 0:
                samples[level] = (imgs, ys)
        print(level, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "lab6_harder_data_runs.csv"), index=False)
    cols = [c for c in df.columns if c not in ("level", "seed")]
    agg = df.groupby("level", sort=False)[cols].agg(["mean", "std"])
    table = pd.DataFrame(index=agg.index)
    for c in cols:
        table[c] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(agg[(c, "mean")], agg[(c, "std")])]
    table.to_csv(os.path.join(OUT, "lab6_harder_data_summary.csv"), encoding="utf-8-sig")
    print(table.to_string())

    fig, axes = plt.subplots(4, 8, figsize=(10, 5.6))
    for r, (level, (imgs, ys)) in enumerate(samples.items()):
        for c in range(8):
            axes[r, c].imshow(imgs[c], cmap="gray", vmin=0, vmax=255); axes[r, c].axis("off")
            axes[r, c].set_title("cat" if ys[c] == 0 else "dog", fontsize=7)
        axes[r, 0].text(-0.1, 0.5, f"L{r}", transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "figures", "07_harder_data_samples.png"), dpi=130); plt.close()

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for c, colr in zip(["manual NN (32) test", "MLP scikit-learn (32)", "k-NN (k=3)", "logistic regression", "baseline"],
                       ["#4c72b0", "#55a868", "#dd8452", "#8172b3", "#999999"]):
        ax.errorbar(range(4), agg[(c, "mean")], yerr=agg[(c, "std")], marker="o", capsize=3, label=c, color=colr)
    ax.set_xticks(range(4)); ax.set_xticklabels(["L0\n(noise 25)", "L1\n(50)", "L2\n(75)", "L3\n(100)"])
    ax.set_ylabel("test accuracy"); ax.set_ylim(0.3, 1.02); ax.legend(frameon=False, fontsize=7)
    ax.set_title("Accuracy vs difficulty (mean ± std, 5 seeds)")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "figures", "08_harder_data_accuracy.png"), dpi=150); plt.close()
