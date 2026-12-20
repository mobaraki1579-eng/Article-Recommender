"""
گام ۶ (نقش: داده و ارزیابی): اجرای چندبارهٔ آزمایش‌ها و ساخت جدول نتایج.

این فایل کد معیارها (evaluate.py) و سیستم (recommender.py) را بدون تغییر استفاده می‌کند
و فقط آزمایش‌ها را اجرا و نتیجه‌ها را در پوشهٔ results/ ذخیره می‌کند.

آزمایش‌ها:
  A  آزمایش اصلی طبق طراحی: ۵ seed، ۷۰۰ پرسش در هر seed، چهار روش (BM25، TF-IDF دوکلمه‌ای،
     TF-IDF تک‌کلمه‌ای، تصادفی) با همان run_experiment/summarize بخش کد.
  B  تکرار پایداری: ۲۰ seed برای BM25 و TF-IDF و تصادفی + مقایسهٔ جفتی (paired) روی هر seed.
  C  حساسیت به k (P@1، P@3، P@5، P@10) از همان اجراهای B.
  D  حساسیت به طول پرسش (۳، ۶، ۱۲، ۲۰ کلمه).
  E  ماتریس «لیبل پرسش ← لیبل پیشنهادها» برای BM25 (کدام حوزه‌ها با هم قاطی می‌شوند).

اجرا:  python experiments.py        (corpus.json در همان پوشه یا در data/ باشد)
"""
import os
import sys
import time
from functools import partial

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from recommender import (load_corpus, prepare_texts, build_index, build_bm25_index,
                         tfidf_scores, bm25_scores, preprocess)
from evaluate import (self_test, run_experiment, summarize, per_label_table, random_baseline,
                      random_scorer, sample_queries, make_query_text, top_k_excluding,
                      precision_at_k, reciprocal_rank, ndcg_at_k)

OUT = "results"
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
DATA = os.path.join("data", "corpus.json")
if not os.path.exists(DATA):
    DATA = "corpus.json"

MAIN_SEEDS = (0, 1, 2, 3, 4)          # طبق طراحی
ROBUST_SEEDS = tuple(range(20))       # تکرار پایداری
N_PER_LABEL = 100
K_MAX = 10
NAMES = {"bm25": "BM25", "tfidf": "TF-IDF (1+2 gram)", "tfidf_uni": "TF-IDF (unigram)", "random": "random"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- آماده‌سازی
self_test()
records = load_corpus(DATA)
labels = np.array([r["label"] for r in records])
share = pd.Series(labels).value_counts(normalize=True)
texts = prepare_texts(records)
model, matrix = build_index(texts)
model_uni, matrix_uni = build_index(texts, ngram_range=(1, 1))
bm25 = build_bm25_index(texts)
log("index ready:", len(records), "docs; tfidf", matrix.shape, "; unigram", matrix_uni.shape)

def fast_tfidf(clean_query, model, matrix):
    """همان tfidf_scores ولی سریع‌تر: بردارها نرمال L2 هستند، پس کسینوس = ضرب داخلی (بدون نرمال‌سازی دوباره)."""
    if not clean_query:
        return np.zeros(matrix.shape[0])
    return (matrix @ model.transform([clean_query]).T).toarray().ravel()


_q = preprocess(make_query_text(records[5]))
for _m, _mx in ((model, matrix), (model_uni, matrix_uni)):          # بررسی برابری با تابع اصلی
    assert np.allclose(fast_tfidf(_q, _m, _mx), tfidf_scores(_q, _m, _mx), atol=1e-9)

scorers = {
    "BM25": partial(bm25_scores, bm25_model=bm25),
    "TF-IDF (1+2 gram)": partial(fast_tfidf, model=model, matrix=matrix),
    "TF-IDF (unigram)": partial(fast_tfidf, model=model_uni, matrix=matrix_uni),
    "random": random_scorer(len(records), seed=123),
}

import pickle
CACHE = os.path.join(OUT, "cache")
os.makedirs(CACHE, exist_ok=True)


def cached(name, fn):
    """نتیجهٔ هر مرحله روی دیسک ذخیره می‌شود تا اجرای دوباره از همان‌جا ادامه پیدا کند."""
    p = os.path.join(CACHE, name + ".pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    v = fn()
    pickle.dump(v, open(p, "wb"))
    return v

# ---------------------------------------------------------------- A: آزمایش اصلی (همان کد علیرضا)
log("A: main experiment")
_parts = []
for _run, _seed in enumerate(MAIN_SEEDS):
    _r = cached(f"main_seed{_seed}", lambda: run_experiment(records, scorers, seeds=(_seed,), n_per_label=N_PER_LABEL, k=5, verbose=False))
    _r = _r.copy(); _r["run"] = _run
    _parts.append(_r); log(f"  main seed {_seed} done")
res_main = pd.concat(_parts, ignore_index=True)
res_main.to_csv(os.path.join(OUT, "eval_results_all.csv"), index=False, encoding="utf-8-sig")
tab_main = summarize(res_main, records, k=5)
tab_main.to_csv(os.path.join(OUT, "main_summary.csv"), index=False, encoding="utf-8-sig")
pl = {m: per_label_table(res_main[res_main.method == m], "P@5").loc[m] for m in scorers}
per_label = pd.DataFrame(pl).T
per_label.to_csv(os.path.join(OUT, "per_label_P5.csv"), encoding="utf-8-sig")
rb = random_baseline(records)
log("random baseline analytic:", rb)
print(tab_main.to_string())
print(per_label.to_string())


# ---------------------------------------------------------------- B/C: تکرار ۲۰ seed، سطح پرسش
def per_query_table(seeds, query_words=12, methods=None):
    """جدول سطح پرسش: seed, method, q, label, P@1,P@3,P@5,P@10, MRR, nDCG@5 و لیبل ۵ پیشنهاد اول."""
    methods = methods or list(scorers)
    cache, rows = {}, []
    for seed in seeds:
        rows_seed = cached(f"pq_{seed}_{query_words}_{'-'.join(m[:3] for m in methods)}", lambda: _one_seed(seed, query_words, methods, cache))
        rows += rows_seed
        log(f"  seed {seed} (qw={query_words}) done")
    return pd.DataFrame(rows)


def _one_seed(seed, query_words, methods, cache):
    rows = []
    if True:
        qidx = sample_queries(labels, N_PER_LABEL, seed)
        for q in qidx:
            if (q, query_words) not in cache:
                cache[(q, query_words)] = preprocess(make_query_text(records[q], query_words))
        for m in methods:
            sc = scorers[m]
            for q in qidx:
                top = top_k_excluding(sc(cache[(q, query_words)]), q, K_MAX)
                rel = [int(labels[i] == labels[q]) for i in top]
                rows.append({"seed": seed, "method": m, "q": int(q), "label": int(labels[q]),
                             "P@1": precision_at_k(rel, 1), "P@3": precision_at_k(rel, 3),
                             "P@5": precision_at_k(rel, 5), "P@10": precision_at_k(rel, 10),
                             "MRR": reciprocal_rank(rel), "nDCG@5": ndcg_at_k(rel, 5),
                             "n_returned": len(top), "top5_labels": " ".join(str(int(labels[i])) for i in top[:5])})
    return rows


def macro_micro(df, metric):
    """میانگین macro و micro برای هر (seed, method)."""
    g = df.groupby(["seed", "method", "label"])[metric].mean().reset_index()
    g["w"] = g["label"].map(share)
    out = g.groupby(["seed", "method"]).apply(
        lambda x: pd.Series({"macro": x[metric].mean(), "micro": (x[metric] * x["w"]).sum() / x["w"].sum()}),
        include_groups=False).reset_index()
    return out


log("B: 20-seed robustness")
pq = per_query_table(ROBUST_SEEDS, 12, methods=["BM25", "TF-IDF (1+2 gram)", "random"])
pq.drop(columns=["top5_labels"]).to_csv(os.path.join(OUT, "per_query_20seeds.csv.gz"), index=False, compression="gzip")

rows = []
for metric in ["P@5", "MRR", "nDCG@5"]:
    mm = macro_micro(pq, metric)
    for (method, kind), g in mm.melt(id_vars=["seed", "method"], var_name="avg", value_name="v").groupby(["method", "avg"]):
        rows.append({"metric": metric, "method": method, "avg": kind, "mean": g.v.mean(), "std": g.v.std(ddof=1),
                     "min": g.v.min(), "max": g.v.max()})
robust = pd.DataFrame(rows)
robust.to_csv(os.path.join(OUT, "robustness_20seeds.csv"), index=False, encoding="utf-8-sig")
print(robust.round(3).to_string())

# مقایسهٔ جفتی BM25 در برابر TF-IDF روی هر seed
paired = []
for metric in ["P@5", "MRR", "nDCG@5"]:
    mm = macro_micro(pq, metric)
    for kind in ["macro", "micro"]:
        p = mm.pivot(index="seed", columns="method", values=kind)
        d = (p["BM25"] - p["TF-IDF (1+2 gram)"]).to_numpy()
        n = len(d)
        se = d.std(ddof=1) / np.sqrt(n)
        tcrit = stats.t.ppf(0.975, n - 1)
        paired.append({"metric": metric, "avg": kind, "mean_diff": d.mean(), "ci95_low": d.mean() - tcrit * se,
                       "ci95_high": d.mean() + tcrit * se, "seeds_bm25_wins": int((d > 0).sum()), "n_seeds": n,
                       "t_pvalue": stats.ttest_1samp(d, 0).pvalue, "wilcoxon_pvalue": stats.wilcoxon(d).pvalue})
paired = pd.DataFrame(paired)
paired.to_csv(os.path.join(OUT, "paired_bm25_vs_tfidf.csv"), index=False, encoding="utf-8-sig")
print(paired.round(4).to_string())

# برد/مساوی/باخت در سطح پرسش (P@5)
a = pq[pq.method == "BM25"].set_index(["seed", "q"])["P@5"]
b = pq[pq.method == "TF-IDF (1+2 gram)"].set_index(["seed", "q"])["P@5"]
diff = (a - b)
wtl = pd.Series({"BM25 better": float((diff > 0).mean()), "tie": float((diff == 0).mean()),
                 "TF-IDF better": float((diff < 0).mean())})
wtl.to_csv(os.path.join(OUT, "query_level_win_tie_loss.csv"), header=["share"], encoding="utf-8-sig")
print(wtl.round(3))

# لیبل به لیبل در ۲۰ seed (BM25 و TF-IDF و random) + نسبت به شانس
pl20 = pq.groupby(["method", "label"])["P@5"].mean().unstack().round(3)
chance = pl20.loc["random"]
pl20.to_csv(os.path.join(OUT, "per_label_P5_20seeds.csv"), encoding="utf-8-sig")
lift = (pl20.loc[["BM25", "TF-IDF (1+2 gram)"]] / pl20.loc["random"]).round(2)
lift.to_csv(os.path.join(OUT, "per_label_lift_over_random.csv"), encoding="utf-8-sig")

# درصد پرسش‌هایی که کمتر از ۵ نتیجه برگرداندند (جریمهٔ مخرج ثابت)
short = (pq.assign(short=pq.n_returned < 5).groupby("method")["short"].mean().round(4))
short.to_csv(os.path.join(OUT, "share_queries_with_fewer_than_5_results.csv"), header=["share"], encoding="utf-8-sig")
print(short)

# C: حساسیت به k
ks = []
for k in ["P@1", "P@3", "P@5", "P@10"]:
    mm = macro_micro(pq, k)
    for method, g in mm.groupby("method"):
        ks.append({"k": int(k.split("@")[1]), "method": method, "macro_mean": g.macro.mean(), "macro_std": g.macro.std(ddof=1)})
ksw = pd.DataFrame(ks)
ksw.to_csv(os.path.join(OUT, "k_sensitivity.csv"), index=False, encoding="utf-8-sig")
print(ksw.round(3).to_string())

# E: ماتریس لیبل پرسش ← لیبل پیشنهادها (BM25، همهٔ ۲۰ seed)
cm = np.zeros((7, 7))
sub = pq[pq.method == "BM25"]
for lab, s in zip(sub.label, sub.top5_labels):
    for t in s.split():
        cm[lab - 1, int(t) - 1] += 1
cm_df = pd.DataFrame(cm / cm.sum(axis=1, keepdims=True), index=range(1, 8), columns=range(1, 8))
cm_df.round(3).to_csv(os.path.join(OUT, "bm25_label_confusion_top5.csv"), encoding="utf-8-sig")
print(cm_df.round(3).to_string())

# ---------------------------------------------------------------- D: طول پرسش
log("D: query length")
qlen = []
for qw in (3, 6, 12, 20):
    t = per_query_table(MAIN_SEEDS, qw, methods=["BM25", "TF-IDF (1+2 gram)"])
    mm = macro_micro(t, "P@5")
    for method, g in mm.groupby("method"):
        qlen.append({"query_words": qw, "method": method, "macro_P@5_mean": g.macro.mean(), "macro_P@5_std": g.macro.std(ddof=1)})
qlen = pd.DataFrame(qlen)
qlen.to_csv(os.path.join(OUT, "query_length_sensitivity.csv"), index=False, encoding="utf-8-sig")
print(qlen.round(3).to_string())

# ---------------------------------------------------------------- شکل‌ها
log("figures")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
col = {"BM25": "#4c72b0", "TF-IDF (1+2 gram)": "#dd8452", "TF-IDF (unigram)": "#8172b3", "random": "#999999"}

# 1: مقایسهٔ روش‌ها (macro، ۵ seed)
fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
rm = res_main.copy()
for a_, metric in zip(ax, ["P@5", "MRR", "nDCG@5"]):
    mm = macro_micro(rm.rename(columns={}).assign(q=0), metric) if False else None
    per_run = rm.groupby(["run", "method"])[metric].mean().reset_index()
    order = ["BM25", "TF-IDF (1+2 gram)", "TF-IDF (unigram)", "random"]
    means = [per_run[per_run.method == m][metric].mean() for m in order]
    stds = [per_run[per_run.method == m][metric].std(ddof=1) for m in order]
    a_.bar(range(4), means, yerr=stds, capsize=3, color=[col[m] for m in order])
    for i, v in enumerate(means):
        a_.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)
    a_.set_xticks(range(4)); a_.set_xticklabels(["BM25", "TF-IDF\n1+2", "TF-IDF\nuni", "random"], fontsize=8)
    a_.set_title(f"{metric} (macro, mean ± std, 5 seeds)"); a_.set_ylim(0, 1)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "01_methods_comparison.png"), dpi=150); plt.close()

# 2: P@5 هر لیبل
fig, ax = plt.subplots(figsize=(8, 3.4))
w = 0.27
for i, m in enumerate(["BM25", "TF-IDF (1+2 gram)", "random"]):
    ax.bar(np.arange(7) + (i - 1) * w, pl20.loc[m].to_numpy(), w, label=m, color=col[m])
ax.set_xticks(range(7)); ax.set_xticklabels(range(1, 8)); ax.set_xlabel("query label"); ax.set_ylabel("P@5")
ax.set_title("P@5 per label (mean of 20 seeds)"); ax.legend(frameon=False, fontsize=8); ax.set_ylim(0, 1)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "02_per_label_P5.png"), dpi=150); plt.close()

# 3: حساسیت به k
fig, ax = plt.subplots(figsize=(5, 3.4))
for m in ["BM25", "TF-IDF (1+2 gram)", "random"]:
    g = ksw[ksw.method == m]
    ax.errorbar(g.k, g.macro_mean, yerr=g.macro_std, marker="o", capsize=3, label=m, color=col[m])
ax.set_xticks([1, 3, 5, 10]); ax.set_xlabel("k"); ax.set_ylabel("precision@k (macro)")
ax.set_title("Precision vs list length"); ax.legend(frameon=False, fontsize=8); ax.set_ylim(0, 1)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "03_precision_vs_k.png"), dpi=150); plt.close()

# 4: طول پرسش
fig, ax = plt.subplots(figsize=(5, 3.4))
for m in ["BM25", "TF-IDF (1+2 gram)"]:
    g = qlen[qlen.method == m]
    ax.errorbar(g.query_words, g["macro_P@5_mean"], yerr=g["macro_P@5_std"], marker="o", capsize=3, label=m, color=col[m])
ax.set_xticks([3, 6, 12, 20]); ax.set_xlabel("query length (words of the title)"); ax.set_ylabel("P@5 (macro)")
ax.set_title("Effect of query length (5 seeds)"); ax.legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "04_query_length.png"), dpi=150); plt.close()

# 5: ماتریس لیبل
fig, ax = plt.subplots(figsize=(5, 4.2))
im = ax.imshow(cm_df.to_numpy(), cmap="Blues", vmin=0, vmax=1)
for i in range(7):
    for j in range(7):
        ax.text(j, i, f"{cm_df.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if cm_df.iloc[i, j] > 0.5 else "black")
ax.set_xticks(range(7)); ax.set_xticklabels(range(1, 8)); ax.set_yticks(range(7)); ax.set_yticklabels(range(1, 8))
ax.set_xlabel("label of recommended paper"); ax.set_ylabel("label of query paper")
ax.set_title("BM25: where do the top-5 come from? (row = 1)"); plt.colorbar(im, fraction=0.046)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "05_label_confusion_bm25.png"), dpi=150); plt.close()

# 6: توزیع اختلاف جفتی روی seedها
mm = macro_micro(pq, "P@5")
p = mm.pivot(index="seed", columns="method", values="macro")
d = (p["BM25"] - p["TF-IDF (1+2 gram)"])
fig, ax = plt.subplots(figsize=(5, 3.2))
ax.bar(d.index, d.values, color=np.where(d.values > 0, col["BM25"], col["TF-IDF (1+2 gram)"]))
ax.axhline(0, color="black", lw=0.8); ax.set_xlabel("seed"); ax.set_ylabel("P@5(BM25) - P@5(TF-IDF)")
ax.set_title("Paired difference per seed (macro)")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "06_paired_difference_per_seed.png"), dpi=150); plt.close()
log("ALL DONE")
