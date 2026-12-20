"""
گام ۶: ارزیابی با معیار مناسب

ایده: هر مقاله دو چیز دارد: متن و لیبل (حوزهٔ علمی). یک مقاله را به‌عنوان «پرسش» برمی‌داریم
(عنوان آن)، از سیستم پیشنهاد می‌خواهیم و می‌بینیم چند پیشنهاد همان حوزهٔ مقالهٔ پرسش را دارند.
خود مقالهٔ پرسش از نتایج حذف می‌شود تا تقلب نشود.

محدودیت‌ها (در گزارش هم بنویسید):
- لیبل‌ها حوزهٔ کلی‌اند و نویز دارند؛ پس معیار «هم‌حوزه بودن» را می‌سنجد، نه ریزموضوع.
- recall معنا ندارد، چون مجموعهٔ مرتبط‌ها صدها تا هزاران مقاله است و k فقط ۵ تا ۱۰ است.
"""
import math
import numpy as np
import pandas as pd

from recommender import preprocess




def precision_at_k(rel, k: int) -> float:
    """کسر نتایج مرتبط در k نتیجهٔ اول. مخرج همیشه k است؛ نتیجهٔ کمتر از k یعنی جریمه."""
    return float(sum(rel[:k])) / k


def reciprocal_rank(rel) -> float:
    """۱ تقسیم بر رتبهٔ اولین نتیجهٔ مرتبط؛ اگر نبود ۰."""
    for i, r in enumerate(rel):
        if r:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(rel, k: int) -> float:
    """nDCG دودویی: مرتبط‌های بالاتر ارزش بیشتر دارند. حالت ایده‌آل: همهٔ k نتیجه مرتبط."""
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel[:k]))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(k))
    return dcg / idcg


def self_test():
    """تست روی نمونهٔ کوچک (چک‌لیست گام ۵)."""
    assert precision_at_k([1, 0, 1, 0, 0], 5) == 0.4
    assert precision_at_k([1, 1], 5) == 0.4            
    assert reciprocal_rank([0, 0, 1]) == 1 / 3
    assert reciprocal_rank([0, 0, 0]) == 0.0
    assert abs(ndcg_at_k([1, 1, 1, 1, 1], 5) - 1.0) < 1e-12
    assert ndcg_at_k([0, 0, 0, 0, 0], 5) == 0.0
    assert ndcg_at_k([1, 0, 0, 0, 0], 5) > ndcg_at_k([0, 0, 0, 0, 1], 5)   # بالاتر بهتر است
    print("self_test OK")




def make_query_text(record: dict, max_words: int = 12) -> str:
    """پرسش = چند کلمهٔ اول عنوان (شبیه جستجوی واقعی). اگر عنوان خالی بود از چکیده."""
    text = record["title"] or record["abstract"]
    return " ".join(text.split()[:max_words])


def sample_queries(labels: np.ndarray, n_per_label: int, seed: int) -> np.ndarray:
    """از هر لیبل به تعداد برابر نمونه می‌گیرد (stratified)؛ در نتیجه میانگین ساده = macro."""
    rng = np.random.default_rng(seed)
    picked = []
    for lab in np.unique(labels):
        idx = np.where(labels == lab)[0]
        picked.append(rng.choice(idx, size=min(n_per_label, len(idx)), replace=False))
    return np.concatenate(picked)




def top_k_excluding(scores: np.ndarray, exclude: int, k: int) -> list[int]:
    """k نتیجهٔ برتر بدون خود مقاله و بدون نتیجه‌هایی با امتیاز صفر (مثل recommend)."""
    s = np.asarray(scores, dtype=float).copy()
    s[exclude] = -np.inf
    top = np.argsort(-s)[:k]
    return [int(i) for i in top if s[i] > 0]


def random_scorer(n_docs: int, seed: int):
    rng = np.random.default_rng(seed)

    def scorer(_clean_query):
        return rng.random(n_docs) + 1e-9
    return scorer




def run_experiment(records, scorers: dict, seeds=(0, 1, 2, 3, 4), n_per_label=100,
                   k=5, k_max=10, query_words=12, verbose=True) -> pd.DataFrame:
    """
    scorers: {نام روش: تابعی که پرسش پاک‌شده را می‌گیرد و امتیاز همهٔ مقاله‌ها را برمی‌گرداند}
    خروجی: جدول بلند با ستون‌های run, method, label, P@k, MRR, nDCG@k, n_queries
    """
    labels = np.array([r["label"] for r in records])
    clean_cache = {}
    rows = []
    for run, seed in enumerate(seeds):
        qidx = sample_queries(labels, n_per_label, seed)
        for q in qidx:
            if q not in clean_cache:
                clean_cache[q] = preprocess(make_query_text(records[q], query_words))
        if verbose:
            print(f"run {run} (seed={seed}): {len(qidx)} queries")
        for name, scorer in scorers.items():
            per_query = []
            for q in qidx:
                scores = scorer(clean_cache[q])
                top = top_k_excluding(scores, q, k_max)
                rel = [int(labels[i] == labels[q]) for i in top]
                per_query.append({"label": labels[q],
                                  f"P@{k}": precision_at_k(rel, k),
                                  "MRR": reciprocal_rank(rel),
                                  f"nDCG@{k}": ndcg_at_k(rel, k)})
            df = pd.DataFrame(per_query)
            g = df.groupby("label").mean().reset_index()
            g["n_queries"] = df.groupby("label").size().values
            g.insert(0, "method", name)
            g.insert(0, "run", run)
            rows.append(g)
    return pd.concat(rows, ignore_index=True)




def summarize(results: pd.DataFrame, records, k=5) -> pd.DataFrame:
    """
    macro: میانگین ساده روی ۷ لیبل (همهٔ دسته‌ها وزن برابر)
    micro: میانگین وزن‌دار با سهم واقعی هر لیبل در corpus (دسته‌ی بزرگ‌تر وزن بیشتر)
    هر دو را میانگین ± انحراف معیار روی اجراها (seed ها) گزارش می‌کنیم.
    """
    metrics = [f"P@{k}", "MRR", f"nDCG@{k}"]
    share = pd.Series([r["label"] for r in records]).value_counts(normalize=True)
    out = []
    for (run, method), g in results.groupby(["run", "method"]):
        w = g["label"].map(share)
        for kind in ("macro", "micro"):
            row = {"run": run, "method": method, "avg": kind}
            for m in metrics:
                row[m] = g[m].mean() if kind == "macro" else (g[m] * w).sum() / w.sum()
            out.append(row)
    per_run = pd.DataFrame(out)

    agg = per_run.groupby(["avg", "method"])[metrics].agg(["mean", "std"])
    table = pd.DataFrame(index=agg.index)
    for m in metrics:
        table[m] = [f"{a:.3f} ± {0 if np.isnan(s) else s:.3f}"
                    for a, s in zip(agg[(m, "mean")], agg[(m, "std")])]
    return table.reset_index()


def per_label_table(results: pd.DataFrame, metric="P@5") -> pd.DataFrame:
    """میانگین روی اجراها به تفکیک لیبل (سطر: روش، ستون: لیبل)."""
    return results.pivot_table(index="method", columns="label", values=metric, aggfunc="mean").round(3)


def random_baseline(records) -> dict:
    """مقدار انتظاری baseline تصادفی (تحلیلی): macro = 1/تعداد لیبل، micro = مجموع مربع سهم‌ها."""
    share = pd.Series([r["label"] for r in records]).value_counts(normalize=True)
    return {"macro_P": round(1 / len(share), 4), "micro_P": round(float((share ** 2).sum()), 4)}


if __name__ == "__main__":
    self_test()
