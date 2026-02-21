import argparse
import logging
import os
from pathlib import Path

# Keep BLAS thread usage low to avoid memory spikes on Windows when using multiprocessing.
for _env_name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_name, "1")

import jieba
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from gensim import corpora
from gensim.models import CoherenceModel, LdaModel

from _common import (
    add_common_args,
    configure_matplotlib,
    ensure_dirs,
    load_config,
    parse_common_args,
    read_lines,
    save_figure,
    setup_logging,
)


LOGGER = logging.getLogger("ykt_analysis")

SENTIMENT_LABEL_MAP = {
    "positive": "正向",
    "neutral": "中性",
    "negative": "负向",
}

CN_NUMERALS = ["一", "二", "三", "四", "五", "六", "七", "八", "九", "十"]


def tokenize(text: str, stopwords: set, noise_words: set, min_len: int):
    words = []
    for tok in jieba.cut(text or ""):
        tok = tok.strip()
        if len(tok) < min_len:
            continue
        if tok in stopwords:
            continue
        if tok.isdigit():
            continue
        if tok in noise_words:
            continue
        words.append(tok)
    return words


def topic_name(topic_id: int) -> str:
    if 0 <= topic_id < len(CN_NUMERALS):
        return f"主题{CN_NUMERALS[topic_id]}"
    return f"主题{topic_id + 1}"


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description="Step 5: Topic modeling with LDA.")
    add_common_args(parser)
    args = parse_common_args(parser)
    config = load_config(args.config)
    show_inplot_title = bool(config.get("visual", {}).get("figure", {}).get("inplot_title", True))
    sns.set_theme(
        style="whitegrid",
        rc={"font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial Unicode MS"], "axes.unicode_minus": False},
    )
    configure_matplotlib(config)

    processed_dir = Path(args.output_dir)
    ensure_dirs(str(processed_dir), "project/output/figures", "project/output/reports")
    input_csv = args.input_csv or str(processed_dir / "comments_with_sentiment.csv")
    df = pd.read_csv(input_csv, encoding="utf-8-sig")
    df["content_clean"] = df["content_clean"].fillna("")
    df["create_time"] = pd.to_numeric(df["create_time"], errors="coerce")
    df["dt"] = pd.to_datetime(df["create_time"], unit="s", errors="coerce", utc=True).dt.tz_convert(args.timezone)

    stopwords = set(read_lines("project/config/stopwords.txt"))
    noise_words = set(config.get("analysis", {}).get("noise_words", []))
    custom_dict = read_lines("project/config/custom_dict.txt")
    for phrase in custom_dict:
        jieba.add_word(phrase)

    min_len = int(config.get("topic", {}).get("min_token_len", 2))
    docs = [tokenize(text, stopwords, noise_words, min_len=min_len) for text in df["content_clean"].tolist()]
    valid_idx = [i for i, d in enumerate(docs) if len(d) >= 3]
    docs_valid = [docs[i] for i in valid_idx]
    if not docs_valid:
        raise RuntimeError("No valid tokenized documents for topic model.")

    dictionary = corpora.Dictionary(docs_valid)
    dictionary.filter_extremes(no_below=5, no_above=0.6)
    corpus = [dictionary.doc2bow(doc) for doc in docs_valid]

    k_min = int(config.get("topic", {}).get("k_min", 3))
    k_max = int(config.get("topic", {}).get("k_max", 7))
    lda_passes = int(config.get("topic", {}).get("lda_passes", 40))
    lda_iterations = int(config.get("topic", {}).get("lda_iterations", 500))
    coherence_processes = int(config.get("topic", {}).get("coherence_processes", 1))
    if coherence_processes < 1:
        coherence_processes = 1

    records = []
    best_model = None
    best_k = None
    best_coh = -1.0
    for k in range(k_min, k_max + 1):
        model = LdaModel(
            corpus=corpus,
            id2word=dictionary,
            num_topics=k,
            random_state=args.seed,
            passes=lda_passes,
            iterations=lda_iterations,
            alpha="auto",
            per_word_topics=False,
        )
        try:
            coh = CoherenceModel(
                model=model,
                texts=docs_valid,
                dictionary=dictionary,
                coherence="c_v",
                processes=coherence_processes,
            ).get_coherence()
        except Exception as exc:
            if coherence_processes == 1:
                raise
            LOGGER.warning(
                "CoherenceModel with processes=%s failed (%s). Falling back to processes=1.",
                coherence_processes,
                exc,
            )
            coh = CoherenceModel(
                model=model,
                texts=docs_valid,
                dictionary=dictionary,
                coherence="c_v",
                processes=1,
            ).get_coherence()
        records.append((k, coh))
        if coh > best_coh:
            best_coh = coh
            best_k = k
            best_model = model

    coh_df = pd.DataFrame(records, columns=["k", "coherence"])
    coh_df.to_csv(processed_dir / "topic_coherence_scores.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(coh_df["k"], coh_df["coherence"], marker="o", color=config["visual"]["colors"]["accent"])
    if show_inplot_title:
        ax.set_title("主题一致性曲线")
    ax.set_xlabel("主题数")
    ax.set_ylabel("一致性系数")
    save_figure(fig, "project/output/figures/fig12_topic_coherence_curve.png")

    topic_ids = [None] * len(df)
    topic_probs = [None] * len(df)
    for src_idx, bow in zip(valid_idx, corpus):
        dist = best_model.get_document_topics(bow, minimum_probability=0.0)
        dist_sorted = sorted(dist, key=lambda x: x[1], reverse=True)
        topic_ids[src_idx] = int(dist_sorted[0][0])
        topic_probs[src_idx] = float(dist_sorted[0][1])
    df["topic_id"] = topic_ids
    df["topic_prob"] = topic_probs

    keywords_rows = []
    for topic_id in range(best_k):
        words = best_model.show_topic(topic_id, topn=10)
        for w, p in words:
            keywords_rows.append((topic_id, w, float(p)))
    topic_kw_df = pd.DataFrame(keywords_rows, columns=["topic_id", "word", "weight"])
    topic_kw_df.to_csv(processed_dir / "topic_keywords.csv", index=False, encoding="utf-8-sig")

    topic_dist = (
        df["topic_id"].dropna().astype(int).value_counts(normalize=True).rename_axis("topic_id").reset_index(name="ratio")
    )
    topic_dist.to_csv(processed_dir / "topic_distribution.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(6, 6))
    labels_cn = [topic_name(int(x)) for x in topic_dist["topic_id"]]
    ax.pie(topic_dist["ratio"], labels=labels_cn, autopct="%1.1f%%")
    if show_inplot_title:
        ax.set_title("主题分布")
    save_figure(fig, "project/output/figures/fig13_topic_distribution_pie.png")

    # Topic keywords bars
    fig, axes = plt.subplots(best_k, 1, figsize=(10, 2.6 * best_k))
    if best_k == 1:
        axes = [axes]
    for topic_id in range(best_k):
        sub = topic_kw_df[topic_kw_df["topic_id"] == topic_id].sort_values("weight", ascending=True)
        sns.barplot(data=sub, x="weight", y="word", color=config["visual"]["colors"]["primary"], ax=axes[topic_id])
        axes[topic_id].set_xlabel("权重")
        axes[topic_id].set_ylabel("关键词")
        if show_inplot_title:
            axes[topic_id].set_title(f"{topic_name(topic_id)}关键词")
    save_figure(fig, "project/output/figures/fig14_topic_keywords.png")

    topic_time_base = df[df["dt"].notna() & df["topic_id"].notna()].copy()
    topic_time_base["month"] = topic_time_base["dt"].dt.to_period("M").astype(str)
    topic_time_base["topic_id"] = topic_time_base["topic_id"].astype(int)
    topic_time = (
        topic_time_base.groupby(["month", "topic_id"], as_index=False)
        .size()
        .pivot(index="month", columns="topic_id", values="size")
        .fillna(0)
        .sort_index()
    )
    topic_time.columns = [topic_name(int(c)) for c in topic_time.columns]
    fig, ax = plt.subplots(figsize=(10, 5))
    topic_time.plot.area(ax=ax, alpha=0.85, colormap="Greens")
    if show_inplot_title:
        ax.set_title("主题随时间演化")
    ax.set_xlabel("月份")
    ax.set_ylabel("评论数量")
    save_figure(fig, "project/output/figures/fig15_topic_time_evolution.png")

    crosstab = pd.crosstab(df["topic_id"], df["sentiment_label"])
    crosstab = crosstab.reindex(columns=["positive", "neutral", "negative"], fill_value=0)
    crosstab_plot = crosstab.rename(columns=SENTIMENT_LABEL_MAP)
    crosstab_plot.index = [topic_name(int(x)) for x in crosstab_plot.index]
    crosstab_plot.to_csv(processed_dir / "topic_sentiment_crosstab.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(crosstab_plot, annot=True, fmt="d", cmap="RdYlGn", ax=ax)
    ax.set_xlabel("情感类别")
    ax.set_ylabel("主题")
    if show_inplot_title:
        ax.set_title("主题-情感交叉热力图")
    save_figure(fig, "project/output/figures/fig16_topic_sentiment_heatmap.png")

    df.to_csv(processed_dir / "comments_with_topics.csv", index=False, encoding="utf-8-sig")

    try:
        import pyLDAvis
        import pyLDAvis.gensim_models as gensimvis

        pyldavis_n_jobs = int(config.get("topic", {}).get("pyldavis_n_jobs", 1))
        if pyldavis_n_jobs < 1:
            pyldavis_n_jobs = 1
        vis = gensimvis.prepare(
            best_model,
            corpus,
            dictionary,
            sort_topics=False,
            n_jobs=pyldavis_n_jobs,
        )
        pyLDAvis.save_html(vis, "project/output/reports/pyLDAvis.html")
    except Exception as exc:
        with open("project/output/reports/pyLDAvis_error.txt", "w", encoding="utf-8") as f:
            f.write(f"pyLDAvis generation failed: {exc}\n")

    with open(processed_dir / "topic_model_meta.txt", "w", encoding="utf-8") as f:
        f.write(f"best_k={best_k}\n")
        f.write(f"best_coherence={best_coh:.6f}\n")


if __name__ == "__main__":
    main()
