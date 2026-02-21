import argparse
from collections import Counter
from math import log
from pathlib import Path

import jieba
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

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


def tokenize(text: str, stopwords: set, exclude_words: set = None):
    exclude_words = exclude_words or set()
    out = []
    for tok in jieba.cut(text or ""):
        tok = tok.strip()
        if len(tok) < 2:
            continue
        if tok in stopwords:
            continue
        if tok in exclude_words:
            continue
        if tok.isdigit():
            continue
        out.append(tok)
    return out


def classify_pain(word: str) -> str:
    if any(k in word for k in ["排队", "拥挤", "服务", "等待"]):
        return "运营管理问题"
    if any(k in word for k in ["功效", "质量", "药", "口感"]):
        return "产品问题"
    if any(k in word for k in ["价格", "门票", "贵", "收费"]):
        return "定价问题"
    if any(k in word for k in ["停车", "交通", "地铁", "厕所", "环境"]):
        return "硬件设施问题"
    return "其他问题"


def tfidf_top_terms(token_docs: list[list[str]], topn: int = 10) -> list[tuple[str, float]]:
    if not token_docs:
        return []
    tf_counter = Counter()
    df_counter = Counter()
    for doc in token_docs:
        tf_counter.update(doc)
        df_counter.update(set(doc))

    total_tokens = max(sum(tf_counter.values()), 1)
    n_docs = len(token_docs)
    scored = []
    for term, tf in tf_counter.items():
        tf_norm = tf / total_tokens
        idf = log((n_docs + 1) / (df_counter[term] + 1)) + 1
        scored.append((term, tf_norm * idf))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:topn]


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description="Step 6: Consumer insight mining.")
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
    input_csv = args.input_csv or str(processed_dir / "comments_with_topics.csv")
    df = pd.read_csv(input_csv, encoding="utf-8-sig")
    df["content_clean"] = df["content_clean"].fillna("")

    stopwords = set(read_lines("project/config/stopwords.txt"))
    pain_exclude_words = set(config.get("insights", {}).get("pain_exclude_words", []))
    demand_cfg = config.get("insights", {}).get("demand", {})

    demand_rows = []
    for category, keywords in demand_cfg.items():
        for kw in keywords:
            cnt = int(df["content_clean"].str.contains(kw, regex=False).sum())
            demand_rows.append((category, kw, cnt))
    demand_df = pd.DataFrame(demand_rows, columns=["demand_type", "keyword", "freq"]).sort_values(
        ["demand_type", "freq"], ascending=[True, False]
    )
    demand_df.to_csv(processed_dir / "demand_keywords.csv", index=False, encoding="utf-8-sig")

    # TOP30 词频表（中文字段）供正文表格直接引用
    top_words_path = processed_dir / "top_words.csv"
    if top_words_path.exists():
        top30_df = pd.read_csv(top_words_path, encoding="utf-8-sig").head(30).copy()
        top30_df = top30_df.rename(columns={"word": "词语", "freq": "频次"})
    else:
        global_counter = Counter()
        for text in df["content_clean"].tolist():
            global_counter.update(tokenize(text, stopwords))
        top30_df = pd.DataFrame(global_counter.most_common(30), columns=["词语", "频次"])
    top30_df.insert(0, "序号", range(1, len(top30_df) + 1))
    top30_df.to_csv(processed_dir / "top30_words_cn.csv", index=False, encoding="utf-8-sig")

    negative = df[df["sentiment_label"] == "negative"].copy()
    positive = df[df["sentiment_label"] == "positive"].copy()
    neg_tokens = Counter()
    for text in negative["content_clean"].tolist():
        neg_tokens.update(tokenize(text, stopwords, exclude_words=pain_exclude_words))
    top_pains = neg_tokens.most_common(30)

    pain_rows = []
    for word, freq in top_pains:
        example = negative[negative["content_clean"].str.contains(word, regex=False)]["content_clean"]
        sample_comment = example.iloc[0] if len(example) > 0 else ""
        pain_rows.append((word, freq, sample_comment, classify_pain(word)))
    pain_df = (
        pd.DataFrame(pain_rows, columns=["pain_point", "frequency", "typical_comment", "cause_category"])
        .drop_duplicates(subset=["pain_point"])
        .head(10)
    )
    pain_df.to_csv(processed_dir / "pain_points_top10.csv", index=False, encoding="utf-8-sig")

    plot_df = (
        pain_df.rename(columns={"pain_point": "痛点词", "frequency": "频次"})
        .sort_values("频次", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.barplot(
        data=plot_df,
        x="频次",
        y="痛点词",
        color=config["visual"]["colors"]["secondary"],
        ax=ax,
    )
    ax.set_xlabel("频次")
    ax.set_ylabel("痛点词")
    if show_inplot_title:
        ax.set_title("消费痛点前十")
    save_figure(fig, "project/output/figures/fig17_pain_points_top10.png")

    triggers = config.get("insights", {}).get("expectation_triggers", ["希望", "建议", "如果", "要是", "期待"])
    expect_rows = []
    trigger_counter = Counter()
    for row in df.itertuples(index=False):
        hit = [t for t in triggers if t in row.content_clean]
        if not hit:
            continue
        for t in hit:
            trigger_counter[t] += 1
        expect_rows.append((row.comment_id, row.aweme_id, row.content_clean, "、".join(hit)))
    expectations_df = pd.DataFrame(expect_rows, columns=["comment_id", "aweme_id", "content_clean", "triggers"])
    expectations_df.to_csv(processed_dir / "expectations.csv", index=False, encoding="utf-8-sig")

    trig_df = pd.DataFrame(trigger_counter.items(), columns=["trigger", "freq"]).sort_values("freq", ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    sns.barplot(data=trig_df, x="trigger", y="freq", color=config["visual"]["colors"]["accent"], ax=ax)
    ax.set_xlabel("触发词")
    ax.set_ylabel("频次")
    if show_inplot_title:
        ax.set_title("消费者期望触发词频")
    save_figure(fig, "project/output/figures/fig18_expectation_keywords.png")

    # 简版 TF-IDF 情感特征（正向/负向各前10）
    pos_docs = [tokenize(text, stopwords) for text in positive["content_clean"].tolist()]
    neg_docs = [tokenize(text, stopwords) for text in negative["content_clean"].tolist()]
    pos_top = tfidf_top_terms(pos_docs, topn=10)
    neg_top = tfidf_top_terms(neg_docs, topn=10)
    tfidf_rows = [("正向", w, round(s, 6)) for w, s in pos_top] + [("负向", w, round(s, 6)) for w, s in neg_top]
    tfidf_df = pd.DataFrame(tfidf_rows, columns=["情感类别", "特征词", "权重"])
    tfidf_df.to_csv(processed_dir / "tfidf_sentiment_top20.csv", index=False, encoding="utf-8-sig")

    with open("project/output/reports/insight_notes.md", "w", encoding="utf-8") as f:
        f.write("# 消费洞察提要\n\n")
        f.write("## 高频需求词\n")
        f.write("```\n")
        f.write(demand_df.groupby("demand_type").head(5).to_string(index=False))
        f.write("\n```\n")
        f.write("\n\n## 痛点前十\n")
        f.write("```\n")
        f.write(pain_df.to_string(index=False))
        f.write("\n```\n")
        f.write("\n\n## 情感特征词（TF-IDF）\n")
        f.write("```\n")
        f.write(tfidf_df.to_string(index=False))
        f.write("\n```\n")
        f.write("\n\n## 消费者期望\n")
        f.write(f"- 含建议/期待句式评论数：{len(expectations_df)}\n")


if __name__ == "__main__":
    main()
