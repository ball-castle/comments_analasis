import argparse
import importlib
from collections import Counter
from pathlib import Path

import jieba
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from snownlp import SnowNLP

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

SENTIMENT_LABEL_MAP = {
    "positive": "正向",
    "neutral": "中性",
    "negative": "负向",
}

ASPECT_LABEL_MAP = {
    "product": "产品",
    "culture": "文化",
    "environment": "环境",
    "service": "服务",
    "value": "价值",
    "transport": "交通",
}


def get_bert_predictor(module_name: str):
    if not module_name:
        return None
    try:
        mod = importlib.import_module(module_name)
        if hasattr(mod, "predict_sentiment"):
            return getattr(mod, "predict_sentiment")
    except Exception:
        return None
    return None


def fallback_snownlp(text: str) -> float:
    try:
        return float(SnowNLP(text).sentiments)
    except Exception:
        return 0.5


def label_sentiment(score: float, pos_th: float, neg_th: float) -> str:
    if score >= pos_th:
        return "positive"
    if score <= neg_th:
        return "negative"
    return "neutral"


def tokenize(text: str, stopwords: set):
    out = []
    for tok in jieba.cut(text or ""):
        tok = tok.strip()
        if len(tok) < 2:
            continue
        if tok in stopwords:
            continue
        out.append(tok)
    return out


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description="Step 4: Sentiment analysis.")
    add_common_args(parser)
    parser.add_argument("--bert-module", type=str, default=None)
    args = parse_common_args(parser)
    cli = argparse.ArgumentParser(add_help=False)
    cli.add_argument("--bert-module", type=str, default=None)
    bert_ns, _ = cli.parse_known_args()

    config = load_config(args.config)
    show_inplot_title = bool(config.get("visual", {}).get("figure", {}).get("inplot_title", True))
    sns.set_theme(
        style="whitegrid",
        rc={"font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial Unicode MS"], "axes.unicode_minus": False},
    )
    configure_matplotlib(config)

    processed_dir = Path(args.output_dir)
    ensure_dirs(str(processed_dir), "project/output/figures")
    input_csv = args.input_csv or str(processed_dir / "comments_clean_top_level.csv")
    df = pd.read_csv(input_csv, encoding="utf-8-sig")
    df["content_clean"] = df["content_clean"].fillna("")
    df["create_time"] = pd.to_numeric(df["create_time"], errors="coerce")
    df["dt"] = pd.to_datetime(df["create_time"], unit="s", errors="coerce", utc=True).dt.tz_convert(args.timezone)

    bert_predictor = get_bert_predictor(getattr(bert_ns, "bert_module", None))
    pos_th = float(config["sentiment"]["positive_threshold"])
    neg_th = float(config["sentiment"]["negative_threshold"])

    scores = []
    labels = []
    for text in df["content_clean"].tolist():
        if bert_predictor is not None:
            try:
                score, label = bert_predictor(text)
                score = float(score)
                label = str(label)
            except Exception:
                score = fallback_snownlp(text)
                label = label_sentiment(score, pos_th, neg_th)
        else:
            score = fallback_snownlp(text)
            label = label_sentiment(score, pos_th, neg_th)
        scores.append(score)
        labels.append(label)
    df["sentiment_score"] = scores
    df["sentiment_label"] = labels

    for aspect_name, kws in config.get("aspects", {}).items():
        col = f"aspect_{aspect_name}"
        mask = df["content_clean"].map(lambda x: any(k in x for k in kws))
        df[col] = np.where(mask, df["sentiment_score"], np.nan)

    out_path = processed_dir / "comments_with_sentiment.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")

    sentiment_share = (
        df["sentiment_label"].value_counts(normalize=True).rename_axis("sentiment").reset_index(name="ratio")
    )
    sentiment_share.to_csv(processed_dir / "sentiment_share.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(6, 6))
    pie_colors = [
        config["visual"]["colors"]["primary"],
        config["visual"]["colors"]["gold"],
        config["visual"]["colors"]["secondary"],
    ]
    order = ["positive", "neutral", "negative"]
    values = [int((df["sentiment_label"] == s).sum()) for s in order]
    labels_cn = [SENTIMENT_LABEL_MAP[s] for s in order]
    ax.pie(values, labels=labels_cn, autopct="%1.1f%%", colors=pie_colors)
    if show_inplot_title:
        ax.set_title("情感极性分布")
    save_figure(fig, "project/output/figures/fig08_sentiment_pie.png")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(df["sentiment_score"], bins=30, color=config["visual"]["colors"]["accent"], ax=ax)
    if show_inplot_title:
        ax.set_title("情感得分分布")
    ax.set_xlabel("情感得分")
    ax.set_ylabel("数量")
    save_figure(fig, "project/output/figures/fig09_sentiment_hist.png")

    monthly = (
        df[df["dt"].notna()]
        .assign(month=df["dt"].dt.to_period("M").astype(str))
        .groupby("month", as_index=False)["sentiment_score"]
        .mean()
    )
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(monthly["month"], monthly["sentiment_score"], marker="o", color=config["visual"]["colors"]["accent"])
    ax.set_ylim(0, 1)
    if show_inplot_title:
        ax.set_title("情感随时间趋势")
    ax.tick_params(axis="x", rotation=45)
    ax.set_xlabel("月份")
    ax.set_ylabel("情感得分")
    save_figure(fig, "project/output/figures/fig10_sentiment_time_trend.png")

    aspect_cols = [c for c in df.columns if c.startswith("aspect_")]
    aspect_scores = df[aspect_cols].mean(skipna=True).fillna(0).to_dict()
    labels_radar = [
        ASPECT_LABEL_MAP.get(c.replace("aspect_", ""), c.replace("aspect_", ""))
        for c in aspect_cols
    ]
    values_radar = [float(aspect_scores[c]) for c in aspect_cols]
    angles = np.linspace(0, 2 * np.pi, len(labels_radar), endpoint=False).tolist()
    values_radar += values_radar[:1]
    angles += angles[:1]
    labels_radar += labels_radar[:1]

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, polar=True)
    ax.plot(angles, values_radar, color=config["visual"]["colors"]["primary"], linewidth=2)
    ax.fill(angles, values_radar, color=config["visual"]["colors"]["primary"], alpha=0.25)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels_radar[:-1])
    if show_inplot_title:
        ax.set_title("方面级情感雷达图")
    save_figure(fig, "project/output/figures/fig11_aspect_radar.png")

    stopwords = set(read_lines("project/config/stopwords.txt"))
    pos_words = Counter()
    neg_words = Counter()
    for row in df.itertuples(index=False):
        tokens = tokenize(row.content_clean, stopwords)
        if row.sentiment_label == "positive":
            pos_words.update(tokens)
        elif row.sentiment_label == "negative":
            neg_words.update(tokens)
    pd.DataFrame(pos_words.most_common(20), columns=["word", "freq"]).to_csv(
        processed_dir / "positive_words_top20.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(neg_words.most_common(20), columns=["word", "freq"]).to_csv(
        processed_dir / "negative_words_top20.csv", index=False, encoding="utf-8-sig"
    )


if __name__ == "__main__":
    main()
