import argparse
import json
import os
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import (
    add_common_args,
    configure_matplotlib,
    ensure_dirs,
    load_config,
    parse_common_args,
    save_figure,
    setup_logging,
    write_json,
)


def monotonic_nonincreasing(values):
    return all(values[i] >= values[i + 1] for i in range(len(values) - 1))


def file_nonempty(path: str) -> bool:
    return os.path.exists(path) and os.path.getsize(path) > 0


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description="Step 7: Dashboard + final report.")
    add_common_args(parser)
    args = parse_common_args(parser)
    config = load_config(args.config)
    configure_matplotlib(config)

    processed_dir = Path(args.output_dir)
    ensure_dirs("project/output/figures", "project/output/reports")

    clean_all = pd.read_csv(processed_dir / "comments_clean_all.csv", encoding="utf-8-sig")
    top = pd.read_csv(processed_dir / "comments_clean_top_level.csv", encoding="utf-8-sig")
    reply = pd.read_csv(processed_dir / "comments_reply_supplement.csv", encoding="utf-8-sig")
    sentiment = pd.read_csv(processed_dir / "comments_with_sentiment.csv", encoding="utf-8-sig")
    topics = pd.read_csv(processed_dir / "comments_with_topics.csv", encoding="utf-8-sig")
    funnel = pd.read_csv(processed_dir / "cleaning_funnel.csv", encoding="utf-8-sig")
    pains = pd.read_csv(processed_dir / "pain_points_top10.csv", encoding="utf-8-sig")
    topic_coh = pd.read_csv(processed_dir / "topic_coherence_scores.csv", encoding="utf-8-sig")

    pos_ratio = float((sentiment["sentiment_label"] == "positive").mean())
    neu_ratio = float((sentiment["sentiment_label"] == "neutral").mean())
    neg_ratio = float((sentiment["sentiment_label"] == "negative").mean())
    best_row = topic_coh.sort_values("coherence", ascending=False).iloc[0]
    top_pain = pains.iloc[0]["pain_point"] if len(pains) else ""

    metrics = {
        "raw_total": int(funnel.loc[funnel["stage"] == "raw_total", "count"].iloc[0]),
        "clean_total": int(len(clean_all)),
        "top_level_total": int(len(top)),
        "reply_total": int(len(reply)),
        "unique_users": int(clean_all["user_id"].nunique()),
        "sentiment_positive_ratio": round(pos_ratio, 4),
        "sentiment_neutral_ratio": round(neu_ratio, 4),
        "sentiment_negative_ratio": round(neg_ratio, 4),
        "best_topic_k": int(best_row["k"]),
        "best_topic_coherence": float(best_row["coherence"]),
        "top_pain_point": str(top_pain),
    }
    write_json("project/output/reports/summary_metrics.json", metrics)

    # Validation checks
    checks = []
    checks.append(("funnel_monotonic", monotonic_nonincreasing(funnel["count"].tolist())))
    checks.append(("comment_id_unique", clean_all["comment_id"].nunique() == len(clean_all)))
    checks.append(("like_count_numeric", pd.to_numeric(clean_all["like_count"], errors="coerce").notna().all()))
    time_ok = pd.to_datetime(clean_all["create_time"], unit="s", errors="coerce").notna().all()
    checks.append(("create_time_parseable", bool(time_ok)))

    required_figs = [
        "project/output/figures/fig01_cleaning_funnel.png",
        "project/output/figures/fig02_time_trend.png",
        "project/output/figures/fig03_like_distribution.png",
        "project/output/figures/fig04_like_length_scatter.png",
        "project/output/figures/fig05_wordcloud_overall.png",
        "project/output/figures/fig06_ngrams.png",
        "project/output/figures/fig07_cooccurrence_network.png",
        "project/output/figures/fig08_sentiment_pie.png",
        "project/output/figures/fig10_sentiment_time_trend.png",
        "project/output/figures/fig11_aspect_radar.png",
        "project/output/figures/fig13_topic_distribution_pie.png",
        "project/output/figures/fig16_topic_sentiment_heatmap.png",
    ]
    checks.append(("figures_complete_12", all(file_nonempty(p) for p in required_figs)))
    checks.append(
        (
            "sentiment_has_three_classes",
            set(sentiment["sentiment_label"].dropna().unique()) >= {"positive", "neutral", "negative"},
        )
    )
    checks.append(("coherence_has_optimum", topic_coh["coherence"].nunique() > 1))

    check_df = pd.DataFrame(checks, columns=["check", "passed"])
    check_df.to_csv("project/output/reports/validation_checks.csv", index=False, encoding="utf-8-sig")

    # 12-core dashboard
    fig, axes = plt.subplots(3, 4, figsize=(18, 12))
    for idx, path in enumerate(required_figs):
        ax = axes[idx // 4, idx % 4]
        if file_nonempty(path):
            img = mpimg.imread(path)
            ax.imshow(img)
            ax.set_title(Path(path).stem, fontsize=9)
        else:
            ax.text(0.5, 0.5, "Missing", ha="center", va="center")
        ax.axis("off")
    save_figure(fig, "project/output/figures/dashboard_12_core.png")

    valid_rate = round(float(check_df["passed"].mean() * 100), 2)
    report = f"""# 叶开泰中医药文旅抖音评论数据分析报告

## 1. 研究概述
- 数据源：`douyin_aweme`、`douyin_aweme_comment`
- 分析口径：严格主题过滤 + 主评论优先
- 时区：{args.timezone}
- 样本规模：清洗后 {metrics['clean_total']} 条（顶层 {metrics['top_level_total']}，回复补充 {metrics['reply_total']}）

## 2. 核心发现
- 情感结构：正面 {metrics['sentiment_positive_ratio']:.2%}，中性 {metrics['sentiment_neutral_ratio']:.2%}，负面 {metrics['sentiment_negative_ratio']:.2%}
- 主题建模最优：K={metrics['best_topic_k']}，Coherence={metrics['best_topic_coherence']:.4f}
- 负面高频痛点：{metrics['top_pain_point']}

## 3. 质量与验收
- 验收通过率：{valid_rate}%
- 详细检查：`project/output/reports/validation_checks.csv`
- 人工抽样：`project/data/processed/manual_audit_sample_100.csv`（待人工复核）

## 4. 图表索引（核心12图）
![dashboard](../figures/dashboard_12_core.png)

## 5. 运营建议（面向文旅融合）
1. 针对痛点高频项建立“预约+分时段”机制，缓解拥挤和等待。
2. 将文化展示与讲解服务绑定为标准化流程，提升中医文化感知深度。
3. 对价格敏感评论集中的产品线设计分层定价与体验包组合。
4. 针对“希望/建议/期待”评论形成月度闭环看板，持续迭代服务设计。

## 6. 局限说明
- 目前为评论文本单源分析，建议后续与问卷或访谈数据进行三角验证。
- BERT 情感增强接口已预留，当前默认 SnowNLP 主流程。
"""
    with open("project/output/reports/final_report.md", "w", encoding="utf-8") as f:
        f.write(report)


if __name__ == "__main__":
    main()
