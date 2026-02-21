import argparse
import random
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from _common import (
    TextCleaner,
    add_common_args,
    configure_matplotlib,
    ensure_dirs,
    load_config,
    parse_common_args,
    ratio,
    read_lines,
    save_figure,
    setup_logging,
    to_datetime_series,
)


SCHEMA_COLUMNS = [
    "comment_id",
    "aweme_id",
    "user_id",
    "nickname",
    "ip_location",
    "create_time",
    "like_count",
    "parent_comment_id",
    "content_raw",
    "content_clean",
    "is_top_level",
    "is_topic_relevant",
    "filter_reason",
    "sentiment_score",
    "sentiment_label",
    "topic_id",
    "aspect_product",
    "aspect_culture",
    "aspect_environment",
    "aspect_service",
    "aspect_value",
    "aspect_transport",
]


def read_source(db_path: str) -> pd.DataFrame:
    sql = """
    SELECT
      c.comment_id,
      c.aweme_id,
      c.user_id,
      c.nickname,
      c.ip_location,
      c.create_time,
      c.like_count,
      c.parent_comment_id,
      c.content AS content_raw,
      a.title AS aweme_title,
      a.desc AS aweme_desc,
      a.source_keyword AS source_keyword
    FROM douyin_aweme_comment c
    LEFT JOIN douyin_aweme a ON c.aweme_id = a.aweme_id
    """
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(sql, conn)


def assign_filter_reason(row) -> str:
    if row["is_empty"]:
        return "empty_comment"
    if not row["is_topic_relevant"]:
        return "off_topic"
    if row["is_too_short"]:
        return "too_short"
    if row["is_meaningless"]:
        return "meaningless"
    if row["is_duplicate"]:
        return "duplicate"
    return "kept"


def build_funnel(df: pd.DataFrame) -> pd.DataFrame:
    raw_total = len(df)
    stage_non_empty = int((~df["is_empty"]).sum())
    stage_relevant = int(((~df["is_empty"]) & df["is_topic_relevant"]).sum())
    stage_length = int(((~df["is_empty"]) & df["is_topic_relevant"] & (~df["is_too_short"])).sum())
    stage_meaningful = int(
        (
            (~df["is_empty"])
            & df["is_topic_relevant"]
            & (~df["is_too_short"])
            & (~df["is_meaningless"])
        ).sum()
    )
    stage_dedup = int(
        (
            (~df["is_empty"])
            & df["is_topic_relevant"]
            & (~df["is_too_short"])
            & (~df["is_meaningless"])
            & (~df["is_duplicate"])
        ).sum()
    )
    stage_final = int((df["filter_reason"] == "kept").sum())
    rows = [
        ("raw_total", raw_total),
        ("non_empty", stage_non_empty),
        ("topic_relevant", stage_relevant),
        ("length_valid", stage_length),
        ("meaningful_valid", stage_meaningful),
        ("deduplicated", stage_dedup),
        ("final_kept", stage_final),
    ]
    return pd.DataFrame(rows, columns=["stage", "count"])


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description="Step 1: Data cleaning and preprocessing.")
    add_common_args(parser)
    args = parse_common_args(parser)
    config = load_config(args.config)
    configure_matplotlib(config)
    show_inplot_title = bool(config.get("visual", {}).get("figure", {}).get("inplot_title", True))

    output_dir = Path(args.output_dir)
    ensure_dirs(str(output_dir), "project/output/figures", "project/output/reports")

    df = read_source(args.db_path)
    cleaner = TextCleaner(config)
    min_len = int(config.get("analysis", {}).get("min_comment_length", 5))

    df["like_count"] = pd.to_numeric(df["like_count"], errors="coerce").fillna(0).astype(int)
    df["create_time"] = pd.to_numeric(df["create_time"], errors="coerce")
    df["create_datetime"] = to_datetime_series(df["create_time"], args.timezone)
    df["video_text"] = (
        df["aweme_title"].fillna("")
        + " "
        + df["aweme_desc"].fillna("")
        + " "
        + df["source_keyword"].fillna("")
    ).str.strip()
    df["content_raw"] = df["content_raw"].fillna("")
    df["content_clean"] = df["content_raw"].map(cleaner.clean)
    df["is_top_level"] = df["parent_comment_id"].astype(str).eq(config["analysis"]["top_level_parent_value"])
    df["is_empty"] = df["content_raw"].str.strip().eq("")
    df["is_topic_relevant"] = [
        cleaner.is_relevant(v, c) for v, c in zip(df["video_text"].tolist(), df["content_clean"].tolist())
    ]
    df["is_too_short"] = df["content_clean"].str.len() < min_len
    df["is_meaningless"] = df["content_clean"].map(cleaner.is_meaningless)
    df["is_duplicate"] = df.duplicated(subset=["aweme_id", "user_id", "content_clean"], keep="first")
    df["filter_reason"] = df.apply(assign_filter_reason, axis=1)

    for col in SCHEMA_COLUMNS:
        if col not in df.columns:
            df[col] = None

    df["sentiment_score"] = None
    df["sentiment_label"] = None
    df["topic_id"] = None
    df["aspect_product"] = None
    df["aspect_culture"] = None
    df["aspect_environment"] = None
    df["aspect_service"] = None
    df["aspect_value"] = None
    df["aspect_transport"] = None

    kept = df[df["filter_reason"] == "kept"].copy()
    top_level = kept[kept["is_top_level"]].copy()
    reply = kept[~kept["is_top_level"]].copy()

    all_path = output_dir / "comments_clean_all.csv"
    top_path = output_dir / "comments_clean_top_level.csv"
    reply_path = output_dir / "comments_reply_supplement.csv"
    kept[SCHEMA_COLUMNS].to_csv(all_path, index=False, encoding="utf-8-sig")
    top_level[SCHEMA_COLUMNS].to_csv(top_path, index=False, encoding="utf-8-sig")
    reply[SCHEMA_COLUMNS].to_csv(reply_path, index=False, encoding="utf-8-sig")

    funnel = build_funnel(df)
    funnel.to_csv(output_dir / "cleaning_funnel.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(funnel["stage"], funnel["count"], marker="o", color=config["visual"]["colors"]["primary"])
    if show_inplot_title:
        ax.set_title("Data Cleaning Funnel")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=30)
    save_figure(fig, "project/output/figures/fig01_cleaning_funnel.png")

    random.seed(args.seed)
    audit = df.sample(n=min(100, len(df)), random_state=args.seed).copy()
    audit["manual_label"] = ""
    audit["manual_notes"] = ""
    audit[["comment_id", "aweme_id", "video_text", "content_clean", "is_topic_relevant", "manual_label", "manual_notes"]].to_csv(
        output_dir / "manual_audit_sample_100.csv",
        index=False,
        encoding="utf-8-sig",
    )

    reason_stats = df["filter_reason"].value_counts(dropna=False).rename_axis("reason").reset_index(name="count")
    reason_stats["ratio_pct"] = reason_stats["count"].map(lambda n: ratio(int(n), len(df)))
    reason_table = "\n".join(
        [f"| {r.reason} | {int(r.count)} | {r.ratio_pct}% |" for r in reason_stats.itertuples(index=False)]
    )

    report = f"""# 数据清洗报告

## 样本规模
- 原始评论总量：{len(df)}
- 清洗后有效评论：{len(kept)}
- 顶层评论：{len(top_level)}
- 回复评论：{len(reply)}

## 过滤规则结果
| 过滤原因 | 数量 | 占比 |
|---|---:|---:|
{reason_table}

## 质量检查
- `comment_id` 唯一值：{df['comment_id'].nunique()}
- `like_count` 非空可转数值：{int(df['like_count'].notna().sum())}/{len(df)}
- `create_time` 可转时间：{int(df['create_datetime'].notna().sum())}/{len(df)}

## 人工抽样说明
- `manual_audit_sample_100.csv` 已生成，当前状态：待人工复核。
"""
    with open(output_dir / "cleaning_report.md", "w", encoding="utf-8") as f:
        f.write(report)


if __name__ == "__main__":
    main()
