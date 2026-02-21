import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from _common import (
    add_common_args,
    configure_matplotlib,
    ensure_dirs,
    load_config,
    parse_common_args,
    save_figure,
    setup_logging,
)


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description="Step 2: Descriptive statistics.")
    add_common_args(parser)
    args = parse_common_args(parser)
    config = load_config(args.config)
    sns.set_theme(
        style="whitegrid",
        rc={"font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial Unicode MS"], "axes.unicode_minus": False},
    )
    configure_matplotlib(config)

    processed_dir = Path(args.output_dir)
    ensure_dirs(str(processed_dir), "project/output/figures")
    input_csv = args.input_csv or str(processed_dir / "comments_clean_top_level.csv")
    df = pd.read_csv(input_csv, encoding="utf-8-sig")

    df["create_time"] = pd.to_numeric(df["create_time"], errors="coerce")
    df["dt"] = pd.to_datetime(df["create_time"], unit="s", errors="coerce", utc=True).dt.tz_convert(args.timezone)
    df["like_count"] = pd.to_numeric(df["like_count"], errors="coerce").fillna(0).astype(int)
    df["comment_length"] = df["content_clean"].fillna("").str.len()
    df = df[df["dt"].notna()].copy()

    monthly = (
        df.assign(month=df["dt"].dt.to_period("M").astype(str))
        .groupby("month", as_index=False)
        .size()
        .rename(columns={"size": "comment_count"})
    )
    quarterly = (
        df.assign(quarter=df["dt"].dt.to_period("Q").astype(str))
        .groupby("quarter", as_index=False)
        .size()
        .rename(columns={"size": "comment_count"})
    )
    weekday_stats = (
        df.assign(
            weekday=df["dt"].dt.day_name(),
            is_weekend=df["dt"].dt.weekday >= 5,
        )
        .groupby("is_weekend", as_index=False)
        .size()
        .rename(columns={"size": "comment_count"})
    )
    weekday_stats["label"] = weekday_stats["is_weekend"].map({True: "Weekend", False: "Weekday"})

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    axes[0].plot(monthly["month"], monthly["comment_count"], marker="o", color=config["visual"]["colors"]["primary"])
    axes[0].set_title("Monthly Comment Trend")
    axes[0].tick_params(axis="x", rotation=45)
    axes[1].bar(quarterly["quarter"], quarterly["comment_count"], color=config["visual"]["colors"]["accent"])
    axes[1].set_title("Quarterly Comment Trend")
    axes[1].tick_params(axis="x", rotation=30)
    save_figure(fig, "project/output/figures/fig02_time_trend.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.histplot(df["like_count"], bins=50, ax=axes[0], color=config["visual"]["colors"]["secondary"])
    axes[0].set_title("Like Count Distribution")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Like Count")
    axes[1].bar(weekday_stats["label"], weekday_stats["comment_count"], color=config["visual"]["colors"]["primary"])
    axes[1].set_title("Weekday vs Weekend")
    save_figure(fig, "project/output/figures/fig03_like_distribution.png")

    corr = df["like_count"].corr(df["comment_length"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.scatterplot(
        data=df.sample(n=min(2500, len(df)), random_state=args.seed),
        x="comment_length",
        y="like_count",
        alpha=0.5,
        s=25,
        color=config["visual"]["colors"]["accent"],
        ax=axes[0],
    )
    axes[0].set_title(f"Like vs Comment Length (r={corr:.3f})")

    user_freq = (
        df.groupby("user_id", as_index=False)
        .size()
        .rename(columns={"size": "comment_freq"})
        .sort_values("comment_freq", ascending=False)
    )
    sns.histplot(user_freq["comment_freq"], bins=30, ax=axes[1], color=config["visual"]["colors"]["gold"])
    axes[1].set_title("User Comment Frequency")
    axes[1].set_yscale("log")
    save_figure(fig, "project/output/figures/fig04_like_length_scatter.png")

    top20 = (
        df.sort_values("like_count", ascending=False)
        .loc[:, ["comment_id", "aweme_id", "like_count", "content_clean", "create_time"]]
        .head(20)
    )
    top20.to_csv(processed_dir / "top20_liked_comments.csv", index=False, encoding="utf-8-sig")

    summary = pd.DataFrame(
        [
            ("total_comments", len(df)),
            ("unique_users", df["user_id"].nunique()),
            ("single_comment_users", int((user_freq["comment_freq"] == 1).sum())),
            ("multi_comment_users", int((user_freq["comment_freq"] > 1).sum())),
            ("avg_like", float(df["like_count"].mean())),
            ("median_like", float(df["like_count"].median())),
            ("like_length_corr", float(corr)),
        ],
        columns=["metric", "value"],
    )

    xlsx_path = processed_dir / "basic_stats_tables.xlsx"
    with pd.ExcelWriter(xlsx_path) as writer:
        summary.to_excel(writer, sheet_name="summary", index=False)
        monthly.to_excel(writer, sheet_name="monthly_trend", index=False)
        quarterly.to_excel(writer, sheet_name="quarterly_trend", index=False)
        weekday_stats.to_excel(writer, sheet_name="weekday_weekend", index=False)
        user_freq.to_excel(writer, sheet_name="user_frequency", index=False)
        top20.to_excel(writer, sheet_name="top20_likes", index=False)


if __name__ == "__main__":
    main()
