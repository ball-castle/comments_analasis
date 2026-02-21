import argparse
from collections import Counter
from pathlib import Path

import jieba
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from wordcloud import WordCloud

from _common import (
    add_common_args,
    configure_matplotlib,
    ensure_dirs,
    load_config,
    parse_common_args,
    pick_font_path,
    read_lines,
    save_figure,
    setup_logging,
)


def tokenize(text: str, stopwords: set, noise_words: set, min_len: int = 2):
    tokens = []
    for tok in jieba.cut(text or ""):
        tok = tok.strip()
        if not tok:
            continue
        if tok in stopwords:
            continue
        if len(tok) < min_len:
            continue
        if tok.isdigit():
            continue
        if tok in noise_words:
            continue
        tokens.append(tok)
    return tokens


def build_wordcloud_mask(config: dict) -> tuple[np.ndarray | None, int, int]:
    wc_cfg = config.get("visual", {}).get("wordcloud", {})
    shape = str(wc_cfg.get("shape", "rectangle")).strip().lower()
    width = int(wc_cfg.get("width", 1200))
    height = int(wc_cfg.get("height", 720))
    strict = bool(wc_cfg.get("shape_strict", False))

    if width <= 0 or height <= 0:
        raise ValueError("visual.wordcloud.width/height must be positive integers")

    if shape in {"rectangle", "rect", "none"}:
        return None, width, height

    if shape not in {"herb_leaf", "herb_gourd"}:
        if strict:
            raise ValueError(f"Unsupported wordcloud shape: {shape}")
        return None, width, height

    # White (255) blocks drawing; non-white (0) allows words.
    mask = np.full((height, width), 255, dtype=np.uint8)
    y, x = np.ogrid[:height, :width]

    cx = width * 0.5

    if shape == "herb_leaf":
        # Leaf body: a centered ellipse.
        cy = height * 0.54
        rx = width * 0.30
        ry = height * 0.32
        body = ((x - cx) ** 2) / (rx**2) + ((y - cy) ** 2) / (ry**2) <= 1.0

        # Leaf tip: an upper triangle attached to the ellipse.
        tip_top_y = height * 0.06
        tip_base_y = height * 0.29
        tip_half_width = width * 0.13
        tip_ratio = (y - tip_top_y) / max(tip_base_y - tip_top_y, 1)
        tip = (
            (y >= tip_top_y)
            & (y <= tip_base_y)
            & (np.abs(x - cx) <= (tip_half_width * tip_ratio))
        )

        # Stem: slim rectangle at the bottom.
        stem_top = int(cy + ry * 0.86)
        stem_bottom = min(height - 1, int(stem_top + height * 0.15))
        stem_half = width * 0.03
        stem = (y >= stem_top) & (y <= stem_bottom) & (np.abs(x - cx) <= stem_half)
        region = body | tip | stem
    else:
        # Classic medicinal gourd: upper bulb + lower bulb + narrowed waist + short stem.
        upper_cy = height * 0.34
        upper_rx = width * 0.18
        upper_ry = height * 0.18
        lower_cy = height * 0.62
        lower_rx = width * 0.29
        lower_ry = height * 0.28

        upper = ((x - cx) ** 2) / (upper_rx**2) + ((y - upper_cy) ** 2) / (upper_ry**2) <= 1.0
        lower = ((x - cx) ** 2) / (lower_rx**2) + ((y - lower_cy) ** 2) / (lower_ry**2) <= 1.0
        body = upper | lower

        waist_top = height * 0.45
        waist_bottom = height * 0.54
        waist_half = width * 0.10
        waist_trim = (y >= waist_top) & (y <= waist_bottom) & (np.abs(x - cx) > waist_half)
        body = body & (~waist_trim)

        stem_top = height * 0.06
        stem_bottom = height * 0.14
        stem_half = width * 0.026
        stem = (y >= stem_top) & (y <= stem_bottom) & (np.abs(x - cx) <= stem_half)

        knob_cy = height * 0.045
        knob_rx = width * 0.035
        knob_ry = height * 0.02
        knob = ((x - cx) ** 2) / (knob_rx**2) + ((y - knob_cy) ** 2) / (knob_ry**2) <= 1.0

        region = body | stem | knob

    mask[region] = 0
    return mask, width, height


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description="Step 3: Text analysis.")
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
    ensure_dirs(str(processed_dir), "project/output/figures")
    input_csv = args.input_csv or str(processed_dir / "comments_clean_top_level.csv")
    df = pd.read_csv(input_csv, encoding="utf-8-sig")
    df["content_clean"] = df["content_clean"].fillna("")

    stopwords = set(read_lines("project/config/stopwords.txt"))
    noise_words = set(config.get("analysis", {}).get("noise_words", []))
    custom_dict = read_lines("project/config/custom_dict.txt")
    for phrase in custom_dict:
        jieba.add_word(phrase)

    token_lists = [tokenize(text, stopwords, noise_words, min_len=2) for text in df["content_clean"].tolist()]
    word_counter = Counter()
    for tokens in token_lists:
        word_counter.update(tokens)
    top_words = word_counter.most_common(200)
    top_words_df = pd.DataFrame(top_words, columns=["word", "freq"])
    top_words_df.head(50).to_csv(processed_dir / "top_words.csv", index=False, encoding="utf-8-sig")

    font_path = pick_font_path(config)
    wc_mask, wc_width, wc_height = build_wordcloud_mask(config)
    wc = WordCloud(
        width=wc_width,
        height=wc_height,
        background_color="white",
        colormap="Greens",
        font_path=font_path,
        mask=wc_mask,
    ).generate_from_frequencies(dict(top_words))
    fig_h = 12 * wc_height / wc_width
    fig, ax = plt.subplots(figsize=(12, fig_h))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    if show_inplot_title:
        ax.set_title("整体词云")
    save_figure(fig, "project/output/figures/fig05_wordcloud_overall.png")

    bigram_counter = Counter()
    trigram_counter = Counter()
    for tokens in token_lists:
        for i in range(len(tokens) - 1):
            bigram_counter[" ".join(tokens[i : i + 2])] += 1
        for i in range(len(tokens) - 2):
            trigram_counter[" ".join(tokens[i : i + 3])] += 1

    ngram_rows = []
    for k, v in bigram_counter.items():
        ngram_rows.append((k, 2, v))
    for k, v in trigram_counter.items():
        ngram_rows.append((k, 3, v))
    ngram_df = pd.DataFrame(ngram_rows, columns=["ngram", "n", "freq"]).sort_values("freq", ascending=False)
    ngram_df.to_csv(processed_dir / "ngrams.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(2, 1, figsize=(11, 8))
    top_bigram = pd.DataFrame(bigram_counter.most_common(15), columns=["ngram", "freq"])
    top_trigram = pd.DataFrame(trigram_counter.most_common(15), columns=["ngram", "freq"])
    sns.barplot(data=top_bigram, x="freq", y="ngram", color=config["visual"]["colors"]["primary"], ax=axes[0])
    axes[0].set_xlabel("频次")
    axes[0].set_ylabel("词组")
    if show_inplot_title:
        axes[0].set_title("二元词组前十五")
    sns.barplot(data=top_trigram, x="freq", y="ngram", color=config["visual"]["colors"]["secondary"], ax=axes[1])
    axes[1].set_xlabel("频次")
    axes[1].set_ylabel("词组")
    if show_inplot_title:
        axes[1].set_title("三元词组前十五")
    save_figure(fig, "project/output/figures/fig06_ngrams.png")

    window = 5
    edge_counter = Counter()
    for tokens in token_lists:
        uniq_tokens = [t for t in tokens if t in dict(top_words[:120])]
        for i, source in enumerate(uniq_tokens):
            for j in range(i + 1, min(i + window, len(uniq_tokens))):
                target = uniq_tokens[j]
                if source == target:
                    continue
                pair = tuple(sorted((source, target)))
                edge_counter[pair] += 1

    edge_rows = [(s, t, w) for (s, t), w in edge_counter.items() if w >= 4]
    edges_df = pd.DataFrame(edge_rows, columns=["source", "target", "weight"]).sort_values("weight", ascending=False)
    edges_df.to_csv(processed_dir / "cooccurrence_edges.csv", index=False, encoding="utf-8-sig")

    graph = nx.Graph()
    for row in edges_df.head(250).itertuples(index=False):
        graph.add_edge(row.source, row.target, weight=row.weight)
    top_nodes = set([w for w, _ in word_counter.most_common(50)])
    graph = graph.subgraph([n for n in graph.nodes if n in top_nodes]).copy()
    pos = nx.spring_layout(graph, seed=args.seed, k=0.5)

    fig, ax = plt.subplots(figsize=(10, 8))
    node_sizes = [180 + word_counter.get(n, 1) * 4 for n in graph.nodes]
    edge_widths = [0.4 + graph[u][v]["weight"] * 0.08 for u, v in graph.edges]

    sem_cfg = config.get("visual", {}).get("semantic_network", {})
    color_mode = str(sem_cfg.get("color_mode", "uniform")).strip().lower()
    edge_color = sem_cfg.get("edge_color", config["visual"]["colors"]["accent"])
    label_color = sem_cfg.get("label_color", "#1E3A5F")
    node_cmap_name = sem_cfg.get("node_cmap", "Greens")

    if color_mode == "degree_green" and graph.number_of_nodes() > 0:
        degree_c = nx.degree_centrality(graph)
        centrality = np.array([degree_c.get(n, 0.0) for n in graph.nodes], dtype=float)
        c_min, c_max = float(centrality.min()), float(centrality.max())
        if c_max > c_min:
            centrality = (centrality - c_min) / (c_max - c_min)
        else:
            centrality = np.full_like(centrality, 0.5)

        cmap = plt.get_cmap(node_cmap_name)
        # Keep nodes in readable range and reserve darkest tones for most central nodes.
        node_colors = [cmap(0.30 + 0.65 * c) for c in centrality]
    else:
        node_colors = config["visual"]["colors"]["neutral"]

    nx.draw_networkx_nodes(
        graph,
        pos=pos,
        node_size=node_sizes,
        node_color=node_colors,
        ax=ax,
    )
    nx.draw_networkx_edges(
        graph,
        pos=pos,
        width=edge_widths,
        edge_color=edge_color,
        alpha=0.9,
        ax=ax,
    )
    nx.draw_networkx_labels(
        graph,
        pos=pos,
        font_size=9,
        font_color=label_color,
        ax=ax,
    )
    if show_inplot_title:
        ax.set_title("词语共现网络（窗口=5）")
    ax.axis("off")
    save_figure(fig, "project/output/figures/fig07_cooccurrence_network.png")


if __name__ == "__main__":
    main()
