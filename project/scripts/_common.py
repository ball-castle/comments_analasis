import argparse
import html
import json
import logging
import os
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import yaml


LOGGER = logging.getLogger("ykt_analysis")


@dataclass
class CommonArgs:
    db_path: str
    input_csv: Optional[str]
    output_dir: str
    config: str
    seed: int
    timezone: str


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--db-path", type=str, default="project/data/raw/douyin_comments.db")
    parser.add_argument("--input-csv", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="project/data/processed")
    parser.add_argument("--config", type=str, default="project/config/default.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timezone", type=str, default="Asia/Shanghai")
    return parser


def parse_common_args(parser: argparse.ArgumentParser) -> CommonArgs:
    args = parser.parse_args()
    return CommonArgs(
        db_path=args.db_path,
        input_csv=args.input_csv,
        output_dir=args.output_dir,
        config=args.config,
        seed=args.seed,
        timezone=args.timezone,
    )


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dirs(*paths: str) -> None:
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def read_lines(path: str) -> List[str]:
    if not path or not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def pick_font_path(config: Dict) -> Optional[str]:
    for cand in config.get("visual", {}).get("font_candidates", []):
        if os.path.exists(cand):
            return cand
    return None


def configure_matplotlib(config: Dict) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["font.family"] = "sans-serif"
    font_path = pick_font_path(config)
    if font_path:
        from matplotlib import font_manager

        font_prop = font_manager.FontProperties(fname=font_path)
        font_name = font_prop.get_name()
        plt.rcParams["font.family"] = [font_name]
        plt.rcParams["font.sans-serif"] = [font_name, "Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def to_datetime_series(series: pd.Series, timezone: str) -> pd.Series:
    dt = pd.to_datetime(series, unit="s", errors="coerce", utc=True)
    return dt.dt.tz_convert(timezone)


def save_figure(fig, path: str) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def safe_int(value) -> int:
    if value is None:
        return 0
    text = str(value).strip()
    if not text:
        return 0
    try:
        return int(float(text))
    except ValueError:
        return 0


def normalize_text(text: str) -> str:
    text = html.unescape(text or "")
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\U00010000-\U0010ffff]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class TextCleaner:
    def __init__(self, config: Dict):
        filters = config.get("filters", {})
        self.url_re = re.compile(filters.get("remove_url_pattern", r"https?://\S+"), flags=re.I)
        self.mention_re = re.compile(filters.get("remove_mention_pattern", r"@[^\s]+"))
        self.topic_re = re.compile(filters.get("remove_topic_pattern", r"#[^#\s]+"))
        self.meaningless_res = [re.compile(p) for p in filters.get("meaningless_patterns", [])]
        self.min_len = int(config.get("analysis", {}).get("min_comment_length", 5))
        self.white_keywords = filters.get("white_keywords", [])
        self.black_keywords = filters.get("black_keywords", [])
        self.require_white_in_comment = bool(filters.get("require_white_in_comment", False))
        self.reject_if_black_in_comment = bool(filters.get("reject_if_black_in_comment", False))
        self._opencc = None
        try:
            from opencc import OpenCC

            self._opencc = OpenCC("t2s")
        except Exception:
            self._opencc = None

    def clean(self, text: str) -> str:
        text = text or ""
        if self._opencc is not None:
            text = self._opencc.convert(text)
        text = normalize_text(text)
        text = self.url_re.sub("", text)
        text = self.mention_re.sub("", text)
        text = self.topic_re.sub("", text)
        text = re.sub(r"\[[^\]]+\]", " ", text)
        text = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9，。！？!?,.\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def is_meaningless(self, text: str) -> bool:
        if not text:
            return True
        if len(text) < self.min_len:
            return True
        return any(r.fullmatch(text) for r in self.meaningless_res)

    def is_relevant(self, video_text: str, comment_text: str) -> bool:
        video_text = video_text or ""
        comment_text = comment_text or ""
        scope = f"{video_text} {comment_text}".strip()

        if self.require_white_in_comment:
            hit_white = any(k in comment_text for k in self.white_keywords)
        else:
            hit_white = any(k in scope for k in self.white_keywords)

        if self.reject_if_black_in_comment:
            hit_black = any(k in comment_text for k in self.black_keywords)
        else:
            hit_black = any(k in scope for k in self.black_keywords)

        return hit_white and not hit_black


def ratio(n: int, d: int) -> float:
    return round((n / d) * 100, 2) if d else 0.0


def write_json(path: str, data: Dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")
