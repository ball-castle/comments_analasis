# 叶开泰中医药文旅抖音评论数据分析  
# Yekaitai TCM Cultural Tourism Douyin Comment Analytics

## 项目概述 | Overview
本仓库用于展示“叶开泰中医药文化街区”相关抖音评论的数据分析成果，覆盖清洗、统计、文本分析、情感分析、主题建模和洞察挖掘全流程。  
This repository showcases an end-to-end analytics pipeline for Douyin comments related to Yekaitai traditional Chinese medicine cultural tourism.

## 研究背景与数据来源 | Background and Data
- 研究对象：叶开泰中医药文化街区相关评论内容。
- 数据载体：SQLite 数据库 `project/data/raw/douyin_comments.db`。
- 关键表：`douyin_aweme`、`douyin_aweme_comment`。
- 目标：识别消费需求、体验亮点与痛点，并形成可复用的分析流程。

## 方法流程 | Pipeline (01-07)
1. `01_data_cleaning.py`：数据清洗、主题相关性过滤、漏斗与抽样质检。
2. `02_basic_stats.py`：时间趋势、互动热度、用户行为统计。
3. `03_text_analysis.py`：分词、词频、N-gram、共现网络。
4. `04_sentiment.py`：情感打分、结构占比、时间趋势、方面情感。
5. `05_topic_model.py`：LDA 选 K、主题词、主题分布与主题情感。
6. `06_insight_mining.py`：需求词、痛点词、期望触发词挖掘。
7. `07_dashboard_report.py`：汇总指标、验收检查、最终报告与看板。

## 展示成果索引 | Showcase Artifacts
- 最终报告：`project/output/reports/final_report.md`
- 指标摘要：`project/output/reports/summary_metrics.json`
- 验收检查：`project/output/reports/validation_checks.csv`
- 交付包（保留最新版）：`project/output/reports/deliverables_crawler_uv_20260221_095112`
- 示例资料：`example/`

## 快速开始 A（使用仓库内置数据库） | Quick Start A (Built-in DB)
```bash
uv sync
uv run python project/scripts/run_all.py
```

`pip` 方式：
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python project/scripts/run_all.py
```

## 快速开始 B（使用自备 SQLite 数据） | Quick Start B (Custom DB)
```bash
uv run python project/scripts/run_all.py --db-path "C:/path/to/your.db"
```

## 目录结构 | Project Structure
```text
comments_analasis/
├─ README.md
├─ LICENSE
├─ pyproject.toml
├─ requirements.txt
├─ main.py
├─ example/
├─ project/
│  ├─ config/
│  ├─ data/
│  │  ├─ raw/
│  │  └─ processed/
│  ├─ scripts/
│  └─ output/
│     ├─ figures/
│     └─ reports/
└─ .github/workflows/
```

## 关键产出说明 | Key Outputs
- `project/data/processed/*.csv`：清洗结果、情感结果、主题结果、洞察结果。
- `project/data/processed/basic_stats_tables.xlsx`：统计汇总表。
- `project/output/figures/*.png`：核心可视化图表。
- `project/output/reports/*.md`：过程报告与最终报告。

## 入口脚本 | Entry Point
根目录提供入口脚本 `main.py`：
```bash
python main.py --help
python main.py --run-all
```

## 风险与合规声明 | Risk and Compliance Notice
- 本仓库为成果展示用途，包含评论明细与数据库文件。
- 使用者需确保已获得相应数据使用授权，并遵循平台规则与适用法律法规。
- 请勿将本仓库数据用于任何侵犯隐私、违法或违规用途。

## License
本项目采用 MIT License，详见 `LICENSE`。  
This project is licensed under the MIT License.

## 引用方式 | Citation
```text
叶开泰中医药文旅项目组. 叶开泰中医药文旅抖音评论数据分析 (GitHub Repository).
```
