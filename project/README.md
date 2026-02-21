# 叶开泰抖音评论数据分析项目

## 目录
- `data/raw`：原始 SQLite 数据库
- `data/processed`：清洗与建模中间产物
- `config`：过滤规则、词典、参数配置
- `scripts`：01-07 分析脚本与 `run_all.py`
- `output/figures`：图表输出
- `output/reports`：报告、校验和 JSON 指标

## 文件用途速查
- `project/config/default.yaml`：主配置文件，控制清洗规则、情感阈值、主题参数、洞察词典。
- `project/config/stopwords.txt`：分词停用词，影响词频、词云、主题和痛点统计。
- `project/config/custom_dict.txt`：jieba 自定义词典，保证“中医药文化街区”等专有词不被切碎。
- `project/scripts/01_data_cleaning.py`：数据库读取、清洗过滤、漏斗统计、抽样质检文件生成。
- `project/scripts/02_basic_stats.py`：时间趋势、互动热度、用户行为与高赞评论表输出。
- `project/scripts/03_text_analysis.py`：词频、词云、N-gram、共现网络计算与可视化。
- `project/scripts/04_sentiment.py`：情感打分、极性分布、时间趋势、方面情感雷达、正负面词表。
- `project/scripts/05_topic_model.py`：LDA 选 K、主题关键词、主题分布、主题时间演化、主题情感热力图。
- `project/scripts/06_insight_mining.py`：需求词、痛点词、消费者期望触发句式提取。
- `project/scripts/07_dashboard_report.py`：汇总指标、验收检查、12 图拼板与最终报告生成。
- `project/scripts/run_all.py`：按 01 到 07 顺序一键执行全流程。
- `project/data/processed/*.csv`：每一步的中间结果和最终结构化指标表。
- `project/output/reports/final_report.md`：最终文字报告。
- `project/output/reports/summary_metrics.json`：核心指标摘要，便于程序读取。
- `project/output/reports/validation_checks.csv`：自动化验收检查结果。

## 快速运行（建议 `tongueai` 环境）
```bash
conda run -n tongueai pip install -r project/requirements.txt
conda run -n tongueai python project/scripts/run_all.py
```

## 单步脚本
每个脚本统一支持：
- `--db-path`
- `--input-csv`
- `--output-dir`
- `--config`
- `--seed`
- `--timezone`
