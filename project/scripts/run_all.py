import argparse
import os
import subprocess
import sys
from pathlib import Path


def run_step(cmd, cwd, env):
    print(f"[RUN] {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, check=True, env=env)


def main():
    parser = argparse.ArgumentParser(description="Run full YKT analysis pipeline.")
    parser.add_argument("--db-path", type=str, default="project/data/raw/douyin_comments.db")
    parser.add_argument("--output-dir", type=str, default="project/data/processed")
    parser.add_argument("--config", type=str, default="project/config/default.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timezone", type=str, default="Asia/Shanghai")
    args = parser.parse_args()

    cwd = str(Path(__file__).resolve().parents[2])
    python_executable = sys.executable
    child_env = os.environ.copy()
    for env_name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        child_env.setdefault(env_name, "1")
    common = [
        "--db-path",
        args.db_path,
        "--output-dir",
        args.output_dir,
        "--config",
        args.config,
        "--seed",
        str(args.seed),
        "--timezone",
        args.timezone,
    ]
    steps = [
        [python_executable, "project/scripts/01_data_cleaning.py"] + common,
        [python_executable, "project/scripts/02_basic_stats.py"] + common,
        [python_executable, "project/scripts/03_text_analysis.py"] + common,
        [python_executable, "project/scripts/04_sentiment.py"] + common,
        [python_executable, "project/scripts/05_topic_model.py"] + common,
        [python_executable, "project/scripts/06_insight_mining.py"] + common,
        [python_executable, "project/scripts/07_dashboard_report.py"] + common,
    ]
    for cmd in steps:
        run_step(cmd, cwd, child_env)
    print("Pipeline completed.")


if __name__ == "__main__":
    main()
