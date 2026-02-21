import argparse
import subprocess
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Project entrypoint for the Yekaitai Douyin comment analytics showcase.",
        epilog=(
            "Examples:\n"
            "  python main.py --run-all\n"
            "  python main.py --run-all --db-path C:/path/to/your.db\n"
            "  python main.py --run-all --seed 123 --timezone Asia/Shanghai"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Forward execution to project/scripts/run_all.py.",
    )
    parser.add_argument("--db-path", type=str, default="project/data/raw/douyin_comments.db")
    parser.add_argument("--output-dir", type=str, default="project/data/processed")
    parser.add_argument("--config", type=str, default="project/config/default.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timezone", type=str, default="Asia/Shanghai")
    return parser


def main() -> int:
    parser = build_parser()
    args, passthrough = parser.parse_known_args()
    if not args.run_all:
        parser.print_help()
        return 0

    repo_root = Path(__file__).resolve().parent
    cmd = [
        sys.executable,
        "project/scripts/run_all.py",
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
    cmd.extend(passthrough)
    subprocess.run(cmd, cwd=repo_root, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
