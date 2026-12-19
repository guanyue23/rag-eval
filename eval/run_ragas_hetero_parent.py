"""对异构 135 题的 top5 父节生成结果跑 RAGAS 四指标。

输入: eval/ragas_dataset_hetero_parent.jsonl
输出: out/ragas_hetero_parent_scores.jsonl, out/ragas_hetero_parent_summary.json
用法: .venv\Scripts\python.exe eval\run_ragas_hetero_parent.py --limit 2
"""
from __future__ import annotations
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import run_ragas  # noqa: E402

run_ragas.DS_PATH = ROOT / "eval" / "ragas_dataset_hetero_parent.jsonl"
run_ragas.OUT_PATH = ROOT / "out" / "ragas_hetero_parent_scores.jsonl"
run_ragas.SUM_PATH = ROOT / "out" / "ragas_hetero_parent_summary.json"

if __name__ == "__main__":
    run_ragas.main()
