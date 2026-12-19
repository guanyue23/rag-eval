"""对 agent_lazy 的 dev 81 题结果跑 RAGAS 四指标（.venv 里运行）。
用法: .venv\Scripts\python.exe eval\run_ragas_agent_lazy_dev.py --limit 2
      .venv\Scripts\python.exe eval\run_ragas_agent_lazy_dev.py --workers 4 --out _ragas_agent_lazy_dev_scores.jsonl --sum _ragas_agent_lazy_dev_summary.json
"""
from __future__ import annotations
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import run_ragas  # noqa: E402

run_ragas.DS_PATH = ROOT / "eval" / "ragas_dataset_agent_lazy_dev.jsonl"
run_ragas.OUT_PATH = ROOT / "out" / "ragas_agent_lazy_dev_scores.jsonl"
run_ragas.SUM_PATH = ROOT / "out" / "ragas_agent_lazy_dev_summary.json"

if __name__ == "__main__":
    run_ragas.main()
