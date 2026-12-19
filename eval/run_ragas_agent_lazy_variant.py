"""对 agent_lazy v2/v3 的 dev 81 题结果跑 RAGAS（.venv 运行）。
用法: $env:RAGAS_VARIANT='v2'; .venv\Scripts\python.exe eval\run_ragas_agent_lazy_variant.py --workers 4 --out _ragas_agent_lazy_dev_v2_scores.jsonl --sum _ragas_agent_lazy_dev_v2_summary.json
"""
from __future__ import annotations
import os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import run_ragas  # noqa: E402

v = os.environ.get("RAGAS_VARIANT", "v2")
run_ragas.DS_PATH = ROOT / "eval" / f"ragas_dataset_agent_lazy_dev_{v}.jsonl"
run_ragas.OUT_PATH = ROOT / "out" / f"ragas_agent_lazy_dev_{v}_scores.jsonl"
run_ragas.SUM_PATH = ROOT / "out" / f"ragas_agent_lazy_dev_{v}_summary.json"

if __name__ == "__main__":
    run_ragas.main()
