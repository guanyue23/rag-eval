"""对异构 135 题的 top5 子块（不展开父节）生成结果跑 RAGAS 四指标。"""
from __future__ import annotations
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import run_ragas  # noqa: E402
run_ragas.DS_PATH = ROOT / 'eval' / 'ragas_dataset_hetero_child.jsonl'
run_ragas.OUT_PATH = ROOT / '_ragas_hetero_child_scores.jsonl'
run_ragas.SUM_PATH = ROOT / '_ragas_hetero_child_summary.json'
if __name__ == '__main__':
    run_ragas.main()