"""PEFT issue 试水集：用 HeteroAgentTools（bge-m3 + BM25 RRF + bge-reranker-base）重排搜索，算 Hit@k。"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agent_tools import HeteroAgentTools

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(ROOT / "eval/questions_issues_peft_trial.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "out/eval_issues_peft_trial_rerank.json"))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    qs = [json.loads(l) for l in Path(a.questions).read_text(encoding="utf-8").splitlines() if l.strip()]
    tools = HeteroAgentTools(device=a.device)
    print(f"loaded {len(qs)} questions, tools load {tools.load_seconds}s", flush=True)
    rows = []
    for q in qs:
        parents = tools.search_kb(q["question"])
        top5 = []
        for p in parents:
            top5.extend(p.get("hit_chunk_ids", []))
        top5 = top5[:5]
        gold = list(q["gold_chunks"])
        hit_rank = next((i+1 for i,c in enumerate(top5) if c in gold), None)
        inter = set(top5) & set(gold)
        rows.append({"qid": q["qid"], "doc_type": q.get("doc_type"), "type": q.get("type"), "question": q["question"],
                     "gold_chunks": gold, "top5": top5, "hit_rank": hit_rank,
                     "coverage": round(len(inter)/len(gold), 4) if gold else 0, "all_gold": set(gold) <= set(top5)})
        print(q["qid"], "hit_rank", hit_rank, "top5", top5, flush=True)
    n = len(rows)
    def agg(rs):
        return {"n": len(rs), "hit@1": round(sum(r["hit_rank"]==1 for r in rs)/len(rs),4) if rs else 0,
                "hit@3": round(sum(r["hit_rank"] is not None and r["hit_rank"]<=3 for r in rs)/len(rs),4) if rs else 0,
                "hit@5": round(sum(r["hit_rank"] is not None for r in rs)/len(rs),4) if rs else 0,
                "mrr@5": round(sum((1/r["hit_rank"]) if r["hit_rank"] else 0 for r in rs)/len(rs),4) if rs else 0,
                "coverage@5": round(sum(r["coverage"] for r in rs)/len(rs),4) if rs else 0,
                "all_gold@5": round(sum(r["all_gold"] for r in rs)/len(rs),4) if rs else 0}
    out = {"meta": {"n": n, "config": "bge-m3 + BM25 RRF -> bge-reranker-base top20->top5"}, "overall": agg(rows), "results": rows}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out["overall"], ensure_ascii=False))

if __name__ == "__main__":
    main()
