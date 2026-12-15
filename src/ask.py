"""提问入口：单条提问或交互式对话。

用法：
    python src/ask.py "6.2.3 讲了什么？"          # 单条提问
    python src/ask.py                              # 进入交互模式（输入 exit 退出）
    python src/ask.py "问题" --no-llm               # 只看检索结果，不调用大模型
    python src/ask.py "问题" --debug                # 打印路由、精排前后名次

链路：编号路由 -> 向量+BM25 RRF -> bge-reranker 精排 -> 节去重 -> 拼 context -> 生成
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import bm25  # noqa: E402
import embed  # noqa: E402
import generate  # noqa: E402
import hybrid  # noqa: E402


class Engine:
    """把索引、模型都只加载一次，重复提问时不再重复初始化。"""

    def __init__(self, use_rerank: bool = True, use_dedup: bool = True, device: str = "cuda"):
        t0 = time.time()
        self.chunks, self.chunk_ids, self.embeddings, self.chunk_sections = hybrid.load_index_data()
        self.index = bm25.BM25Index(self.chunks)
        self.texts = {str(c["id"]): str(c.get("text") or "") for c in self.chunks}
        self.use_dedup = use_dedup
        self.reranker = None
        if use_rerank:
            self.reranker = hybrid.load_reranker(hybrid.RERANK_MODEL_DIR, device=device)
        self.load_seconds = time.time() - t0

    def retrieve(self, question: str, top_k: int = 5, debug: bool = False) -> tuple[list[dict], str]:
        t0 = time.time()
        qvec = embed.encode_texts([question], is_query=True)[0]  # (1,512) -> (512,)
        cands, route = hybrid.route_candidates(
            question, qvec, self.embeddings, self.chunk_ids,
            self.chunk_sections, self.index, fusion="rrf", route=True,
        )
        if self.reranker is not None:
            cands = hybrid.rerank_candidates(
                question, cands, self.texts, self.reranker,
                top_in=hybrid.RERANK_TOP_IN, top_out=hybrid.RERANK_TOP_IN,
            )
        selected = (
            hybrid.dedup_candidates(cands, k=top_k)
            if (self.use_dedup and self.reranker is not None)
            else cands[:top_k]
        )
        if debug:
            print(f"[debug] route={route} 候选={len(cands)} 检索耗时={(time.time() - t0) * 1000:.0f}ms")
            for i, c in enumerate(selected, 1):
                pre = c.get("pre_rank")
                print(f"  [{i}] {c['section']:<16} {c['id']:<6} score={c.get('score', 0):.4f} pre_rank={pre}")
        return selected, route

    def ask(self, question: str, client, top_k: int = 5, max_tokens: int = 600) -> dict:
        selected, route = self.retrieve(question, top_k=top_k)
        context = generate.format_context(selected, self.texts)
        t0 = time.time()
        text, usage, latency_ms = generate.call_model(
            client, generate.DEFAULT_MODEL, question, context, max_tokens
        )
        elapsed = (time.time() - t0) * 1000 if latency_ms is None else float(latency_ms)
        citations, refused, no_citation = generate.parse_answer(text, len(selected))
        return {
            "answer": text, "citations": citations, "refused": refused,
            "no_citation": no_citation, "route": route, "elapsed_ms": elapsed, "usage": usage,
        }


def print_result(result: dict, selected: list[dict]) -> None:
    print("\n答案：")
    print(result["answer"])
    print("\n引用来源：")
    for i, c in enumerate(selected, 1):
        mark = "" if i not in result["citations"] else "  <- 被引用"
        print(f"  [{i}] {c['section']:<18} {c['id']}{mark}")
    flag = "拒答" if result["refused"] else ("无引用" if result["no_citation"] else "已引用")
    print(f"\n[{flag}] 生成耗时 {result['elapsed_ms']:.0f} ms\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="对《深度学习入门》全书提问")
    parser.add_argument("question", nargs="?", help="要问的问题；不填则进入交互模式")
    parser.add_argument("--top-k", type=int, default=5, help="喂给模型的段落数")
    parser.add_argument("--max-tokens", type=int, default=600)
    parser.add_argument("--no-llm", action="store_true", help="只做检索，不调用大模型")
    parser.add_argument("--no-rerank", action="store_true", help="关闭精排（更快）")
    parser.add_argument("--no-dedup", action="store_true", help="关闭节去重")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)

    engine = Engine(use_rerank=not args.no_rerank, use_dedup=not args.no_dedup, device=args.device)
    client = None if args.no_llm else generate.build_client()
    print(f"索引就绪：{len(engine.chunks)} 个 chunk，加载 {engine.load_seconds:.1f}s"
          f"（路由+混合{' + 精排' if engine.reranker else ''}{' + 节去重' if engine.use_dedup else ''}）")

    if args.question:
        selected, _ = engine.retrieve(args.question, top_k=args.top_k, debug=args.debug)
        if client is None:
            for i, c in enumerate(selected, 1):
                print(f"[{i}] {c['section']} {c['id']} {c.get('score', 0):.4f}")
                print("    " + engine.texts[c["id"]][:160].replace("\n", " "))
            return
        print_result(engine.ask(args.question, client, args.top_k, args.max_tokens), selected)
        return

    print("交互模式：直接输入问题，exit 退出。")
    while True:
        try:
            question = input("问> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            break
        selected, _ = engine.retrieve(question, top_k=args.top_k, debug=args.debug)
        if client is None:
            for i, c in enumerate(selected, 1):
                print(f"[{i}] {c['section']} {c['id']}")
            continue
        print_result(engine.ask(question, client, args.top_k, args.max_tokens), selected)


if __name__ == "__main__":
    main()
