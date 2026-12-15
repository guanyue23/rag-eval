# embed.py —— 为 RAG 建立本地向量索引，并按问题检索 top-k chunk
# 模型：BAAI/bge-small-zh-v1.5（sentence-transformers）
#
# 用法：
#   python src/embed.py --build                  # out/chunks.jsonl -> out/embeddings.npy + out/chunk_ids.json
#   python src/embed.py --search "如何选择最优参数"  # 返回最相似的 3 个 chunk
#
# 依赖：pip install sentence-transformers
# 首次运行会从 Hugging Face 下载模型；想离线跑，需提前把模型放进本地缓存。
import argparse  # 解析 --build / --search
import json  # 读写 JSONL 和 chunk_ids.json
import os  # 原子替换临时文件
import sys  # 调整 Windows 控制台编码
from pathlib import Path  # 统一处理项目路径

import numpy as np  # 保存 embedding、计算余弦相似度

ROOT = Path(__file__).resolve().parents[1]  # 项目根目录：src/embed.py 的上一级
CHUNKS_PATH = ROOT / "out" / "chunks.jsonl"  # 分块结果，由 src/chunk.py 生成
EMBEDDINGS_PATH = ROOT / "out" / "embeddings.npy"  # 每个 chunk 一行向量
CHUNK_IDS_PATH = ROOT / "out" / "chunk_ids.json"  # 第 i 行向量对应的 chunk id
MODEL_NAME = "BAAI/bge-small-zh-v1.5"  # 中文小模型，512 维，速度快
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："  # BGE 检索短问题时的推荐前缀
BATCH_SIZE = 32  # 编码批大小，CPU 上 32 比较稳
DEFAULT_TOP_K = 3  # 默认返回 3 条


def _display(path: Path) -> str:
    """优先打印相对项目根目录的路径，终端里更短。"""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def load_chunks(path: Path = CHUNKS_PATH) -> list[dict]:
    """读取并校验 chunks.jsonl，返回记录列表。"""
    if not path.is_file():
        raise SystemExit(f"找不到 {_display(path)}，请先运行 python src/chunk.py")

    records: list[dict] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line:  # 允许空行
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{_display(path)}:{lineno} 不是合法 JSON：{exc}") from exc
            if not isinstance(rec, dict):
                raise SystemExit(f"{_display(path)}:{lineno} 应该是 JSON 对象")

            rid = str(rec.get("id", "")).strip()
            text = str(rec.get("text", "")).strip()
            if not rid or not text:
                raise SystemExit(f"{_display(path)}:{lineno} 缺少 id 或 text")
            if rid in seen:
                raise SystemExit(f"{_display(path)}:{lineno} 出现重复 id：{rid}")

            seen.add(rid)
            rec["id"] = rid  # 统一成字符串，避免数字 id 导致后面类型不一致
            rec["text"] = text
            records.append(rec)

    if not records:
        raise SystemExit(f"{_display(path)} 中没有任何 chunk")
    return records


def load_model(model_name: str = MODEL_NAME):
    """加载 sentence-transformers 模型；优先离线读本地缓存。

    关键：HF_HUB_OFFLINE 必须在 import sentence_transformers 之前设置。
    huggingface_hub 在 import 时就把该环境变量读成模块常量，事后设置无效，
    仍会向 huggingface.co 发 HEAD 请求——国内直连每次卡 10 秒 ×5 次重试。
    """
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit(
            "缺少依赖 sentence-transformers。\n"
            "安装：pip install sentence-transformers\n"
            "首次运行需先下载 BAAI/bge-small-zh-v1.5。"
        ) from exc

    try:
        return SentenceTransformer(model_name)
    except Exception as exc:
        raise SystemExit(
            f"离线加载模型失败：{model_name}（本地缓存不完整）\n"
            f"解决：先联网下载一次模型，或设置 HF_ENDPOINT 镜像后重试。\n{exc}"
        ) from exc


_MODEL = None  # 进程内共享的模型实例


def get_model():
    """返回当前进程共享的模型；第一次调用时才真正加载。"""
    global _MODEL
    if _MODEL is None:
        _MODEL = load_model()
    return _MODEL


def encode(model, texts: list[str], *, is_query: bool = False) -> np.ndarray:
    """把文本编码成 float32、L2 归一化后的二维数组。"""
    if not texts:
        raise SystemExit("没有可编码的文本")

    payload = [QUERY_PREFIX + t for t in texts] if is_query else texts
    vectors = model.encode(
        payload,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,  # 先让模型归一化，下面再兜底一次
        convert_to_numpy=True,
        show_progress_bar=not is_query,  # 批量构建时显示进度，单条查询时不显示
    )
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim == 1:  # 某些实现单条输入会返回一维
        vectors = vectors.reshape(1, -1)
    if vectors.ndim != 2 or vectors.shape[0] != len(texts):
        raise SystemExit(f"编码结果形状异常：{vectors.shape}，期望 {len(texts)} 行")

    # 兜底归一化：即使模型忽略 normalize_embeddings，后面也能直接点积当余弦相似度
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vectors = vectors / norms

    if not np.isfinite(vectors).all():
        raise SystemExit("编码结果包含 NaN/Inf，请检查输入文本或模型")
    return vectors.astype(np.float32, copy=False)


def encode_texts(texts: list[str], *, is_query: bool = False) -> np.ndarray:
    """加载（进程内只加载一次）并编码文本，供 eval 等调用方复用。"""
    return encode(get_model(), texts, is_query=is_query)


def _save_embeddings(path: Path, vectors: np.ndarray) -> None:
    """先写临时文件再替换，避免构建中断留下半个 .npy。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("wb") as fh:
            np.save(fh, vectors, allow_pickle=False)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _save_ids(path: Path, ids: list[str]) -> None:
    """同样用临时文件原子替换 chunk_ids.json。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            json.dump(ids, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def build(
    chunks_path: Path = CHUNKS_PATH,
    embeddings_path: Path = EMBEDDINGS_PATH,
    ids_path: Path = CHUNK_IDS_PATH,
) -> None:
    """--build：读取 chunks.jsonl，编码全部 chunk 并保存索引。"""
    records = load_chunks(chunks_path)
    ids = [str(rec["id"]) for rec in records]
    texts = [str(rec["text"]) for rec in records]

    print(f"模型：{MODEL_NAME}")
    print(f"读取：{_display(chunks_path)}（{len(records)} 个 chunk）")
    print("编码中……")
    vectors = encode_texts(texts, is_query=False)

    if vectors.shape[0] != len(ids):
        raise SystemExit(f"向量行数 {vectors.shape[0]} 与 chunk 数 {len(ids)} 不一致")

    _save_embeddings(embeddings_path, vectors)
    _save_ids(ids_path, ids)  # 最后写 id，确保长度与向量一致时才落盘

    print(f"完成：{len(ids)} 个 chunk，维度 {vectors.shape[1]}")
    print(f"保存：{_display(embeddings_path)}")
    print(f"保存：{_display(ids_path)}")


def load_index(
    embeddings_path: Path = EMBEDDINGS_PATH,
    ids_path: Path = CHUNK_IDS_PATH,
) -> tuple[np.ndarray, list[str]]:
    """读取 embeddings.npy 和 chunk_ids.json，并校验两者行数一致。"""
    missing = [p for p in (embeddings_path, ids_path) if not p.is_file()]
    if missing:
        names = "、".join(_display(p) for p in missing)
        raise SystemExit(f"找不到索引文件：{names}\n请先运行 python src/embed.py --build")

    try:
        embeddings = np.load(embeddings_path, allow_pickle=False)
    except Exception as exc:
        raise SystemExit(f"读取 {_display(embeddings_path)} 失败：{exc}") from exc

    try:
        with ids_path.open("r", encoding="utf-8") as fh:
            ids_raw = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"读取 {_display(ids_path)} 失败：{exc}") from exc

    if not isinstance(ids_raw, list) or not all(isinstance(x, (str, int)) for x in ids_raw):
        raise SystemExit(f"{_display(ids_path)} 应该是一个字符串数组")

    ids = [str(x) for x in ids_raw]
    if embeddings.ndim != 2:
        raise SystemExit(f"{_display(embeddings_path)} 应该是二维数组，实际 {embeddings.shape}")
    if embeddings.shape[0] != len(ids):
        raise SystemExit(
            f"索引不一致：{embeddings.shape[0]} 行向量，但 {len(ids)} 个 chunk id。\n"
            "请重新运行 python src/embed.py --build"
        )
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{_display(ids_path)} 中有重复 id，请重新运行 --build")
    if len(ids) == 0:
        raise SystemExit("索引为空，请先运行 python src/embed.py --build")

    return embeddings.astype(np.float32, copy=False), ids


def load_chunk_lookup(path: Path = CHUNKS_PATH) -> dict[str, dict]:
    """读取 chunk 正文用于展示；缺失或损坏时退化为只显示 id。"""
    lookup: dict[str, dict] = {}
    if not path.is_file():
        return lookup
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and rec.get("id") is not None:
                lookup[str(rec["id"])] = rec
    return lookup


def search(
    question: str,
    *,
    top_k: int = DEFAULT_TOP_K,
    embeddings_path: Path = EMBEDDINGS_PATH,
    ids_path: Path = CHUNK_IDS_PATH,
    chunks_path: Path = CHUNKS_PATH,
) -> list[tuple[str, float]]:
    """--search：编码问题，按余弦相似度返回 top-k（id, score）。"""
    question = question.strip()
    if not question:
        raise SystemExit("问题不能为空")
    if top_k < 1:
        raise SystemExit("top-k 必须大于等于 1")

    embeddings, ids = load_index(embeddings_path, ids_path)
    query = encode_texts([question], is_query=True)[0]

    # 索引在 build 时已归一化；这里再归一化一次，防止手工替换过 .npy 导致分数失真
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    embeddings = embeddings / norms

    scores = embeddings @ query
    if not np.isfinite(scores).all():
        raise SystemExit("相似度出现 NaN/Inf，索引文件可能已损坏，请重新 --build")

    k = min(top_k, len(ids))
    order = np.argsort(-scores, kind="stable")[:k]  # 稳定排序：同分时保持原顺序

    lookup = load_chunk_lookup(chunks_path)
    if not lookup:
        print(f"提示：读不到 {_display(chunks_path)}，下面只显示 id 和分数。", file=sys.stderr)

    print(f"问题：{question}")
    print(f"索引：{len(ids)} 个 chunk，维度 {embeddings.shape[1]}，模型 {MODEL_NAME}")
    print()
    for rank, idx in enumerate(order, 1):
        cid = ids[int(idx)]
        rec = lookup.get(cid, {})
        meta = " / ".join(
            x for x in (str(rec.get("chapter") or "").strip(), str(rec.get("section") or "").strip()) if x
        )
        print(f"[{rank}] score={float(scores[int(idx)]):.4f}  id={cid}" + (f"  {meta}" if meta else ""))

        text = str(rec.get("text") or "").strip()
        if text:
            for line in text.splitlines():
                print(f"    {line}" if line else "")
        print()

    return [(ids[int(i)], float(scores[int(i)])) for i in order]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="为 RAG 建立/查询 bge-small-zh-v1.5 向量索引",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例：\n"
            "  python src/embed.py --build\n"
            '  python src/embed.py --search "如何选择最优参数"'
        ),
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true", help="从 out/chunks.jsonl 构建索引")
    mode.add_argument("--search", metavar="问题", help="检索与问题最相似的 chunk")
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        metavar="N",
        help=f"返回条数（默认 {DEFAULT_TOP_K}）",
    )
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # Windows 控制台遇到生僻字符时用 ? 代替

    if args.build:
        build()
    else:
        search(args.search, top_k=args.top_k)


if __name__ == "__main__":
    main()
