import logging
import re
import sys
from collections import Counter
from pathlib import Path

#解析 PDF → 过滤页眉页脚 → 按行合并成段 → 标题去重 → 剥页码 → 写整篇文本	

logging.getLogger("pdfminer").setLevel(logging.ERROR)

RAW, OUT = Path("data/raw"), Path("data")
if len(sys.argv) > 1:                      # 显式指定输入 PDF（扩库时传全书）
    pdf = Path(sys.argv[1])
elif (RAW / "doc.pdf").exists():
    pdf = RAW / "doc.pdf"
else:
    pdf = sorted(RAW.glob("*.pdf"))[0]
TXT = OUT / "doc.txt" if len(sys.argv) <= 2 else Path(sys.argv[2])

from unstructured.partition.pdf import partition_pdf

els = partition_pdf(filename=str(pdf), strategy="fast")
print("categories:", dict(Counter(e.category for e in els)))


def norm(s: str) -> str:
    return re.sub(r"[\s\u3000\u2002\u2003]+", " ", s).strip()


lines = []
for e in els:
    if e.category in ("Header", "Footer", "PageBreak"):
        continue
    t = norm(str(e))
    if not t:
        continue
    if re.fullmatch(r"\d{1,4}", t):        # 纯页码行
        continue
    lines.append(t)
print("text_lines:", len(lines))

CHAP = re.compile(r"^第\s*\d+\s*章")
SEC = re.compile(r"^\d+(?:\.\d+){1,2}\s+\S")
END = "。！？!?；;：:”』」）)…"

paras: list[str] = []
buf: list[str] = []
seen: set[str] = set()


def flush() -> None:
    global buf
    if buf:
        p = "".join(buf).strip()
        p = re.sub(r"(?<=\D)\d{3}$", "", p).strip()   # 剥段尾页码（第6章是 187-224 页）
        if p:
            paras.append(p)
        buf = []


for ln in lines:
    if CHAP.match(ln) or (SEC.match(ln) and len(ln) < 30 and "。" not in ln):
        flush()
        key = norm(ln)
        if key in seen:          # 重复的运行页眉
            continue
        seen.add(key)
        paras.append(("# " if CHAP.match(ln) else "## ") + ln)
        continue
    buf.append(ln)
    if ln[-1] in END or sum(len(x) for x in buf) > 400:
        flush()
flush()

text = "\n\n".join(paras)
if len(text) < 5000:
    raise SystemExit(f"解析异常：只有 {len(text)} 字符")

out = TXT
out.write_text(text, encoding="utf-8")
heads = [p for p in paras if p.startswith("#")]
print(f"paragraphs={len(paras)} headings={len(heads)} chars={len(text)} avg_para={len(text)//len(paras)}")
print("标题列表:", heads)
print(f"saved: {out} ({out.stat().st_size} bytes)")
print("---- preview ----")
print("\n".join(paras[:4])[:500])