import pathlib
import re
import sys

#只留真标题，假标题（代码注释 #、坐标轴刻度）降级或删除

p = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path("data/doc.txt")
lines = p.read_text(encoding="utf-8").splitlines()

REAL = re.compile(r"^(#{1,2})\s+(第\d+章|\d+(?:\.\d+){0,2})\s")
MATH = re.compile(r"[=<>+*/\\\[\]]|>>>")

out, kept, demoted = [], [], 0
for ln in lines:
    s = ln.strip()
    if s.startswith("#"):
        body = s.lstrip("#").strip()
        # 真标题：编号开头 + 后面有汉字/字母 + 不含公式/代码符号
        if REAL.match(s) and re.search(r"[^\d.\s]", body) and not MATH.search(body):
            out.append(s)
            kept.append(s)
            continue
        # 纯刻度行（0.0 0.2 0.4...）：直接丢掉
        if re.fullmatch(r"[\d.\s]+", body):
            demoted += 1
            continue
        # 其余假标题：去 # 降级为正文
        s = body
        demoted += 1
    out.append(s)

p.write_text("\n".join(out), encoding="utf-8")
print(f"kept headings: {len(kept)}  demoted: {demoted}")
for k in kept:
    print(k)