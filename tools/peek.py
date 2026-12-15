import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
L = [json.loads(x) for x in (ROOT/"out/chunks.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
print("总块数:", len(L))
for c in L[:5]:
    body = c["text"].split("\n", 1)[-1]
    print(f"\n[{c['id']}] {c['char_count']}字")
    print("  HEAD:", body[:45])
    print("  TAIL:", body[-45:])

txt = (ROOT/"data/doc.txt").read_text(encoding="utf-8")
i = txt.find("在前")
print("\ndoc.txt 中 '在前' 位置:", i)
if i != -1:
    print("上下文:", repr(txt[max(0,i-40):i+40]))