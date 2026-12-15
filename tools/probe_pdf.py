import sys
from pypdf import PdfReader

#打印总页数 + 每页字符数，判断有没有文字层、定位章节页码

# GBK 控制台遇到 PDF 里的生僻符号会抛 UnicodeEncodeError，改成替换而不是崩溃
sys.stdout.reconfigure(errors="replace")

src = sys.argv[1]
reader = PdfReader(src)
print("总页数:", len(reader.pages))
for i, page in enumerate(reader.pages):
    t = page.extract_text() or ""
    print(f"p{i:03d} chars={len(t):5d}  {t[:40].replace(chr(10),' ')}")