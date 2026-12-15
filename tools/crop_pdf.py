import sys
from pypdf import PdfReader, PdfWriter

#截取第 187–224 页（第 6 章），把 314 页缩到 38 页

src, start, end = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
dst = "data/raw/doc.pdf"

reader = PdfReader(src)
writer = PdfWriter()
for i in range(start, min(end, len(reader.pages))):
    writer.add_page(reader.pages[i])

with open(dst, "wb") as f:
    writer.write(f)

out = PdfReader(dst)
total = sum(len(p.extract_text() or "") for p in out.pages)
print(f"已写出 {dst}，{len(out.pages)} 页，共 {total} 字符")