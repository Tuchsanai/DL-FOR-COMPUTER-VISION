#!/usr/bin/env python3
"""ประกอบ README.md ของ 02_lab จาก tools/readme_src.md โดยแทน @@PROMPT ชื่อ@@ ด้วยพรอมต์จาก PROMPTS.md แบบตรงทุกตัวอักษร

  python tools/build_readme.py          # รันที่โฟลเดอร์ week02/lab1_color/02_lab (ใช้ Python ธรรมดา ไม่ต้องมี OpenCV)

แก้ข้อความของบทเรียนที่ tools/readme_src.md · แก้พรอมต์ที่ PROMPTS.md · แล้วรันไฟล์นี้ใหม่ทุกครั้ง
สคริปต์ตรวจด้วยว่าพรอมต์ทุกตัวถูกใช้ครบ และลิงก์ภายในของ README ชี้ไปยังไฟล์ที่มีอยู่จริง
"""
import io
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(HERE)

prompts_md = io.open(os.path.join(LAB, "PROMPTS.md"), encoding="utf-8").read()
blocks = {}
for m in re.finditer(r"(\*\*พรอมต์ (\S+) · [^\n]*\*\*)\n\n(```text\n.*?\n```)", prompts_md, flags=re.S):
    blocks[m.group(2)] = m.group(1) + "\n\n" + m.group(3)

src = io.open(os.path.join(HERE, "readme_src.md"), encoding="utf-8").read()
used = set()


def fill(m):
    used.add(m.group(1))
    return blocks[m.group(1)]


out = re.sub(r"@@PROMPT (\S+)@@", fill, src)
missing = set(blocks) - used
assert not missing, f"พรอมต์ที่ยังไม่ได้ใช้ใน README: {sorted(missing)}"
io.open(os.path.join(LAB, "README.md"), "w", encoding="utf-8", newline="\n").write(out)

bad = []
for target in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", out):
    if not target.startswith("http") and not os.path.exists(os.path.join(LAB, target)):
        bad.append(target)
print(f"README.md: {len(used)} prompts inserted, {len(out.splitlines())} lines, broken links: {sorted(set(bad)) or 'none'}")
