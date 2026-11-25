#!/usr/bin/env python3
"""ประกอบ 02_lab/README.md จาก tools/README.template.md + พรอมต์ใน PROMPTS.md + หัวข้อทฤษฎีใน 01_theory/README.md

  python week02/lab2_filter/02_lab/tools/build_readme.py      # รันจากที่ไหนก็ได้ ใช้ Python มาตรฐานอย่างเดียว

ในแม่แบบ   @@1ก@@ ... @@16ข@@ @@17.1@@  ถูกแทนด้วยพรอมต์จาก PROMPTS.md แบบตรงตัวอักษร
           @@T7@@                        ถูกแทนด้วยลิงก์ไปยังทฤษฎีข้อ 7
แก้พรอมต์ที่ PROMPTS.md ที่เดียว แล้วรันสคริปต์นี้ใหม่ทุกครั้ง
"""
import os
import re
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.normpath(os.path.join(HERE, ".."))
THEORY = os.path.normpath(os.path.join(LAB, "..", "01_theory", "README.md"))


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def anchor(heading):
    """ทำ anchor แบบเดียวกับ GitHub: ตัวพิมพ์เล็ก ตัดเครื่องหมายวรรคตอน เว้นวรรคเป็นขีด"""
    keep = [c for c in heading.strip().lower() if unicodedata.category(c)[0] in "LMN" or c in " -_"]
    return "".join(keep).replace(" ", "-")


def main():
    prompts = re.findall(r"```text\n(.*?)\n```", read(os.path.join(LAB, "PROMPTS.md")), re.S)
    keys = [f"{i}{s}" for i in range(1, 17) for s in ("ก", "ข")] + ["17.1"]
    assert len(prompts) == len(keys), (len(prompts), len(keys))
    doc = read(os.path.join(HERE, "README.template.md"))
    for key, prompt in zip(keys, prompts):
        tag = f"@@{key}@@"
        assert doc.count(tag) == 1, key
        doc = doc.replace(tag, "```text\n" + prompt + "\n```")
    items = dict(re.findall(r"^### (\d+) · (.+)$", read(THEORY), re.M))
    for num, title in items.items():
        link = f"[ข้อ {num}](../01_theory/README.md#{anchor(num + ' · ' + title)})"
        doc = doc.replace(f"@@T{num}@@", link)
    left = re.findall(r"@@[^@\n]+@@", doc)
    assert not left, left
    with open(os.path.join(LAB, "README.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(doc)
    print("wrote README.md:", doc.count("\n"), "lines,", len(prompts), "prompts,", len(items), "theory items")


if __name__ == "__main__":
    main()
