#!/usr/bin/env python3
"""ตรวจลำดับการสอนใน notebooks/ และแผนที่หัวข้อใน readme_parts/ (บท 1–17 และแอป 1–8)"""
import ast
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
NUMBER = re.compile(r"(A?\d+\.\d+)(?=\s|:|$)")
SUMMARY = re.compile(r"\*\*สรุป(?:\s+(A?\d+\.\d+))?(?=\s|:|\*)")
CHAPTER = re.compile(r"(?:บท(?:ที่)?\s*|หัวข้อ\s+(?=\d+\.))(\d+)")
# A bare API name or cv2.name in prose counts. np.mean does not teach cv2.mean.
NAME = re.compile(r"(?<![.a-zA-Z0-9_])(?:cv2\.)?([a-zA-Z_]\w*)", re.ASCII)
FOURCC = re.compile(r"(?<![.\w])fourcc(?!\w)", re.I | re.ASCII)
REQUIRED = ("ข้อผิดพลาดที่พบบ่อย", "ตัวอย่างเต็ม", "โจทย์ท้ายบท", "บันทึกตัวเลข")
# None means no teaching prerequisite. A string names the required Markdown concept.
UTILITY_EXEMPTIONS = {
    "setRNGSeed": None,          # ทำให้การสุ่มซ้ำได้
    "getTickCount": None,        # อ่านตัวนับเพื่อจับเวลา
    "getTickFrequency": None,    # แปลงหน่วยของตัวนับเวลา
    "VideoWriter_fourcc": "concept:fourcc",  # แพ็กรหัส codec เมื่ออธิบาย FourCC แล้ว
}


def markdown_lines(source):
    """Yield visible Markdown lines with their original (one-based) locations."""
    fence = ""
    for n, line in enumerate(source.splitlines(), 1):
        line = line.strip()
        marker = re.match(r"(`{3,}|~{3,})", line)
        if fence:
            if line.startswith(fence) and not line.lstrip(fence[0]).strip():
                fence = ""
        elif marker:
            fence = marker[1]
        else:
            yield n, line


def api_name(name):
    return name[:1].lower() + name[1:]


def markdown_names(line):
    names = {api_name(name) for name in NAME.findall(line)}
    # A standalone FourCC in explanatory prose also teaches the codec helper's concept.
    if FOURCC.search(line) and not line.startswith(("#", "![", "<!--")) and re.search(
        r"[^\W\d_]{2,}", FOURCC.sub("", line)
    ):
        names.add("concept:fourcc")
    return names


@dataclass
class Section:
    title: str
    location: str
    number: str = ""
    explained: bool = False
    has_code: bool = False
    summarized: bool = False
    cited: bool = False
    recorded: bool = False


def check_notebook(path, chapter, first_chapter, bad):
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    sections = []
    current = None
    seen = set()
    # Apps may draw on every numbered chapter, never on another app.
    mentioned = {name for name, first in first_chapter.items() if chapter is None or first < chapter}
    for index, cell in enumerate(cells, 1):
        source = "".join(cell["source"])
        where = f"{path.name} · เซลล์ {index}"
        if cell["cell_type"] == "markdown":
            for n, line in markdown_lines(source):
                mentioned.update(markdown_names(line))
                if line.startswith("## "):
                    title = line[3:].strip()
                    number = NUMBER.match(title)
                    current = Section(title, f"{where}:{n}", number[1] if number else "")
                    sections.append(current)
                if current is None:
                    continue
                current.cited |= any(1 <= int(ch) <= 17 for ch in CHAPTER.findall(line))
                summary = SUMMARY.match(line)
                if summary:
                    current.summarized |= summary[1] in (None, current.number)
                elif not line.startswith(("#", "![", "<!--", "---")) and re.search(r"[^\W\d_]", line):
                    current.explained = True
            continue
        if cell["cell_type"] != "code" or not source.strip():
            continue
        if current and not current.has_code:
            if current.number and not current.explained:
                bad.append((f"{where}:1", "ก", f"{current.number} ไม่มีข้อความอธิบายก่อนโค้ดแรก"))
            current.has_code = True
        record = current and "บันทึกตัวเลข" in current.title
        full_example = current and "ตัวอย่างเต็ม" in current.title
        if full_example and not record:
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            if not record:
                bad.append((f"{where}:{exc.lineno}", "ข", f"อ่านโค้ดไม่ได้ · {exc.msg}"))
            continue
        calls = {node.func for node in ast.walk(tree) if isinstance(node, ast.Call)}
        if record:
            methods = {ast.unparse(fn) for fn in calls}
            current.recorded |= ("json.dump" in methods or
                                 ("json.dumps" in methods and any(m.endswith((".write", ".write_text")) for m in methods)))
            continue
        attributes = sorted((n for n in ast.walk(tree) if isinstance(n, ast.Attribute)
                             and isinstance(n.value, ast.Name) and n.value.id == "cv2"),
                            key=lambda n: (n.lineno, n.col_offset))
        for fn in attributes:
            # Include callbacks such as sorted(contours, key=cv2.contourArea).
            api = getattr(cv2, fn.attr, None)
            if fn not in calls and (not callable(api) or isinstance(api, type) and issubclass(api, BaseException)):
                continue
            name = api_name(fn.attr)
            if fn.attr in seen:
                continue
            seen.add(fn.attr)
            if name in mentioned:
                continue
            if fn.attr in UTILITY_EXEMPTIONS:
                concept = UTILITY_EXEMPTIONS[fn.attr]
                if concept is None or concept in mentioned:
                    continue
            first = first_chapter.get(name)
            origin = f"บท {first}" if first else "ไม่พบในบท 1–17"
            title = current.title if current else "ก่อนหัวข้อแรก"
            bad.append((f"{where}:{fn.lineno}", "ข", f"cv2.{fn.attr} · {title} · กล่าวถึงครั้งแรก: {origin}"))

    numbers = []
    for section in sections:
        if section.number:
            numbers.append(section.number)
            if not section.has_code and not section.explained:
                bad.append((section.location, "ก", f"{section.number} ไม่มีข้อความอธิบาย"))
            if not section.summarized:
                bad.append((section.location, "ง", f"{section.number} ขาดบรรทัด **สรุป ของหัวข้อนี้"))
            if chapter is None and re.search(r"ขั้น(?:ที่)?\s*\d+", section.title) and not section.cited:
                bad.append((section.location, "จ", f"{section.title} ไม่อ้างเลขบทที่ใช้"))
    if not numbers:
        bad.append((path.name, "ก", "ไม่พบหัวข้อที่มีเลข N.M"))
    for label in REQUIRED:
        matches = [s for s in sections if label in s.title or
                   (label == "โจทย์ท้ายบท" and "ลองทำต่อ" in s.title)]
        if not matches:
            bad.append((path.name, "ค", f"ขาดหัวข้อ {label}"))
        elif label == "บันทึกตัวเลข" and not any(s.recorded for s in matches):
            bad.append((matches[0].location, "ค", "ไม่พบเซลล์เขียนผลตัวเลขเป็น JSON ในหัวข้อนี้"))
    return numbers


def has_map_table(lines):
    # Stop at the next heading so a reference table later in the part cannot count.
    block = []
    for _, line in lines:
        if line.startswith("#"):
            break
        block.append(line)
    for i in range(1, len(block) - 1):
        if not (block[i-1].startswith("|") and "หัวข้อ" in block[i-1]
                and re.fullmatch(r"\|(?:\s*:?-+:?\s*\|){2,}", block[i])):
            continue
        for row in block[i+1:]:
            if not row.startswith("|"):
                break
            if NUMBER.search(row):
                return True
    return False


def check_part(path, expected, bad):
    if not path.exists():
        bad.append((path.name, "ฉ", "ไม่พบ README part"))
        return
    lines = list(markdown_lines(path.read_text(encoding="utf-8")))
    headings = [(n, m[1]) for n, line in lines if line.startswith("### ")
                and (m := NUMBER.match(line[4:].strip()))]
    if [number for _, number in headings] != expected:
        mismatch = next((i for i, ((_, a), b) in enumerate(zip(headings, expected)) if a != b),
                        min(len(headings), len(expected)))
        line = headings[mismatch][0] if mismatch < len(headings) else (lines[-1][0] if lines else 1)
        bad.append((f"{path.name}:{line}", "ฉ", "ลำดับ README " + ", ".join(n for _, n in headings)
                    + " · โน้ตบุ๊ก " + ", ".join(expected)))

    start = next((i for i, (_, line) in enumerate(lines) if re.match(r"^(?:#+\s+|\*\*)?แผนที่ของบท", line)), None)
    if start is not None and has_map_table(lines[start + 1:]):
        return
    bad.append((f"{path.name}:{lines[start][0] if start is not None else 1}", "ฉ",
                "ไม่พบตารางแผนที่ของบทที่มีหัวตารางและแถวหัวข้อ"))


def main():
    bad = []
    passed = []
    units = [(f"ch{n:02d}", f"{n:02d}") for n in range(1, 18)]
    units += [(f"app{n}", f"app{n}") for n in range(1, 9)]
    files_by_unit = {unit: sorted((ROOT / "notebooks").glob(prefix + "_*.ipynb")) for unit, prefix in units}
    first_chapter = {}
    for chapter in range(1, 18):
        files = files_by_unit[f"ch{chapter:02d}"]
        if len(files) == 1:
            for cell in json.loads(files[0].read_text(encoding="utf-8"))["cells"]:
                if cell["cell_type"] == "markdown":
                    for _, line in markdown_lines("".join(cell["source"])):
                        for name in markdown_names(line):
                            first_chapter.setdefault(name, chapter)
    for unit, prefix in units:
        before = len(bad)
        files = files_by_unit[unit]
        if len(files) != 1:
            bad.append((unit, "ไฟล์", f"ต้องมีโน้ตบุ๊กหนึ่งเล่ม พบ {len(files)}"))
            continue
        numbers = check_notebook(files[0], int(prefix) if prefix.isdigit() else None, first_chapter, bad)
        check_part(ROOT / "readme_parts" / f"{unit}.md", numbers, bad)
        if len(bad) == before:
            passed.append(unit)
    print(f"ผ่าน {len(passed)}/{len(units)} เล่ม · {', '.join(passed) or '—'}")
    print(f"ไม่ผ่าน {len(bad)} รายการ")
    if bad:
        print("| ตำแหน่ง (เซลล์:บรรทัด) | ข้อ | หลักฐาน |\n|---|---|---|")
        for location, rule, detail in bad:
            print(f"| {location} | {rule} | {detail} |")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
