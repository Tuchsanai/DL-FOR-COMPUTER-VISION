#!/usr/bin/env python3
"""ตรวจว่า "ทฤษฎีมาก่อนโค้ด": ฟังก์ชัน OpenCV ทุกตัวที่ notebook ใช้ ต้องถูกสอนในบทเดียวกันหรือบทก่อนหน้า

  python tools/check_theory.py            (รันจากโฟลเดอร์ week02)

กติกา
- บทที่ N: ฟังก์ชัน cv2.* ที่โค้ดของ notebook บทนั้นใช้ ต้องอยู่ในเนื้อหาของบท 1..N (readme_parts/chXX.md)
- แอปพลิเคชันและการบ้าน: ทุกฟังก์ชันต้องอยู่ในเนื้อหาของบท 1..17
- ทุกบทต้องมีหัวข้อ N.1 แนวคิด ถึง N.6 โจทย์ท้ายบท และหัวข้อ N.1 ต้องยาวพอ (ไม่ใช่แค่ 2-3 บรรทัด)
- ใน notebook ของบท: ก่อน code cell แรกที่เรียกฟังก์ชันใหม่ ต้องมี markdown cell ที่เอ่ยชื่อฟังก์ชันหรืออธิบายมาก่อน
ผลลัพธ์: ตารางรายการที่ไม่ผ่าน และ exit code 1 ถ้ามี
"""
import glob, io, json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALL = re.compile(r"\bcv2\.([A-Za-z_][A-Za-z0-9_]*)\s*\(")
NAME = re.compile(r"cv2\.([A-Za-z_][A-Za-z0-9_]*)|`([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(|`)")


def names(text):
    """ชื่อฟังก์ชันที่เนื้อหาเอ่ยถึง: cv2.xxx หรือชื่อในเครื่องหมาย `xxx` / `xxx(...)`"""
    return {a or b for a, b in NAME.findall(text)}
IGNORE = {"imread", "imwrite", "cvtColor"} - {"imread", "imwrite", "cvtColor"}   # ไม่ยกเว้นฟังก์ชันใด
MIN_THEORY_CHARS = 900


def nb_cells(path):
    return json.load(io.open(path, encoding="utf-8"))["cells"]


def src(c):
    s = c["source"]
    return "".join(s) if isinstance(s, list) else s


def calls_in(path):
    out = []
    for c in nb_cells(path):
        if c["cell_type"] == "code":
            for m in CALL.finditer(src(c)):
                if m.group(1) not in out:
                    out.append(m.group(1))
    return out


def section(text, n, k):
    m = re.search(r"^### %s\.%d .*?$(.*?)(?=^### |^## |\Z)" % (re.escape(str(n)), k), text, re.S | re.M)
    return m.group(1) if m else None


def main():
    for st in (sys.stdout, sys.stderr):
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8", errors="replace")
    bad = []
    taught = set()          # ชื่อที่ถูกเอ่ยในเนื้อหาของบทที่ผ่านมา
    for n in range(1, 18):
        part = os.path.join(ROOT, "readme_parts", "ch%02d.md" % n)
        nbs = glob.glob(os.path.join(ROOT, "notebooks", "%02d_*.ipynb" % n))
        if not os.path.exists(part) or not nbs:
            bad.append(("บท %d" % n, "ไม่พบไฟล์", part if not os.path.exists(part) else "notebook"))
            continue
        text = io.open(part, encoding="utf-8").read()
        for k, name in ((1, "แนวคิด"), (2, "ฟังก์ชันของ OpenCV"), (3, "โค้ดตัวอย่าง"), (4, "ผลการทดลอง"), (5, "ข้อผิดพลาดที่พบบ่อย"), (6, "โจทย์ท้ายบท")):
            if section(text, n, k) is None:
                bad.append(("บท %d" % n, "ไม่มีหัวข้อ", "%d.%d %s" % (n, k, name)))
        th = section(text, n, 1) or ""
        if len(th.strip()) < MIN_THEORY_CHARS:
            bad.append(("บท %d" % n, "ทฤษฎีสั้นเกิน", "%d.1 มี %d ตัวอักษร (ขั้นต่ำ %d)" % (n, len(th.strip()), MIN_THEORY_CHARS)))
        theory_pos = text.find("### %d.1" % n)
        code_pos = text.find("### %d.3" % n)
        if 0 <= code_pos < theory_pos:
            bad.append(("บท %d" % n, "ลำดับผิด", "โค้ดตัวอย่างมาก่อนแนวคิด"))
        prev = set(taught)
        taught |= names(text)
        for f in calls_in(nbs[0]):
            if f not in taught:
                bad.append(("บท %d" % n, "ใช้โดยไม่ได้สอน", "cv2.%s (ไม่อยู่ในเนื้อหาบท 1-%d)" % (f, n)))
        # ใน notebook: markdown ที่เอ่ยชื่อฟังก์ชันต้องมาก่อน code cell แรกที่ใช้
        seen_md = set(prev)     # ของบทก่อนหน้า
        for c in nb_cells(nbs[0]):
            s = src(c)
            if c["cell_type"] == "markdown":
                seen_md |= names(s)
            else:
                for m in CALL.finditer(s):
                    if m.group(1) not in seen_md:
                        bad.append(("บท %d" % n, "notebook: โค้ดมาก่อนคำอธิบาย", "cv2.%s" % m.group(1)))
                        seen_md.add(m.group(1))
    later = sorted(glob.glob(os.path.join(ROOT, "notebooks", "app*.ipynb"))) + sorted(glob.glob(os.path.join(ROOT, "exercises", "*.ipynb"))) \
        + sorted(glob.glob(os.path.join(ROOT, "solutions", "*.ipynb")))
    for p in later:
        for f in calls_in(p):
            if f not in taught:
                bad.append((os.path.basename(p), "ใช้โดยไม่ได้สอน", "cv2.%s (ไม่อยู่ในเนื้อหาบท 1-17)" % f))
    for k in range(1, 9):
        part = os.path.join(ROOT, "readme_parts", "app%d.md" % k)
        if os.path.exists(part):
            t = io.open(part, encoding="utf-8").read()
            pipe = re.search(r"^### A%d\.1 .*?$(.*?)(?=^### )" % k, t, re.S | re.M)
            if not pipe or not re.search(r"บท(ที่)?\s*\d+", pipe.group(1)):
                bad.append(("แอป %d" % k, "Pipeline ไม่อ้างบท", "ทุกขั้นต้องบอกว่าใช้เทคนิคจากบทไหน"))
        else:
            bad.append(("แอป %d" % k, "ไม่พบไฟล์", part))
    print("ตรวจทฤษฎีมาก่อนโค้ด: %d รายการที่ไม่ผ่าน" % len(bad))
    for a, b, c in bad:
        print("| %s | %s | %s |" % (a, b, c))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
