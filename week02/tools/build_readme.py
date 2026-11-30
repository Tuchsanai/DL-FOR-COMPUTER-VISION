#!/usr/bin/env python3
"""รวม readme_parts/*.md เป็น README.md และเติมตัวเลขจากผลรันจริงใน results/*.json

  python tools/build_readme.py            (รันจากโฟลเดอร์ week02)

ตัวเลขผลการทดลองใน readme_parts เขียนเป็น {{ch10.psnr_median_sp}} หรือ {{ch10.psnr_median_sp:.2f}}
สคริปต์นี้แทนด้วยค่าจาก results/ch10.json ของการรันล่าสุด จึงไม่มีตัวเลขที่พิมพ์ด้วยมือ
ถ้าอ้าง key ที่ไม่มีอยู่จริง สคริปต์หยุดและรายงานทุกจุด
"""
import glob, io, json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORDER = (["00_intro"] + ["partA"] + ["ch%02d" % i for i in (1, 2, 3)] + ["partB"] + ["ch%02d" % i for i in range(4, 9)]
         + ["partC"] + ["ch%02d" % i for i in range(9, 14)] + ["partD"] + ["ch%02d" % i for i in range(14, 18)]
         + ["partE"] + ["app%d" % i for i in range(1, 9)] + ["hw_intro", "homework", "99_closing"])
PH = re.compile(r"\{\{\s*([a-z0-9]+)\.([A-Za-z0-9_]+)\s*(?::([^}]+?))?\s*\}\}")


def main():
    for st in (sys.stdout, sys.stderr):
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8", errors="replace")
    res = {os.path.splitext(os.path.basename(p))[0]: json.load(io.open(p, encoding="utf-8"))
           for p in glob.glob(os.path.join(ROOT, "results", "*.json"))}
    manifest_p = os.path.join(ROOT, "slides", "deck_manifest.json")
    if os.path.exists(manifest_p):
        man = json.load(io.open(manifest_p, encoding="utf-8"))
        dk = {"total_slides": man.get("total_slides", 0)}
        for d in man.get("decks", []):
            did = d["id"]
            dk["d%s_count" % did] = d["count"]
            dk["d%s_file" % did] = d["out"]
            for pre, info in d.get("units", {}).items():
                dk["%s_start" % pre] = info["start"]
                dk["%s_slides" % pre] = info["slides"]
                dk["%s_link" % pre] = "[ชุด %s · หน้า %d](%s#%d)" % (did, info["start"], d["out"], info["start"])
            if "hw_start" in d:
                dk["hw_start"] = d["hw_start"]
                dk["hw_link"] = "[ชุด %s · หน้า %d](%s#%d)" % (did, d["hw_start"], d["out"], d["hw_start"])
        res["deck"] = dk
    errors, used = [], 0

    def fill(m):
        nonlocal used
        pre, key, fmt = m.group(1), m.group(2), m.group(3)
        if pre not in res or key not in res[pre]:
            errors.append("%s.%s" % (pre, key))
            return m.group(0)
        v = res[pre][key]
        used += 1
        if fmt:
            try:
                return format(int(v) if fmt.endswith("d") else float(v), fmt)
            except (ValueError, TypeError):
                errors.append("%s.%s รูปแบบ %s ใช้กับค่า %r ไม่ได้" % (pre, key, fmt, v))
                return m.group(0)
        if isinstance(v, float):
            return ("%.4f" % v).rstrip("0").rstrip(".")
        return str(v)

    out, missing = [], []
    for name in ORDER:
        p = os.path.join(ROOT, "readme_parts", name + ".md")
        if not os.path.exists(p):
            missing.append(name)
            continue
        out.append(PH.sub(fill, io.open(p, encoding="utf-8").read().strip()))
    text = "\n\n---\n\n".join(out) + "\n"

    def to_jpg(m):          # tools/compact.py แปลงภาพผลเป็น .jpg แล้ว
        p = m.group(1)
        return p[:-4] + ".jpg" if os.path.exists(os.path.join(ROOT, p[:-4] + ".jpg")) else p
    text = re.sub(r"(images/results/[A-Za-z0-9_\-]+\.png)", to_jpg, text)
    for img in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text):
        if not img.startswith("http") and not os.path.exists(os.path.join(ROOT, img)):
            errors.append("ไม่พบภาพ " + img)
    for link in re.findall(r"(?<!!)\[[^\]]*\]\(((?:notebooks|exercises|solutions)/[^)#]+|week02_[^)#]+\.html)\)", text):
        if not os.path.exists(os.path.join(ROOT, link)):
            errors.append("ไม่พบไฟล์ " + link)
    if missing:
        print("ยังไม่มีส่วน:", ", ".join(missing))
    if errors:
        print("ข้อผิดพลาด %d จุด:" % len(errors))
        for e in sorted(set(errors)):
            print("  -", e)
        return 1
    io.open(os.path.join(ROOT, "README.md"), "w", encoding="utf-8", newline="\n").write(text)
    print("README.md: %d บรรทัด · เติมตัวเลข %d จุด · %d ส่วน" % (text.count("\n"), used, len(out)))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
