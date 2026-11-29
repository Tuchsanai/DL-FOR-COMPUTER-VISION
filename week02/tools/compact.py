#!/usr/bin/env python3
"""ลดขนาดไฟล์ของบทก่อนเก็บเข้ารีโป

  python tools/compact.py            (รันจากโฟลเดอร์ week02)

1. notebook: ภาพ PNG ที่ฝังอยู่ในผลลัพธ์ของ cell ถูกแปลงเป็น JPEG (ไฟล์ละหลาย MB เหลือไม่กี่ร้อย KB)
2. images/results/*.png: แปลงเป็น .jpg คุณภาพ 88 แล้วลบ .png (README และสไลด์อ้าง .jpg)
   เมื่อผู้เรียนรัน notebook เอง จะได้ไฟล์ .png ชุดใหม่ ซึ่งถูก .gitignore ไว้
ภาพที่เป็นกราฟเส้นหรือตารางตัวเลขยังอ่านได้คมที่คุณภาพนี้ (ตรวจด้วยตาแล้ว)
"""
import base64, glob, io, json, os, sys
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def to_rgb(im):
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, "white")
        bg.paste(im, mask=im.split()[3])
        return bg
    return im.convert("RGB")


def notebook(path, quality=82):
    nb = json.load(io.open(path, encoding="utf-8"))
    changed = False
    for c in nb["cells"]:
        for o in c.get("outputs", []):
            d = o.get("data", {})
            if "image/png" in d:
                src = d["image/png"]
                raw = base64.b64decode(src if isinstance(src, str) else "".join(src))
                buf = io.BytesIO()
                to_rgb(Image.open(io.BytesIO(raw))).save(buf, "JPEG", quality=quality, optimize=True)
                if buf.tell() < len(raw):
                    del d["image/png"]
                    d["image/jpeg"] = base64.b64encode(buf.getvalue()).decode("ascii")
                    changed = True
    if changed:
        io.open(path, "w", encoding="utf-8", newline="\n").write(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
    return changed


def main():
    before = after = 0
    nbs = [p for d in ("notebooks", "exercises", "solutions") for p in sorted(glob.glob(os.path.join(ROOT, d, "*.ipynb")))]
    for p in nbs:
        before += os.path.getsize(p)
        notebook(p)
        after += os.path.getsize(p)
    print("notebook %d ไฟล์: %.1f MB -> %.1f MB" % (len(nbs), before / 1e6, after / 1e6))
    before = after = 0
    pngs = sorted(glob.glob(os.path.join(ROOT, "images", "results", "*.png")))
    for p in pngs:
        before += os.path.getsize(p)
        out = p[:-4] + ".jpg"
        to_rgb(Image.open(p)).save(out, "JPEG", quality=88, optimize=True)
        after += os.path.getsize(out)
        os.remove(p)
    print("ภาพผล %d ไฟล์: %.1f MB -> %.1f MB" % (len(pngs), before / 1e6, after / 1e6))


if __name__ == "__main__":
    for st in (sys.stdout, sys.stderr):
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8", errors="replace")
    main()
