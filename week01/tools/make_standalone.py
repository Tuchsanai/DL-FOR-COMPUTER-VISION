#!/usr/bin/env python3
"""สร้างสไลด์ไฟล์เดียวที่เปิดได้ทุกที่โดยไม่ต้องมีโฟลเดอร์ images/ หรืออินเทอร์เน็ต และส่งออกเป็น PDF

  python tools/make_standalone.py            # ได้ week01_Slides_standalone.html และ week01_Slides.pdf

- ภาพทุกภาพใน images/ ถูกย่อ (กว้างไม่เกิน 1600 px) แล้วฝังเป็น data URI
- ฟอนต์ IBM Plex Sans Thai / JetBrains Mono ดาวน์โหลดจาก Google Fonts ครั้งแรกแล้วเก็บไว้ที่ tools/.fontcache แล้วฝังในไฟล์
- PDF: เรนเดอร์ทุกหน้าใน Chrome (playwright) ขนาด 1600×900 แล้วรวมเป็น PDF หน้าละสไลด์
ต้องมี: pip install playwright pillow และ Google Chrome
"""
import base64, io, os, re, sys, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "week01_Slides.html")
OUT = os.path.join(ROOT, "week01_Slides_standalone.html")
PDF = os.path.join(ROOT, "week01_Slides.pdf")
CACHE = os.path.join(ROOT, "tools", ".fontcache")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"


def fetch(url):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, re.sub(r"[^A-Za-z0-9._-]", "_", url)[-150:])
    if not os.path.exists(f):
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r:
            open(f, "wb").write(r.read())
    return open(f, "rb").read()


def img_uri(rel, cache={}):
    if rel not in cache:
        from PIL import Image
        im = Image.open(os.path.join(ROOT, rel))
        if im.width > 1600:
            im = im.resize((1600, round(im.height * 1600 / im.width)), Image.LANCZOS)
        buf = io.BytesIO()
        if rel.lower().endswith(".png"):
            im.save(buf, "PNG", optimize=True); mime = "image/png"
        else:
            im.convert("RGB").save(buf, "JPEG", quality=82, optimize=True, progressive=True); mime = "image/jpeg"
        cache[rel] = "data:%s;base64,%s" % (mime, base64.b64encode(buf.getvalue()).decode())
    return cache[rel]


def inline_fonts(html):
    m = re.search(r'<link[^>]+href="(https://fonts\.googleapis\.com/css2[^"]+)"[^>]*>', html)
    if not m:
        return html
    css = fetch(m.group(1).replace("&amp;", "&")).decode("utf-8")
    css = re.sub(r"url\((https://fonts\.gstatic\.com/[^)]+)\)",
                 lambda u: "url(data:font/woff2;base64,%s)" % base64.b64encode(fetch(u.group(1))).decode(), css)
    html = html.replace(m.group(0), "<style>%s</style>" % css)
    return re.sub(r'<link[^>]+href="https://fonts\.(googleapis|gstatic)\.com"[^>]*>', "", html)


def standalone():
    html = open(SRC, encoding="utf-8").read()
    html = inline_fonts(html)
    html = re.sub(r'(src=")(images/[^"]+)(")', lambda m: m.group(1) + img_uri(m.group(2)) + m.group(3), html)
    html = re.sub(r"url\((images/[^)]+)\)", lambda m: "url(%s)" % img_uri(m.group(1)), html)
    # ลิงก์ README.md แบบ relative จะใช้ไม่ได้เมื่อแยกไฟล์ไปเปิดที่อื่น ชี้ไปที่ GitHub แทน
    html = html.replace('href="README.md"', 'href="https://github.com/Tuchsanai/DL-FOR-COMPUTER-VISION/tree/main/week01"')
    left = re.findall(r'(?:src="|url\()(?!data:)([^")]+\.(?:jpg|png))', html)
    assert not left, "ยังมีภาพที่ไม่ได้ฝัง: %s" % left[:5]
    open(OUT, "w", encoding="utf-8", newline="\n").write(html)
    print("wrote %s · %.1f MB" % (os.path.basename(OUT), os.path.getsize(OUT) / 1e6))


def pdf():
    from playwright.sync_api import sync_playwright
    from PIL import Image
    pages = []
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome")
        pg = b.new_page(viewport={"width": 1600, "height": 900}, device_scale_factor=1)
        pg.goto("file:///" + OUT.replace("\\", "/"))
        pg.add_style_tag(content="*{animation:none!important;transition:none!important}")
        pg.wait_for_function("document.documentElement.dataset.fitted==='1'")
        pg.evaluate("document.fonts.ready")
        pg.wait_for_timeout(1500)
        n = pg.evaluate("document.querySelectorAll('.slide').length")
        for k in range(1, n + 1):
            pg.evaluate("location.hash='#%d'" % k)
            pg.wait_for_timeout(150)
            pages.append(Image.open(io.BytesIO(pg.screenshot(type="png"))).convert("RGB"))
        b.close()
    pages[0].save(PDF, "PDF", save_all=True, append_images=pages[1:], resolution=150, quality=85)
    print("wrote %s · %d pages · %.1f MB" % (os.path.basename(PDF), len(pages), os.path.getsize(PDF) / 1e6))


if __name__ == "__main__":
    for st in (sys.stdout, sys.stderr):
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8", errors="replace")
    standalone()
    pdf()
