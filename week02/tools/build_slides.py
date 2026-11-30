#!/usr/bin/env python3
"""สร้างสไลด์ Week 02 แบบแยก 3 ชุด (1 สไลด์ HTML = 1 กลุ่ม · ไม่เกิน 95 หน้าต่อชุด)

  cd week02 && python tools/build_slides.py

3 ชุดสไลด์ที่สร้าง (อ้างอิงเนื้อหาครบจาก notebooks/ ทั้ง 25 ไฟล์):
1. week02_Part1_Foundations_Slides.html       — ภาค A–B (บทที่ 1–8): พื้นฐานภาพ พิกเซล สี Histogram เรขาคณิต การวาด และ Mask
2. week02_Part2_Filters_Advanced_Slides.html  — ภาค C–D (บทที่ 9–17): Thresholding, Convolution, Edges, Morphology, Contours, Hough, Segmentation, Features, Video
3. week02_Part3_Applications_Slides.html      — ภาค E (แอป 1–8) + การบ้าน 6 ข้อ + ตารางเลือกเทคนิค + ข้อจำกัด Classical CV

พร้อมเขียน slides/deck_manifest.json เพื่อให้ tools/build_readme.py ดึงจำนวนหน้าและลิงก์หน้าเริ่มของแต่ละบทไปเติมใน README.md อัตโนมัติ
"""
import glob, html, io, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slides_engine as E
from slides_engine import CTX, add, note, fig, explain, versus, tbl, code, table, md

S = E.slide
ROOT = E.ROOT
WIDE = 1.9
MAX_SLIDES_PER_DECK = 98
TARGET_SLIDES_PER_DECK = 95

E.CSS += """
body[data-part="1"] { --accent:#1d4e89; --tint:#eaf2fc; --on-dark:#9ac5fc; }
body[data-part="2"] { --accent:#583a90; --tint:#f0ebfa; --on-dark:#c9b0fa; }
body[data-part="3"] { --accent:#854311; --tint:#fff0e1; --on-dark:#ffc592; }

body[data-part] .kicker { color:var(--accent); }
body[data-part] #bar { background:var(--on-dark); }
.deck-switcher { display:flex; flex-wrap:wrap; gap:.45rem; font-size:.92rem; align-items:center; }
.cover .deck-switcher { margin-top:1.4rem; }
.divider .deck-switcher { margin-top:1.2rem; }
.deck-switcher a, .notebook-link {
  display:inline-flex; align-items:center; gap:.3em;
  padding:.32em .7em; border:1px solid currentColor; border-radius:.5rem;
  color:var(--accent); background:var(--tint); font-weight:600; text-decoration:none;
}
.cover .deck-switcher a, .divider .deck-switcher a {
  color:var(--on-dark); background:rgba(11,20,36,.72); border-color:rgba(255,255,255,.3);
}
.cover .deck-switcher a[aria-current="page"], .divider .deck-switcher a[aria-current="page"],
.deck-switcher a[aria-current="page"] {
  color:#fff; background:var(--accent); border-color:var(--accent); text-decoration:underline;
}
#ov .deck-switcher {
  position:sticky; top:0; z-index:2; padding:.65rem .8rem; margin:-12px -12px 14px;
  background:#0b1424; border-bottom:1px solid rgba(255,255,255,.14);
}
#ov .deck-switcher a { color:var(--on-dark); background:rgba(255,255,255,.08); border-color:rgba(255,255,255,.24); }
#ov .deck-switcher a[aria-current="page"] { color:#fff; background:var(--accent); border-color:var(--accent); }
#ov .th {
  appearance:none; text-align:left; font:inherit; width:100%; border:none;
  color:#e6eefb; background:#16233a; cursor:pointer;
}
#ov .th:hover, #ov .th:focus-visible { background:#23385b; color:#fff; }
#ov .th.cur { background:var(--accent); color:#fff; }
#ov .th:hover span, #ov .th:focus-visible span, #ov .th.cur span { color:inherit; }
.fig img:focus-visible { outline:3px solid var(--accent); outline-offset:4px; }
.deck-switcher a:focus-visible, .notebook-link:focus-visible, #ov .th:focus-visible {
  outline:3px solid currentColor; outline-offset:3px;
}
.kicker-row { display:flex; align-items:center; gap:.75rem; }
.kicker-row .kicker { flex:1; min-width:0; }
.notebook-link { flex:none; font-size:15px; }
body[data-part] .body > pre.code { padding-top:2.55rem; }
body[data-part] .body > pre.code .t { display:block; white-space:pre; overflow-x:auto; }
.table-scroll { max-width:100%; overflow-x:auto; }
.table-scroll table { width:100%; }
.table-scroll :is(th,td) { overflow-wrap:anywhere; }
.table-scroll th { white-space:nowrap; overflow-wrap:normal; }
.technique-table td:nth-child(3) { overflow-wrap:normal; }
.wsteps { display:grid; grid-template-columns:repeat(var(--cols,3),minmax(0,1fr)); gap:0 1.4em; align-items:start; }
.wsteps .stp { border-top:2px solid var(--line); padding:.45em 0 0; line-height:1.4; }
body[data-part] .slide.mid .body.scroll, body[data-part] .body.scroll .ex .side { justify-content:flex-start; }
body[data-part] .body.scroll .fitbox { overflow:auto; }
@media print { .deck-switcher, .notebook-link { display:none!important; } }
"""

RES = {os.path.basename(p)[:-5]: json.load(io.open(p, encoding="utf-8"))
       for p in glob.glob(os.path.join(ROOT, "results", "*.json"))}
PH = re.compile(r"\{\{\s*([a-z0-9]+)\.([A-Za-z0-9_]+)\s*(?::([^}]+?))?\s*\}\}")

DECKS = [
    {
        "id": "1",
        "out": "week02_Part1_Foundations_Slides.html",
        "short": "ชุดที่ 1 · บท 1–8",
        "title": "Week 02 (ชุดที่ 1) · พื้นฐานภาพ พิกเซล สี เรขาคณิต และ Mask",
        "cover_title": "OpenCV ชุดที่ 1: พื้นฐานภาพ พิกเซล สี และ Mask",
        "cover_sub": "ภาค A–B (บทที่ 1–8) · จากอาร์เรย์ตัวเลข สู่การแปลงสี Histogram เรขาคณิต และการคัดแยกด้วย Mask",
        "cover_img": "images/slides/deck1-cover.jpg",
        "parts": [
            ("A", "ภาพคืออะไร", [1, 2, 3], "s01-partA.jpg",
             "ภาพคือ array ของตัวเลข การนำภาพเข้าและออกจากโปรแกรม และการแก้ค่าพิกเซลโดยตรง"),
            ("B", "สี รูปทรง และการจัดวาง", [4, 5, 6, 7, 8], "s02-partB.jpg",
             "เปลี่ยนวิธีแทนสี ดูการกระจายของความสว่าง ย้ายและบิดตำแหน่งพิกเซล วาดผลลัพธ์ และเลือกบางส่วนด้วย mask"),
        ],
        "apps": [],
        "next": ("week02_Part2_Filters_Advanced_Slides.html", "ไปชุดที่ 2 · ฟิลเตอร์และเทคนิคขั้นสูง (บทที่ 9–17)"),
    },
    {
        "id": "2",
        "out": "week02_Part2_Filters_Advanced_Slides.html",
        "short": "ชุดที่ 2 · บท 9–17",
        "title": "Week 02 (ชุดที่ 2) · ฟิลเตอร์ โครงสร้างภาพ และเทคนิคขั้นสูง",
        "cover_title": "OpenCV ชุดที่ 2: ฟิลเตอร์ โครงสร้างภาพ และเทคนิคขั้นสูง",
        "cover_sub": "ภาค C–D (บทที่ 9–17) · Thresholding, Convolution, Edges, Morphology, Contours, Hough, Segmentation, Features และวิดีโอ",
        "cover_img": "images/slides/deck2-cover.jpg",
        "parts": [
            ("C", "ฟิลเตอร์และโครงสร้างของภาพ", [9, 10, 11, 12, 13], "s03-partC.jpg",
             "threshold → convolution → ขอบ → morphology → contour ซึ่งเป็นแกนของแอปพลิเคชันเกือบทุกตัว"),
            ("D", "เทคนิคขั้นสูง", [14, 15, 16, 17], "s04-partD.jpg",
             "หาเส้นและวงกลม แยกวัตถุที่ติดกัน จับคู่จุดระหว่างสองภาพ และขยายจากภาพนิ่งไปเป็นวิดีโอ"),
        ],
        "apps": [],
        "next": ("week02_Part3_Applications_Slides.html", "ไปชุดที่ 3 · แอปพลิเคชันจริง 1–8 และการบ้าน 6 ข้อ"),
    },
    {
        "id": "3",
        "out": "week02_Part3_Applications_Slides.html",
        "short": "ชุดที่ 3 · แอป 1–8",
        "title": "Week 02 (ชุดที่ 3) · แอปพลิเคชันจริง การบ้าน และข้อจำกัด Classical CV",
        "cover_title": "OpenCV ชุดที่ 3: แอปพลิเคชันจริง การบ้าน และสรุปบท",
        "cover_sub": "ภาค E (แอปพลิเคชัน 1–8) + การบ้าน 6 ข้อ · ต่อเทคนิคบทที่ 1–17 เป็น Pipeline และวิเคราะห์กรณีที่วิธีคลาสสิกล้มเหลว",
        "cover_img": "images/slides/deck3-cover.jpg",
        "parts": [],
        "apps": list(range(1, 9)),
        "next": None,
    },
]


def fill(text):
    """เติม {{prefix.key[:fmt]}} จาก results/*.json · key ที่ไม่มีอยู่จริงทำให้การสร้างหยุด"""
    def rep(m):
        pre, key, fmt = m.group(1), m.group(2), m.group(3)
        if pre not in RES or key not in RES[pre]:
            raise SystemExit("สไลด์อ้างตัวเลขที่ไม่มีใน results: %s.%s" % (pre, key))
        v = RES[pre][key]
        if fmt:
            return format(int(v) if fmt.endswith("d") else float(v), fmt)
        return ("%.4f" % v).rstrip("0").rstrip(".") if isinstance(v, float) else str(v)
    return PH.sub(rep, text)


def deep(x):
    if isinstance(x, str):
        return fill(x)
    if isinstance(x, list):
        return [deep(i) for i in x]
    if isinstance(x, dict):
        return {k: deep(v) for k, v in x.items()}
    return x


def img_path(prefix, name):
    for folder in ("results", "slides"):
        for ext in (".jpg", ".png"):
            path = f"images/{folder}/{name}{ext}"
            if os.path.isfile(os.path.join(ROOT, path)):
                return path
    raise SystemExit("สไลด์ของ %s อ้างภาพที่ไม่มี: %s" % (prefix, name))


def recolor(src):
    return re.sub(r"\\textcolor\{([a-z]+)\}", lambda m: r"\textcolor{%s}" % E.PALETTE.get(m.group(1), m.group(1)), src)


def render(prefix, s, index=None):
    where = f"slides/{prefix}.json"
    if index is not None:
        where += f" · สไลด์ {index}"
    t, title = s.get("type"), s.get("title", "")
    post = note(s["post"]) if s.get("post") else ""
    if t == "explain":
        if not isinstance(s.get("steps"), list) or not 3 <= len(s["steps"]) <= 4:
            raise SystemExit(f"{where}: explain ต้องมี 3–4 ขั้น")
        src = img_path(where, s["img"])
        w, h = E.img_size(src)
        if w / h >= WIDE:
            steps = "".join('<div class="stp"><span class="n">%d</span><span>%s</span></div>' % (k + 1, md(x)) for k, x in enumerate(s["steps"]))
            body = '<div class="fig" style="--figmin:280px">%s</div><div class="wsteps" style="--cols:%d">%s</div>%s' % (
                E.img_tag({"src": src, "alt": E.plain(title)}), min(4, len(s["steps"])), steps, post)
            return S(title, body, maxfs=1.18)
        return explain(title, src, s["steps"], post)
    if t == "fig":
        return fig(title, img_path(where, s["img"]), s.get("cap", ""))
    if t == "equation":
        tex = s.get("tex")
        if (not isinstance(tex, list) or not 1 <= len(tex) <= 2
                or not all(isinstance(x, str) and x.strip() for x in tex)
                or sum(len(x.splitlines()) for x in tex) > 2):
            raise SystemExit(f"{where}: equation ต้องมีสมการ 1–2 บรรทัด")
        srcs = [recolor(x) for x in tex]
        return E.equation(title, srcs if len(srcs) > 1 else srcs[0], [tuple(p) for p in s.get("parts", [])], lead=s.get("lead", ""), post=post)
    if t == "code":
        lines = s["code"].splitlines() if isinstance(s.get("code"), str) else []
        if not 1 <= len(lines) <= 20 or any(len(line) > 88 for line in lines):
            raise SystemExit(f"{where}: code ต้องอยู่ใน 20 บรรทัด บรรทัดละไม่เกิน 88 ตัวอักษร")
        if not s.get("copy_code", "").strip():
            raise SystemExit(f"{where}: ไม่พบ copy_code")
        return code(title, s["code"], "python",
                    post=note(s["post"], label="ผลที่ได้") if s.get("post") else "",
                    copy_text=s.get("copy_code", ""))
    if t == "versus":
        lab = lambda d: (md(d[0]),) + tuple(d[1:])
        return S(title, versus(s.get("call", ""), lab(s["bad"]), lab(s["good"])) + post, cls="mid")
    if t == "table":
        slide = tbl(title, {"t": "table", "head": s["head"], "rows": s["rows"]}, post=post)
        if prefix == "hw" and index == 1:
            # Leave room between the homework note and the navigation controls.
            slide["maxfs"] = 1.30
        return slide
    raise SystemExit(f"{where}: ไม่รู้จักชนิดสไลด์ {t!r}")


def deck_switcher(active_id):
    links = []
    for d in DECKS:
        cur = ' aria-current="page"' if d["id"] == active_id else ""
        links.append('<a href="%s#1"%s>%s</a>' % (d["out"], cur, html.escape(d["short"])))
    links.append('<a href="README.md">README.md</a>')
    return '<nav class="deck-switcher" aria-label="สลับชุดสไลด์ Week 02">%s</nav>' % "".join(links)


def notebook_map():
    m = {}
    for p in glob.glob(os.path.join(ROOT, "notebooks", "*.ipynb")):
        base = os.path.basename(p)
        mm = re.match(r"^(\d\d)_", base)
        if mm:
            m["ch" + mm.group(1)] = ("notebooks/" + base, "Notebook " + mm.group(1))
        ma = re.match(r"^(app\d+)_", base)
        if ma:
            m[ma.group(1)] = ("notebooks/" + base, "Notebook " + ma.group(1).upper())
    return m


def heading(prefix_text):
    for s in E.SECS:
        if s["text"].startswith(prefix_text):
            return s["text"]
    raise KeyError(prefix_text)


def unit(prefix, nb_info=None):
    p = os.path.join(ROOT, "slides", prefix + ".json")
    if not os.path.exists(p):
        raise SystemExit("ไม่พบโครงสไลด์ " + p)
    start_page = len(E.SL) + 1
    with open(p, encoding="utf-8") as source:
        slides = json.load(source)
    if not isinstance(slides, list):
        raise SystemExit(f"{p} · สไลด์ 1: ต้องใช้รายการสไลด์")
    if not 6 <= len(slides) <= 11:
        raise SystemExit(f"{p} · สไลด์ {min(len(slides) + 1, 12)}: หน่วยต้องมี 6–11 หน้า (พบ {len(slides)})")
    for index, s in enumerate(slides, 1):
        content = {k: v for k, v in s.items() if k not in ("src", "nb")}
        sl = render(prefix, deep(content), index)
        if prefix == "hw" and "nb" in s:
            key = s["nb"]
            if not re.fullmatch(r"hw[1-6]", key):
                raise SystemExit(f"{p} · สไลด์ {index}: ไม่รู้จักการบ้าน {key!r}")
            files = glob.glob(os.path.join(ROOT, "exercises", key + "_*.ipynb"))
            if len(files) != 1:
                raise SystemExit(f"{p} · สไลด์ {index}: ต้องมี Notebook ของ {key} หนึ่งไฟล์ พบ {len(files)}")
            nb_info = (os.path.relpath(files[0], ROOT), "โจทย์การบ้านข้อ " + key[2:])
        elif prefix == "hw":
            nb_info = None
        sl["notebook"] = nb_info
        add(sl)
    return start_page, len(E.SL) - start_page + 1


def check_deck(filename, slides):
    tables = 0
    for index, slide in enumerate(slides, 1):
        tables += len(re.findall(r"<table\b", slide.get("body", slide.get("raw", ""))))
        if tables > 4:
            raise SystemExit(f"{filename} · สไลด์ {index}: เกิน 4 ตารางต่อชุด")
    if len(slides) > TARGET_SLIDES_PER_DECK:
        print(f"{filename} WARN: {len(slides)} หน้า เกินเป้าหมาย {TARGET_SLIDES_PER_DECK} หน้า")
    if len(slides) > MAX_SLIDES_PER_DECK:
        raise SystemExit("ERROR: %s มี %d หน้า เกินเพดาน %d หน้า!" % (filename, len(slides), MAX_SLIDES_PER_DECK))


def build_deck(d, nbs, manifest):
    E.SL.clear()
    E.PROMPTS.clear()
    E.COPY_FULL.clear()
    nav = deck_switcher(d["id"])
    CTX.update(kicker="", group="เริ่มต้น · ชุดที่ " + d["id"])
    add(E.cover(
        d["cover_title"],
        d["cover_sub"],
        d["cover_img"],
        small="Week 02 · 06048303 Deep Learning for Computer Vision · %s" % d["short"],
        extra_html=nav,
    ))

    unit_starts = {}

    if d["id"] == "1":
        CTX["kicker"] = "ภาพรวม Week 02 · ชุดที่ 1"
        add(explain("Week 02 เริ่มจากพิกเซลตัวแรก แล้วต่อเทคนิคจนเป็นแอปพลิเคชันจริงใน 3 ชุด",
                    img_path(d["out"], "n20_week02_roadmap"), [
                        "**ชุดที่ 1** อ่านขนาด ชนิด และพิกัดพิกเซล แล้วแสดง แก้ไข และบันทึกภาพ",
                        "**เลือกวิธีแยกวัตถุ** ใช้สี threshold ฟิลเตอร์ และ morphology ให้ตรงโจทย์",
                        "**วัดรูปทรง** ชุดที่ 2 ใช้ contour วัดวัตถุ หาเส้นตรงและวงกลม แล้วแยกวัตถุที่ติดกัน",
                        "**ทดสอบแอปจริง** ชุดที่ 3 ต่อขั้นตอนและดูว่าล้มเหลวเมื่อใด ก่อนเรียน deep learning",
                    ]))
        add(code("เตรียมเครื่อง: ติดตั้ง OpenCV 5.1+ และแสดงภาพใน Notebook ด้วย matplotlib",
                 "# เทอร์มินัล: " + E.codes("การเตรียมเครื่อง")[0]["text"] + "\n\n" + E.codes("การเตรียมเครื่อง")[1]["text"], "python",
                 post=note("รันได้ทันทีจาก `week02/notebooks/` · ชุดที่ 1 ครอบคลุมภาค A (บท 1–3) และภาค B (บท 4–8)", label="ชุดที่ 1")))

    elif d["id"] == "2":
        CTX["kicker"] = "ภาพรวม Week 02 · ชุดที่ 2"
        add(explain("ชุดที่ 2 เปลี่ยนภาพเป็น mask แล้ววัดรูปทรง หาเส้น แยกวัตถุ และตามการเคลื่อนไหว",
                    img_path(d["out"], "n21_deck2_roadmap"), [
                        "**ภาค C บทที่ 9–10** สร้าง mask ด้วย threshold และใช้ kernel กรองภาพ",
                        "**ภาค C บทที่ 11–13** หาขอบ ใช้ morphology ปรับ mask และวัด contour",
                        "**ภาค D บทที่ 14–15** ใช้ Hough หาเส้นและวงกลม แล้วแบ่งส่วนวัตถุที่ติดกัน",
                        "**ภาค D บทที่ 16–17** จับคู่จุดเด่นระหว่างภาพ แล้วตรวจการเคลื่อนไหวในวิดีโอ",
                    ]))

    elif d["id"] == "3":
        CTX["kicker"] = "ภาพรวม Week 02 · ชุดที่ 3"
        add(explain("แอปทั้ง 8 ตัวใช้โครงเดียวกัน: เตรียมภาพ สร้าง mask วัดรูปทรง แล้วตรวจกรณีล้มเหลว",
                    img_path(d["out"], "n22_app_pipeline_map"), [
                        "**เตรียมภาพ** เลือกปริภูมิสี เบลอ หรือตัดพื้นที่สนใจ แอป 1, 6, 7 ใช้สี ส่วนแอป 2, 8 ใช้ขอบ",
                        "**สร้าง mask** แอป 3, 4 แยกอักษรและรอยร้าวด้วย threshold และ morphology",
                        "**วัดรูปทรง** ใช้ contour วัดขอบวัตถุ หรือใช้ Hough หาวงกลมและเส้นในแอป 5, 7, 8",
                        "**ตรวจผลตัดสิน** ทุกแอปทดลองตัดขั้นตอน แล้วตรวจภาพที่ทำให้วิธีเดิมล้มเหลว",
                    ], note("ทุกหน้าของแอปมีปุ่มเปิด Notebook ของแอปนั้น")))

    for letter, name, chapters, bg, desc in d["parts"]:
        CTX.update(kicker="", group="ภาค %s · %s" % (letter, name))
        add(E.divider("ภาค %s" % letter, name, "<p>บทที่ %d–%d · %s</p>" % (chapters[0], chapters[-1], desc), "images/slides/" + bg))
        for n in chapters:
            full = heading("บทที่ %d " % n)
            short = full.split("—", 1)[1].strip()
            pre = "ch%02d" % n
            CTX.update(kicker="ภาค %s · บทที่ %d · %s" % (letter, n, short), group="บทที่ %d · %s" % (n, short))
            unit_starts[pre] = unit(pre, nbs[pre])

    hw_start = None
    if d["apps"]:
        CTX.update(kicker="", group="ภาค E · แอปพลิเคชัน")
        add(E.divider("ภาค E", "แอปพลิเคชัน: ต่อเทคนิคเป็น pipeline",
                      "<p>8 โจทย์ เรียงจากง่ายไปยาก · ใช้เทคนิค OpenCV จากบทที่ 1–17 ร่วมกับทฤษฎีเสริมเฉพาะโจทย์ และแสดงกรณีที่วิธีนี้ล้มเหลว</p>", "images/slides/s05-partE.jpg"))
        for k in d["apps"]:
            full = heading("แอปพลิเคชัน %d " % k)
            short = full.split("—", 1)[1].strip()
            pre = "app%d" % k
            CTX.update(kicker="ภาค E · แอปพลิเคชัน %d · %s" % (k, short), group="แอป %d · %s" % (k, short))
            unit_starts[pre] = unit(pre, nbs[pre])

        CTX.update(kicker="การบ้านและสรุปบท", group="การบ้านและปิดบท")
        hw_start, _ = unit("hw")
        choices = table("เลือกเทคนิคตามโจทย์", "ถ้าโจทย์")
        chapter_col = choices["head"].index("บท")
        for row in choices["rows"]:
            if row[chapter_col] in ("4, 8", "6, 13"):
                row[chapter_col] = row[chapter_col].replace(" ", "\u00a0")
        keep = [i for i, name in enumerate(choices["head"]) if name != "สไลด์ชุด"]
        technique_slide = tbl("เลือกเทคนิคตามลักษณะของโจทย์ ไม่ใช่จากความคุ้นเคย",
                              {"head": [choices["head"][i] for i in keep],
                               "rows": [[row[i] for i in keep] for row in choices["rows"]]})
        technique_slide["cls"] = "technique-table"
        technique_slide["maxfs"] = 1.05
        add(technique_slide)
        add(explain("ค่าที่ตั้งด้วยมือใช้ได้กับภาพที่ออกแบบไว้เท่านั้น จึงต้องให้เครื่องเรียนค่าเอง",
                    img_path(d["out"], "n24_classical_limits"), [
                        "**ต้องตั้งค่าด้วยมือ** แอป 6 กำหนดช่วงสีผิวจากภาพมือที่ใช้ทดลอง",
                        "**แสงเปลี่ยนผล** เงาต้นไม้ทำให้แอป 8 ตรวจขอบเงาเป็นเส้นเลน",
                        "**วัตถุบังกัน** แอป 1 นับลูกโป่งสีเดียวกันที่ซ้อนกันเป็นลูกเดียว",
                        "**ขั้นตอนเพิ่มตามโจทย์** แอป 7 ต้องแยกสีเสื้อออกจากสีสนามและสีผิว",
                    ], note("งานที่ควบคุมแสงและมุมกล้องได้ เช่น การตรวจชิ้นงานบนสายพาน ยังใช้วิธีเหล่านี้ได้ดี")))

    CTX.update(kicker="", group="ปิดชุดที่ " + d["id"])
    if d["next"]:
        next_href, next_label = d["next"]
        close_html = '<p><a href="%s#1" style="color:var(--on-dark);font-weight:700;font-size:1.15em">➜ %s</a></p><p>เนื้อหาฉบับเต็มและ Notebook ทั้ง 25 ไฟล์: <a href="README.md">README.md</a> · <a href="notebooks/">notebooks/</a></p>%s' % (
            next_href, html.escape(next_label), nav)
        add(E.divider("จบชุดที่ " + d["id"], "พร้อมไปต่อชุดถัดไป", close_html, d["cover_img"]))
    else:
        close_html = '<p>รายละเอียดเต็ม โค้ด และผลการทดลองทุกตัว: <a href="README.md">README.md</a> · Notebook 25 ไฟล์ใน <a href="notebooks/">notebooks/</a> · การบ้านใน <a href="exercises/">exercises/</a></p>%s' % nav
        add(E.divider("จบ Week 02", "ถัดไป: ให้เครื่องเรียนค่าเหล่านี้เองด้วย Deep Learning", close_html, "images/slides/s06-closing.jpg"))

    check_deck(d["out"], E.SL)
    E.write(E.SL, out=d["out"], title=d["title"], part=d["id"], overview_html=nav)
    deck_entry = {
        "id": d["id"],
        "out": d["out"],
        "short": d["short"],
        "title": d["title"],
        "count": len(E.SL),
        "units": {k: {"start": v[0], "slides": v[1]} for k, v in unit_starts.items()},
    }
    if hw_start is not None:
        deck_entry["hw_start"] = hw_start
    manifest["decks"].append(deck_entry)


def build_all():
    E.load("README.md", latex=True)
    nbs = notebook_map()
    manifest = {"total_slides": 0, "decks": []}
    for d in DECKS:
        build_deck(d, nbs, manifest)
    manifest["total_slides"] = sum(x["count"] for x in manifest["decks"])
    manifest_path = os.path.join(ROOT, "slides", "deck_manifest.json")
    io.open(manifest_path, "w", encoding="utf-8", newline="\n").write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print("TOTAL: %d decks · %d slides -> slides/deck_manifest.json" % (len(manifest["decks"]), manifest["total_slides"]))


if __name__ == "__main__":
    for st in (sys.stdout, sys.stderr):
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8", errors="replace")
    build_all()
