#!/usr/bin/env python3
"""สร้างสไลด์ Week 02 แบบแยก 3 ชุด (1 สไลด์ HTML = 1 กลุ่ม · ไม่เกิน 85 หน้าต่อชุด)

  cd week02 && python tools/build_slides.py

3 ชุดสไลด์ที่สร้าง (อ้างอิงเนื้อหาครบจาก notebooks/ ทั้ง 25 ไฟล์):
1. week02_Part1_Foundations_Slides.html       — ภาค A–B (บทที่ 1–8): พื้นฐานภาพ พิกเซล สี Histogram เรขาคณิต การวาด และ Mask
2. week02_Part2_Filters_Advanced_Slides.html  — ภาค C–D (บทที่ 9–17): Thresholding, Convolution, Edges, Morphology, Contours, Hough, Segmentation, Features, Video
3. week02_Part3_Applications_Slides.html      — ภาค E (แอป 1–8) + การบ้าน 6 ข้อ + ตารางเลือกเทคนิค + ข้อจำกัด Classical CV

พร้อมเขียน slides/deck_manifest.json เพื่อให้ tools/build_readme.py ดึงจำนวนหน้าและลิงก์หน้าเริ่มของแต่ละบทไปเติมใน README.md อัตโนมัติ
"""
import argparse
import glob, html, io, json, os, re, sys
from functools import cache
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slides_engine as E
from slides_engine import CTX, add, note, fig, explain, versus, tbl, code, table, md

S = E.slide
ROOT = E.ROOT
WIDE = 1.9
MAX_SLIDES_PER_DECK = 85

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
.notebook-link { flex:none; font-size:20px; }
.run-link { align-self:flex-start; margin-top:auto; flex:none; color:var(--accent); font-size:24px; font-weight:600; }
body[data-part] .body > pre.code { padding-top:2.55rem; }
body[data-part] .body > pre.code .t { display:block; white-space:pre; overflow-x:auto; }
.table-scroll { max-width:100%; overflow-x:auto; }
.table-scroll table { width:100%; }
.table-scroll :is(th,td) { overflow-wrap:anywhere; }
.table-scroll th { white-space:nowrap; overflow-wrap:normal; }
.technique-table td:nth-child(3) { overflow-wrap:normal; }
.wsteps { display:grid; grid-template-columns:repeat(var(--cols,3),minmax(0,1fr)); gap:0 1.4em; align-items:start; }
.wsteps .stp { border-top:2px solid var(--line); padding:.45em 0 0; line-height:1.4; }
body[data-part] .slide:not(.cover):not(.divider) { padding-bottom:var(--hud-safe,76px); }
.cover>.inner { max-width:892px; padding-top:64px; padding-bottom:76px; }
.cover>.inner h1 { font-size:56px; margin-top:64px; }
.cover>.inner .sub { font-size:29px; }
.divider.photo .sub>p { max-width:700px; }
.body .fig { align-items:flex-start; }
.body .fig img { object-position:center top; }
.body>.fig.wide:only-child { margin:0; }
.body .ex .side { justify-content:flex-start; }
.wide-explain .body>.fig {
  height:var(--figure-height); flex:0 1 auto; min-height:min(255px,var(--figure-height));
  display:grid; grid-template:minmax(0,1fr)/minmax(0,1fr); place-items:start center;
}
.eqbox .katex-display>.katex>.katex-html:has(>.tag) { display:flex; align-items:baseline; }
.eqbox .katex-html>.base { flex:none; }
.eqbox .katex-html>.base:first-child { margin-inline-start:auto; }
.eqbox .katex-display>.katex>.katex-html>.tag {
  position:static; flex:none; margin-inline-start:auto; padding-inline-start:.8em; font-size:.65em;
}
.setup { display:grid; grid-template-columns:1.3fr 1fr; gap:1em; }
.setup p { margin:0 0 .2em; font-size:.9em; }
.setup pre { margin:0; padding-right:4.5em; }
.hw-overview table { font-size:.88em; }
.hw-overview td:last-child { overflow-wrap:anywhere; }
body[data-part] .slide.mid .body.scroll, body[data-part] .body.scroll .ex .side { justify-content:flex-start; }
body[data-part] .body.scroll .fitbox { overflow:auto; }
@media print { .deck-switcher { display:none!important; } }
"""

@cache
def result_values(prefix):
    path = Path(ROOT, "results", prefix + ".json")
    return json.loads(path.read_text(encoding="utf-8"))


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
        "cover_sub": "ภาค C–D (บทที่ 9–17) · จากการเลือกเกณฑ์ความสว่างถึงการติดตามความเปลี่ยนแปลงในวิดีโอ",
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
        "cover_sub": "ภาค E · ต่อเทคนิคจากบทที่ 1–17 เป็น pipeline ในแปดแอป วิเคราะห์กรณีล้มเหลว แล้วฝึกกับการบ้านหกข้อ",
        "cover_img": "images/slides/deck3-cover.jpg",
        "parts": [],
        "apps": list(range(1, 9)),
        "next": None,
    },
]


def resolve_values(value, field, errors):
    """Resolve every reference independently, including nested table and equation fields."""
    if isinstance(value, list):
        return [resolve_values(x, f"{field}[{i}]", errors) for i, x in enumerate(value)]
    if not isinstance(value, str):
        return value
    if "{{" in PH.sub("", value):
        errors.append(f"{field}: รูปแบบ placeholder ไม่ถูกต้อง")

    def replace(match):
        prefix, key, fmt = match.groups()
        try:
            v = result_values(prefix)[key]
            if fmt:
                return format(int(v) if fmt.endswith("d") else float(v), fmt)
            return f"{v:.4f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v)
        except (KeyError, OSError, ValueError, TypeError, OverflowError) as exc:
            errors.append(f"{field}: {match[0]} · {exc}")
            return match[0]

    return PH.sub(replace, value)


def img_path(prefix, name):
    if re.fullmatch(r"f[0-9]{2}_\w+", name):
        folder = "slides"
    elif re.fullmatch(r"(?:ch[0-9]{2}|app[1-8]|hw[1-6])_\w+", name):
        folder = "results"
    else:
        raise ValueError(f"img: ใช้ชื่อภาพผลหรือ fNN_* โดยไม่มีพาธและนามสกุล ({name!r})")
    for ext in ((".jpg",) if folder == "slides" else (".jpg", ".png")):
        path = f"images/{folder}/{name}{ext}"
        if os.path.isfile(os.path.join(ROOT, path)):
            return path
    raise ValueError("สไลด์ของ %s อ้างภาพที่ไม่มี: %s" % (prefix, name))


def recolor(src):
    return re.sub(r"\\textcolor\{([a-z]+)\}", lambda m: r"\textcolor{%s}" % E.PALETTE.get(m.group(1), m.group(1)), src)


def render(prefix, s, index=None):
    where = f"slides/{prefix}.json"
    if index is not None:
        where += f" · สไลด์ {index}"
    t, title = s.get("type"), s.get("title", "")
    post = note(s["post"]) if s.get("post") else ""
    if t == "explain":
        src = img_path(where, s["img"])
        w, h = E.img_size(src)
        if w / h >= WIDE:
            steps = "".join('<div class="stp"><span class="n">%d</span><span>%s</span></div>' % (k + 1, md(x)) for k, x in enumerate(s["steps"]))
            body = '<div class="fig" style="--figure-height:%.1fpx">%s</div><div class="wsteps" style="--cols:%d">%s</div>%s' % (
                (1600 - 2 * 72) * h / w, E.img_tag({"src": src, "alt": E.plain(title)}), len(s["steps"]), steps, post)
            return S(title, body, cls="wide-explain", maxfs=1.18)
        return explain(title, src, s["steps"], post)
    if t == "fig":
        return fig(title, img_path(where, s["img"]), s.get("cap", ""))
    if t == "equation":
        tex = s.get("tex")
        srcs = [recolor(x) for x in tex]
        return E.equation(title, srcs if len(srcs) > 1 else srcs[0], [tuple(p) for p in s.get("parts", [])], lead=s.get("lead", ""), post=post)
    if t == "code":
        return code(title, s["code"], "python",
                    post=note(s["post"], label="ผลที่ได้") if s.get("post") else "",
                    copy_text=s.get("copy_code", ""))
    if t == "versus":
        lab = lambda d: (md(d[0]),) + tuple(d[1:])
        return S(title, versus(s.get("call", ""), lab(s["bad"]), lab(s["good"])) + post, cls="mid")
    if t == "table":
        slide = tbl(title, {"t": "table", "head": s["head"], "rows": s["rows"]}, post=post)
        if prefix == "hw" and index == 1:
            slide["cls"] = "hw-overview"
            slide["maxfs"] = 1.18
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
            m["ch" + mm.group(1)] = ("notebooks/" + base, base)
        ma = re.match(r"^(app\d+)_", base)
        if ma:
            m[ma.group(1)] = ("notebooks/" + base, base)
    return m


def heading(prefix_text):
    for s in E.SECS:
        if s["level"] == 2 and s["text"].startswith(prefix_text):
            return s["text"]
    raise KeyError(prefix_text)


# Required and optional layout fields. Shared metadata is checked separately.
LAYOUTS = {
    "explain": ({"img", "steps"}, {"post"}),
    "fig": ({"img", "cap"}, set()),
    "equation": ({"tex", "parts"}, {"lead", "post"}),
    "code": ({"code", "copy_code", "post"}, set()),
    "versus": ({"bad", "good"}, {"call", "post"}),
    "table": ({"head", "rows"}, {"post"}),
}
LIST_FIELDS = {"steps", "tex", "parts", "bad", "good", "head", "rows"}
SECTION = r"A?\d+\.\d+"
SPECIAL_SECTIONS = ("ตัวอย่างเต็ม", "ข้อผิดพลาดที่พบบ่อย")


def notebook_source(path):
    cells = json.loads(Path(ROOT, path).read_text(encoding="utf-8"))["cells"]
    sections, code_lines = set(), set()
    for cell in cells:
        lines = "".join(cell["source"]).splitlines()
        if cell["cell_type"] == "code":
            code_lines.update(lines)
        elif cell["cell_type"] == "markdown":
            for line in lines:
                match = re.match(r"^## (" + SECTION + "|" + "|".join(SPECIAL_SECTIONS) + r")(?=\s|:|$)", line)
                if match:
                    sections.add(match[1])
    return sections, code_lines


def check_section(field, value, sections, errors):
    if value in SPECIAL_SECTIONS:
        keys = [value]
    else:
        match = re.fullmatch(f"({SECTION})(?:[–-]({SECTION}))?", value)
        if not match:
            errors.append(f"{field}: รูปแบบหัวข้อไม่ถูกต้อง ({value!r})")
            return
        keys = [key for key in match.groups() if key]
    missing = [key for key in keys if key not in sections]
    if missing:
        errors.append(f"{field}: ไม่พบหัวข้อ {', '.join(missing)} ใน Notebook")
    elif len(keys) == 2:
        a, b = [key.split(".") for key in keys]
        if a[0] != b[0] or int(a[1]) > int(b[1]):
            errors.append(f"{field}: ช่วงหัวข้อไม่เรียงลำดับ ({value})")
        else:
            for n in range(int(a[1]), int(b[1]) + 1):
                if f"{a[0]}.{n}" not in sections:
                    errors.append(f"{field}: ไม่พบหัวข้อ {a[0]}.{n} ในช่วง {value}")


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def text_list(value):
    return isinstance(value, list) and bool(value) and all(nonempty(x) for x in value)


def check_layout(s, code_lines, errors):
    kind = s.get("type")
    if nonempty(s.get("img")):
        try:
            img_path("img", s["img"])
        except ValueError as exc:
            errors.append(str(exc))
    for field in ("steps", "bad", "good", "head", "tex"):
        if field in s and not text_list(s[field]):
            errors.append(f"{field}: ต้องเป็นรายการข้อความที่ไม่ว่าง")
    if kind == "explain" and isinstance(s.get("steps"), list) and not 3 <= len(s["steps"]) <= 4:
        errors.append("steps: explain ต้องมี 3–4 ขั้น")
    if kind == "versus":
        for field in ("bad", "good"):
            if isinstance(s.get(field), list) and len(s[field]) != 4:
                errors.append(f"{field}: ต้องมี 4 ช่อง")
    if kind == "table" and "rows" in s:
        if not isinstance(s["rows"], list) or not s["rows"]:
            errors.append("rows: ต้องมีแถวข้อมูล")
        else:
            for i, row in enumerate(s["rows"], 1):
                if not text_list(row) or (isinstance(s.get("head"), list) and len(row) != len(s["head"])):
                    errors.append(f"rows แถว {i}: ใส่ข้อความให้ครบตามจำนวนคอลัมน์ใน head")
    if kind == "equation":
        if isinstance(s.get("tex"), list):
            for i, formula in enumerate(s["tex"], 1):
                if nonempty(formula):
                    try:
                        E.tex(recolor(formula), True)
                    except SystemExit as exc:
                        errors.append(f"tex บรรทัด {i}: {exc}")
        if text_list(s.get("tex")) and sum(len(x.splitlines()) for x in s["tex"]) > 2:
            errors.append("tex: equation ต้องมีสมการ 1–2 บรรทัด")
        if "parts" in s:
            if not isinstance(s["parts"], list) or not s["parts"]:
                errors.append("parts: ต้องมีคำอธิบายส่วนของสมการ")
            else:
                for i, part in enumerate(s["parts"], 1):
                    if (not isinstance(part, list) or not 4 <= len(part) <= 6 or
                            not all(nonempty(x) for x in part[:4]) or
                            not all(isinstance(x, str) for x in part[4:])):
                        errors.append(f"parts กลุ่ม {i}: ต้องมีข้อความ 4–6 ช่อง")
    if kind == "code":
        if nonempty(s.get("copy_code")):
            try:
                compile(s["copy_code"], "<copy_code>", "exec")
            except (SyntaxError, ValueError) as exc:
                errors.append(f"copy_code: {exc}")
        if nonempty(s.get("code")):
            lines = s["code"].splitlines()
            copied_lines = set(s["copy_code"].splitlines()) if nonempty(s.get("copy_code")) else None
            if len(lines) > 20:
                errors.append("code: เกิน 20 บรรทัด")
            for i, line in enumerate(lines, 1):
                if line.strip() and copied_lines is not None and line not in copied_lines:
                    errors.append(f"code บรรทัด {i}: ไม่พบใน copy_code")
                if len(line) > 88:
                    errors.append(f"code บรรทัด {i}: เกิน 88 ตัวอักษร")
                if (line.strip() and code_lines is not None and line not in code_lines
                        and not re.fullmatch(r"\s*# สูตร \([^.()]+\.\d+\)\s*", line)):
                    errors.append(f"code บรรทัด {i}: ไม่ตรงกับบรรทัดใน Notebook")


def unit(prefix, nb_info=None):
    if not re.fullmatch(r"ch(?:0[1-9]|1[0-7])|app[1-8]|hw", prefix):
        raise ValueError(f"ไม่รู้จักหน่วย {prefix!r}")
    path = Path(ROOT, "slides", prefix + ".json")
    slides = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(slides, list):
        raise ValueError(f"{path.name}: ต้องใช้รายการสไลด์")
    errors = []
    homework = prefix == "hw"
    sections, code_lines = None, None
    if not homework:
        if nb_info is None:
            errors.append("ไม่พบไฟล์ Notebook ของหน่วย")
        else:
            try:
                sections, code_lines = notebook_source(nb_info[0])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.append(f"อ่านหัวข้อหรือโค้ดจาก {nb_info[0]} ไม่ได้: {exc}")
    if not 4 <= len(slides) <= 9:
        errors.append(f"หน่วยต้องมี 4–9 หน้า (พบ {len(slides)})")

    start = len(E.SL) + 1
    for i, s in enumerate(slides, 1):
        issues = []
        if not isinstance(s, dict):
            errors.append(f"หน้า {i}: ต้องเป็น object")
            continue
        kind = s.get("type")
        previous = slides[i-2] if i > 1 else None
        if kind == "code" and isinstance(previous, dict) and previous.get("type") == "code":
            # Plan §4 explicitly puts the reading and writing examples together here.
            if (prefix, i) != ("ch02", 3):
                issues.append("หน้า code ติดกันสองหน้า")
        required = {"title", "type", "nb" if homework else "sec"}
        optional = set() if homework else {"run"}
        if not homework and i == len(slides):
            required.add("run")
        if isinstance(kind, str) and kind in LAYOUTS:
            req, opt = LAYOUTS[kind]
            required.update(req)
            optional.update(opt)
        else:
            issues.append(f"type: ไม่รู้จักชนิด {kind!r}")
        for field in sorted(required - s.keys()):
            issues.append(f"ขาด {field}")
        for field in sorted(s.keys() - required - optional):
            issues.append(f"ไม่รองรับฟิลด์ {field}")
        for field in sorted((s.keys() & (required | optional)) - LIST_FIELDS):
            if not nonempty(s[field]):
                issues.append(f"{field}: ต้องเป็นข้อความที่ไม่ว่าง")
        data = {k: resolve_values(v, k, issues) for k, v in s.items()}
        check_layout(data, code_lines, issues)
        link = nb_info
        if homework and nonempty(s.get("nb")):
            key = s["nb"]
            files = list(Path(ROOT, "exercises").glob(key + "_*.ipynb")) if re.fullmatch(r"hw[1-6]", key) else []
            if key == "all" and i == 1 and kind == "table":
                link = ("exercises/", "การบ้าน 6 ข้อ · exercises/")
                expected = sorted(p.relative_to(ROOT).as_posix() for p in Path(ROOT, "exercises").glob("hw[1-6]_*.ipynb"))
                rows = data.get("rows")
                cell_links = [href for cell in (rows if isinstance(rows, list) else []) if isinstance(cell, list)
                              for text in cell if isinstance(text, str)
                              for href in re.findall(r"\[[^\]]+\]\(([^)]+)\)", text)]
                if len(expected) != 6 or sorted(cell_links) != expected:
                    issues.append("rows: ตารางรวมต้องลิงก์ไฟล์โจทย์ทั้งหกข้อ")
            elif i == 1:
                issues.append("nb: หน้าแรกต้องเป็นตารางรวมและใช้ all")
            elif len(files) == 1:
                href = files[0].relative_to(ROOT).as_posix()
                link = (href, href)
            else:
                issues.append(f"nb: ไม่พบไฟล์โจทย์ที่ตรงกับ {key!r}")
        if sections is not None:
            for field in ("sec", "run"):
                if nonempty(s.get(field)):
                    check_section(field, s[field], sections, issues)
        if not issues and (homework or sections is not None):
            try:
                slide = render(prefix, data, i)
                href, label = link
                slide["notebook"] = link if homework else (href, f"{label} · หัวข้อ {s['sec']}")
                if "run" in s or (homework and s["nb"] != "all"):
                    run_label = label if homework else f"{label} หัวข้อ {s['run']}"
                    slide["body"] += ('<a class="run-link" href="%s" target="_blank" rel="noopener">'
                                      '▶ ลองรัน: %s</a>') % (html.escape(href), html.escape(run_label))
                slide["group"] = CTX["group"]
                E.slide_html(slide)  # Render the header (including inline TeX) in check mode too.
                add(slide)
            except (ValueError, SystemExit) as exc:
                issues.append(f"render: {exc}")
        errors.extend(f"หน้า {i}: {msg}" for msg in issues)
    if errors:
        raise ValueError(f"slides/{prefix}.json\n" + "\n".join("  " + msg for msg in errors))
    return start, len(slides)


def check_deck(filename, slides):
    tables = 0
    for index, slide in enumerate(slides, 1):
        tables += len(re.findall(r"<table\b", slide.get("body", slide.get("raw", ""))))
        if tables > 4:
            raise SystemExit(f"{filename} · สไลด์ {index}: เกิน 4 ตารางต่อชุด")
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
        overview = explain("จากตารางพิกเซล เราสร้างเครื่องมืออ่านภาพและนำไปใช้กับโจทย์จริง",
                    img_path(d["out"], "f26_week_roadmap"), [
                        "ซ้ายสุดเป็นตารางพิกเซลและวงสี ภาค A–B ใช้ค่าสีเลือกบริเวณที่สนใจ",
                        "ช่องถัดมาแสดงตัวกรองและเส้นขอบ ภาค C–D ใช้ขอบวัดรูปทรงในภาพ",
                        "กระดาษเอียงที่กลายเป็นหน้าตรงเป็นตัวอย่างหนึ่งในแปดแอปของภาค E",
                        "ลูกศรขวาสุดชี้ไปยังโครงข่ายที่เราจะเรียนในสัปดาห์ถัดไป",
                    ])
        shell = E.codes("การเตรียมเครื่อง", "bash")[0]["text"]
        python = E.codes("การเตรียมเครื่อง", "python")[0]["text"]
        overview["body"] += ('<div class="setup"><div><p>ติดตั้งในเทอร์มินัล</p>%s</div>'
                             '<div><p>ตรวจเวอร์ชันใน <code>week02/notebooks/</code></p>%s</div></div>'
                             % (E.pre_html(shell, "bash"), E.pre_html(python, "python")))
        add(overview)

    elif d["id"] == "3":
        CTX["kicker"] = "ภาพรวม Week 02 · ชุดที่ 3"
        add(explain("แต่ละแอปแยกบริเวณที่สนใจ แล้ววัดรูปร่างเพื่อตัดสินผล",
                    img_path(d["out"], "f27_app_pipeline"), [
                        "ช่องซ้ายแสดงรูปสีสามรูปที่เตรียมไว้เป็นภาพเข้า",
                        "ช่องที่สองคือ mask หรือภาพที่ทำเครื่องหมายว่าพิกเซลใดถูกเลือก ในแผนภาพนี้รูปทึบทั้งสามแทนพื้นที่ที่เลือก",
                        "ช่องที่สามวางกรอบรอบเส้นขอบ เพื่อวัดขนาดและรูปทรง",
                        "ขวาสุดเป็นผลตัดสิน เครื่องหมายถูกกำกับแต่ละรูป ส่วนลูกศรประพากลับไปปรับค่าเมื่อผลผิด",
                    ], post=note("ลูกโป่ง · เอกสาร · ข้อความไทย · ไข่ร้าว · ลูกบอลบนกระดาน · นิ้วมือ · ฟุตบอล · เส้นขอบถนน", label="แปดแอปตามลำดับ")))

    for letter, name, chapters, bg, desc in d["parts"]:
        CTX.update(kicker="", group="ภาค %s · %s" % (letter, name))
        add(E.divider("ภาค %s" % letter, name, "<p>บทที่ %d–%d · %s</p>" % (chapters[0], chapters[-1], desc), "images/slides/" + bg))
        for n in chapters:
            full = heading("บทที่ %d " % n)
            short = full.split("—", 1)[1].strip()
            pre = "ch%02d" % n
            CTX.update(kicker="ภาค %s · บทที่ %d · %s" % (letter, n, short), group="บทที่ %d · %s" % (n, short))
            unit_starts[pre] = unit(pre, nbs.get(pre))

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
            unit_starts[pre] = unit(pre, nbs.get(pre))

        CTX.update(kicker="การบ้านและสรุปบท", group="การบ้านและปิดบท")
        hw_start, hw_count = unit("hw")
        choices = table("เลือกเทคนิคตามโจทย์", "ถ้าโจทย์")
        chapter_col = choices["head"].index("บท")
        for row in choices["rows"]:
            if row[chapter_col] in ("4, 8", "6, 13"):
                row[chapter_col] = row[chapter_col].replace(" ", "\u00a0")
        keep = [i for i, name in enumerate(choices["head"]) if name != "สไลด์ชุด"]
        technique_slide = tbl("เลือกเทคนิคตามลักษณะของโจทย์ ไม่ใช่จากความคุ้นเคย",
                              {"head": [choices["head"][i] for i in keep],
                               "rows": [[row[i] for i in keep] for row in choices["rows"]]},
                              post=note("ORB = Oriented FAST and Rotated BRIEF · RANSAC = Random Sample Consensus", label="แถวจับคู่จุดเด่น"))
        technique_slide["cls"] = "technique-table"
        technique_slide["maxfs"] = 1.05
        add(technique_slide)
        add(explain("เกณฑ์ที่ตั้งด้วยมือใช้ได้กับภาพที่ปรับไว้เท่านั้น: แสง เงา และการบังทำให้สามแอปพลาด",
                    img_path(d["out"], "f28_classical_limits"), [
                        "ซ้าย วงกลมเปลี่ยนความสว่างตามแสง เช่นเดียวกับแอป 3 (A3.7) เมื่อเพิ่มแสง พื้นหลังผ่านเกณฑ์และได้กรอบใหญ่กว่าข้อความไทย",
                        "กลาง วงสีฟ้าบังขอบวงสีเหลือง ในแอป 6 (A6.8) เมื่อมือแตะกัน ช่องระหว่างนิ้วกลายเป็นรูภายใน การตามขอบนอกจึงพลาดรอยเว้า",
                        "ขวา แถบเลื่อนแทนค่าที่ต้องเลือก ในแอป 8 (A8.7) ขอบเงาไม้ผ่านเกณฑ์ความชันของถนนตรง เส้นที่เฉลี่ยได้จึงตัดกัน",
                    ]))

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
        deck_entry["hw_slides"] = hw_count
    manifest["decks"].append(deck_entry)
    counts = {k: v[1] for k, v in unit_starts.items()}
    if hw_start is not None:
        counts["hw"] = hw_count
    print(" · ".join(f"{key} {count} หน้า" for key, count in counts.items()))


def build_all():
    E.load("README.md")
    E.MATH_ON[0] = True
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
    parser = argparse.ArgumentParser(description="สร้างสไลด์ Week 02 หรือตรวจเฉพาะหน่วย")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", nargs="+", metavar="UNIT", help="ตรวจและ render ในหน่วยความจำ")
    modes.add_argument("--preview", metavar="UNIT", help="สร้าง _preview_<หน่วย>.html")
    args = parser.parse_args()
    if not Path(E.KATEX_HOME, "node_modules/katex/dist/katex.min.js").is_file():
        sys.exit("ไม่พบ KaTeX ใน cache ของ readme-slides")
    if not args.check and not args.preview:
        try:
            build_all()
        except (ValueError, OSError) as exc:
            sys.exit(str(exc))
    else:
        nbs = notebook_map()
        E.MATH_ON[0] = True
        if args.preview:
            E.load("README.md")
        failed = False
        for prefix in args.check or [args.preview]:
            E.SL.clear()
            E.COPY_FULL.clear()
            CTX.update(kicker=prefix, group=prefix)
            try:
                if args.preview and prefix in nbs:
                    num = int(re.search(r"\d+", prefix)[0])
                    name = heading(("บทที่ " if prefix.startswith("ch") else "แอปพลิเคชัน ") + str(num) + " ")
                    CTX.update(kicker=name, group=name)
                _, count = unit(prefix, nbs.get(prefix))
                if args.preview:
                    part = "3" if not prefix.startswith("ch") else ("1" if num <= 8 else "2")
                    E.write(E.SL, out=f"_preview_{prefix}.html", title=CTX["group"], part=part)
                print(f"{prefix}: OK ({count} หน้า)")
            except (ValueError, OSError) as exc:
                print(f"{prefix}: {exc}", file=sys.stderr)
                failed = True
        sys.exit(int(failed))
