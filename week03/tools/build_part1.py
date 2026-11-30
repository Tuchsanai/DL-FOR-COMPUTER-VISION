"""Build the two chapters inside the existing Week 03 HTML presentation shell.

Run with Python 3. The optional --template can point to the original deck or
to a previous build. Code fences and tables come directly from the README.
"""
import argparse
import html
import json
import re
import sys
from pathlib import Path

WEEK = Path(__file__).resolve().parents[1]
DECK = WEEK / "week03_Part1_Gradients_Networks_Slides.html"
sys.dont_write_bytecode = True
sys.path.insert(0, str(WEEK.parent / "week02" / "tools"))
import slides_engine as E

GROUPS = (
    "บทที่ 1 · Gradient Descent และเครื่องมือ optimization ของ PyTorch",
    "บทที่ 2 · จาก nn.Linear สู่ Neural Network และ Layer Degradation",
)
SECTIONS = re.compile(r"<section\b[^>]*>.*?</section>", re.S)
METRIC = re.compile(r"\{([a-zA-Z]\w*)(?:\[(\d+)\])?:([.,0-9a-z%]+)\}")


def fill(value, results):
    if isinstance(value, dict):
        return {key: fill(val, results) for key, val in value.items()}
    if isinstance(value, list):
        return [fill(val, results) for val in value]
    if not isinstance(value, str):
        return value

    def metric(m):
        number = results[m[1]]
        if m[2] is not None:
            number = number[int(m[2])]
        return format(number, m[3])

    return METRIC.sub(metric, value)


def steps(lines):
    return "".join(
        f'<div class="stp"><span class="n">{i}</span><span>{E.inline(line)}</span></div>'
        for i, line in enumerate(lines, 1)
    )


def table_block(blocks, spec):
    table, = [b for b in blocks if b["t"] == "table"
              and " | ".join(b["head"]).startswith(spec["match"])]
    # Use emphasis on the specific row discussed under the table.
    rows = []
    matches = 0
    for row in table["rows"]:
        if spec["focus"] in row[0]:
            row = [f"**{cell}**" for cell in row]
            matches += 1
        rows.append(row)
    if matches != 1:
        raise ValueError(f'Expected one focus row for {spec["title"]}')
    return E.table_html(dict(table, rows=rows))


def render(chapter, s, blocks, copies, notebook):
    kind = s["type"]
    body = []
    if "lead" in s:
        body.append('<p class="eqlead">' + E.inline(s["lead"]) + "</p>")
    if kind == "figure":
        folder = "results" if s["image"].endswith(".png") else "slides"
        src = f'images/{folder}/{s["image"]}'
        if not (WEEK / src).is_file() or not 3 <= len(s["steps"]) <= 5:
            raise ValueError(src)
        image = E.img_tag({"src": src, "alt": s["title"]})
        side = f'<div class="side fitbox">{steps(s["steps"])}</div>'
        if s.get("wide"):
            body.append(f'<div class="fig wide">{image}</div>{side}')
        else:
            body.append(f'<div class="ex"><div class="fig">{image}</div>{side}</div>')
    elif kind == "equation":
        body.append(E.eqbox(s["formulas"]))
    elif kind == "steps":
        body.append(f'<div class="side fitbox">{steps(s["steps"])}</div>')
    elif kind == "table":
        body.append(table_block(blocks, s))
    elif kind == "numbers":
        if not 1 <= len(s["items"]) <= 3:
            raise ValueError(s["title"])
        body.append(E.tiles([(name, html.escape(number), detail, "")
                             for number, name, detail in s["items"]]))
    elif kind == "code":
        full = [b["text"] for b in blocks if b["t"] == "code" and b["lang"] == "python"][s["block"] - 1]
        key = f'copy-ch{chapter}-{s["block"]}'
        copies[key] = full
        lines = full.splitlines()
        last = s.get("last", len(lines))
        if not 1 <= s["first"] <= last <= len(lines):
            raise ValueError(f'Code range outside {key}')
        excerpt = "\n".join(lines[s["first"] - 1:last])
        body.append(f'<pre class="code"><button class="copy" data-full="{key}" '
                    'title="คัดลอกโค้ดทั้งบล็อกจาก README">คัดลอกทั้งบล็อก</button>'
                    f'<span class="t" tabindex="0" data-scroll-x>{E.hl_py(excerpt)}</span></pre>')
    else:
        raise ValueError(kind)
    if s.get("caption", "-") != "-":
        body.append(E.note(s["caption"], label={"table": "อ่านตาราง", "code": "เมื่อรัน",
                                                "equation": "อ่านสมการ"}.get(kind, "อ่านผล")))

    title = html.escape(s["title"])
    group = GROUPS[chapter - 1]
    part = "A" if chapter == 1 else "B"
    cls = "slide" if kind == "figure" else "slide mid"
    maximum = {"figure": "1.25", "code": "1.30", "equation": "1.30"}.get(kind, "1.40")
    return (f'<section class="{cls}" data-title="{title}" data-group="{group}" data-max="{maximum}">'
            f'<header class="hd"><div class="kicker-row"><div class="kicker">ภาค {part} · {group}</div>'
            f'<a class="notebook-link" href="{notebook}" target="_blank" rel="noopener">Notebook {chapter:02}</a>'
            f'</div><h2><span class="tt">{title}</span></h2></header><div class="body">'
            + "".join(body) + "</div></section>")


def chapter_slides(chapter, readme, copies):
    section = re.search(rf"^## บทที่ {chapter} —.*?(?=^## บทที่ )", readme, re.M | re.S)[0]
    blocks = E.parse(section.splitlines())
    notebook = re.search(rf"\]\((notebooks/{chapter:02}_[^)]+)\)", readme)[1]
    results = json.loads((WEEK / "results" / f"ch{chapter:02}.json").read_text())
    outline = json.loads((WEEK / "slides" / f"part1_ch{chapter:02}.json").read_text())
    outline = fill(outline, results)
    # Every nonblank line in a copied program must also be visible in the deck.
    programs = [b["text"].splitlines() for b in blocks if b["t"] == "code" and b["lang"] == "python"]
    for block, lines in enumerate(programs, 1):
        shown = set()
        for slide in outline:
            if slide["type"] == "code" and slide["block"] == block:
                shown.update(range(slide["first"], slide.get("last", len(lines)) + 1))
        missing = [i for i, line in enumerate(lines, 1) if line.strip() and i not in shown]
        if missing:
            raise ValueError(f'Chapter {chapter}, code block {block}: undisplayed lines {missing}')
    # Typeset once per unique expression. Fonts and the KaTeX stylesheet
    # are already in the shell, so there is no client-side math dependency.
    inline_text = "\n".join(str(item) for b in blocks if b["t"] == "table"
                            for row in [b["head"], *b["rows"]] for item in row)
    inline_text += "\n" + "\n".join(flat_text(outline))
    E.tex_many([(m[1] or m[2], bool(m[1])) for m in E.MATH_RE.finditer(inline_text)]
               + [(eq, True) for s in outline for eq in s.get("formulas", [])])
    return [render(chapter, s, blocks, copies, notebook) for s in outline]


def flat_text(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, (list, dict)):
        for child in value.values() if isinstance(value, dict) else value:
            yield from flat_text(child)


def revise_framing(section):
    changes = {
        "จาก NumPy สู่ Autograd, nn.Module และปัญหาการเสื่อมของเลเยอร์":
            "จากการฟิตเส้นตรงด้วย gradient สู่การฝึก MLP และการวัดผลของความลึก",
        "จาก OpenCV สู่ PyTorch ทีละขั้น": "จากเส้นตรงสู่โครงข่ายที่เรียนรู้ได้",
        "เริ่ม Gradient Descent จาก NumPy มือเปล่า แล้วรู้จัก Tensor, ภาพ RGB และ Autograd":
            "ฟิตเส้นตรงด้วย NumPy แล้วประกอบ autograd, optimizer และ DataLoader เป็นโปรแกรมฝึก PyTorch",
        "สร้าง Neural Network ด้วย nn.Module และเข้าใจปัญหา Layer Degradation + Skip Connection":
            "ต่อชั้น Linear ด้วย activation เพื่อฟิตเส้นโค้งและจำแนกวงแหวน แล้ววัดผลเมื่อเพิ่มความลึกและทางลัด",
        "ทุกสไลด์และทุกเซลล์ใน Notebook เริ่มจากแนวคิดและภาพประกอบก่อนลงโค้ดสั้นๆ":
            "อ่านสมการและตามขั้นในภาพก่อนเทียบกับบรรทัดที่ทำงานเดียวกันในโค้ด",
        "กดปุ่ม Notebook ด้านบนขวาเพื่อเปิดลองรันและปรับค่าได้ทันที":
            "รันตัวอย่างจากบนลงล่างใน Notebook ของบท แล้วเปลี่ยนเงื่อนไขตามโจทย์ท้ายบท",
        "พื้นฐาน Gradient Descent และ PyTorch": GROUPS[0].split(" · ", 1)[1],
        "ออกแบบ Neural Network และปัญหาความลึก": GROUPS[1].split(" · ", 1)[1],
        "Gradient Descent &amp; Autograd": "จาก gradient สู่โปรแกรมฝึก",
        "หาความชันด้วยมือเทียบ PyTorch และคุม Learning Rate ไม่ให้ช้าหรือระเบิด":
            "เราใช้ autograd หา gradient แล้วให้ optimizer ปรับพารามิเตอร์ทุกครั้งที่ DataLoader ส่ง batch มาให้",
        "Neural Network &amp; ความลึก": "จากชั้น Linear สู่ MLP",
        "ออกแบบ MLP ด้วย nn.Module และแยก Vanishing / Exploding / Degradation ออก":
            "activation ทำให้ MLP ฟิตเส้นโค้งและแยกวงแหวนได้ เมื่อเพิ่มความลึก เราตรวจ norm รายชั้นและ training loss เพื่อดูผลของทางลัด",
    }
    for old, new in changes.items():
        section = section.replace(old, new)
    return section.replace("<h1>Gradient Descent และเครื่องมือ", "<h1>Gradient Descent และ<br>เครื่องมือ")


def build(template):
    E.ROOT = str(WEEK)
    E.MATH_ON[0] = True
    readme = (WEEK / "README.md").read_text()
    original = template.read_text()
    frames = list(SECTIONS.finditer(original))
    opening, closing = frames[:4], frames[-2:]
    divider, = [f for f in frames if 'class="big">ภาค B<' in f[0]]
    copies = {}
    slides = ([revise_framing(f[0]) for f in opening]
              + chapter_slides(1, readme, copies) + [revise_framing(divider[0])]
              + chapter_slides(2, readme, copies) + [revise_framing(f[0]) for f in closing])
    prefix = original[:frames[0].start()]
    # Escape coincidental topic abbreviations inside base64 URLs. The decoded
    # WOFF2 bytes, font faces and CSS declarations are unchanged.
    prefix = re.sub(r"(data:font/woff2;base64,)[A-Za-z0-9+/=%]+",
                    lambda m: re.sub(r"HWC|CHW|BGR|RGB", lambda t: "%" + format(ord(t[0][0]), "02X") + t[0][1:], m[0]),
                    prefix)
    tail = original[frames[-1].end():]
    stage_end = tail.index("</div></div>") + len("</div></div>")
    footer = tail[tail.index('<div id="bar">'):]
    full = "\n".join(f'<pre class="full" id="{key}">{html.escape(code, quote=False)}</pre>'
                     for key, code in copies.items())
    return prefix + "\n".join(slides) + tail[:stage_end] + "\n" + full + "\n" + footer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=DECK)
    parser.add_argument("--output", type=Path, default=DECK)
    args = parser.parse_args()
    content = build(args.template)
    args.output.write_text(content, encoding="utf-8")
    print(f"{len(SECTIONS.findall(content))} slides -> {args.output}")
