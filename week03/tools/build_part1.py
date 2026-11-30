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


def steps(lines, topics=None):
    if topics is not None:
        lines = [f"{line}\u00a0·\u00a0**{topic}**" for line, topic in zip(lines, topics, strict=True)]
    return "".join(
        f'<div class="stp"><span class="n">{i}</span><span>{E.inline(line)}</span></div>'
        for i, line in enumerate(lines, 1)
    )


def teaching_image(name, description):
    if re.fullmatch(r"ch0[12]_[a-z0-9_]+\.png", name):
        folder = "results"
    elif re.fullmatch(r"[gn]\d{2}_[a-z0-9_]+\.jpg|diag02_vanishing_vs_skip\.jpg", name):
        folder = "slides"
    else:
        raise ValueError(f"Unexpected teaching image: {name}")
    src = f"images/{folder}/{name}"
    if not (WEEK / src).is_file():
        raise FileNotFoundError(src)
    return E.img_tag({"src": src, "alt": description})


def framed_image(image, size):
    # These projection frames trim only the white margins of the diagram.
    # The lightbox still opens the complete original file.
    width, height = size
    frame = (f'align-self:center;flex:none;width:{width}px;height:{height}px;'
             'min-height:0;overflow:hidden')
    image = image.replace('<img ', '<img style="width:100%;height:100%;object-fit:cover" ', 1)
    return f'<div class="fig" style="{frame}">{image}</div>'


def figure_body(spec):
    if not 3 <= len(spec["steps"]) <= 5:
        raise ValueError(spec["title"])
    image = teaching_image(spec["image"], spec.get("alt", spec["title"]))
    if spec.get("wide"):
        if "companion" in spec:
            other = teaching_image(spec["companion"], spec["companion_alt"])
            if "companion_frame" in spec:
                figures = ('<div class="figrow" style="flex:none">'
                           + framed_image(other, spec["companion_frame"])
                           + f'<div class="fig" style="height:auto;min-width:0">{image}</div></div>')
            else:
                figures = (f'<div class="figrow"><div class="fig">{other}</div>'
                           f'<div class="fig">{image}</div></div>')
        elif spec.get("full_width"):
            figures = '<div class="fig wide">' + image.replace('<img ', '<img style="display:block" ', 1) + '</div>'
        else:
            figures = f'<div class="fig" style="min-height:0">{image}</div>'
        columns = spec.get("columns", 3)
        return (figures + f'<div class="wsteps fitbox" style="--cols:{columns}">'
                + steps(spec["steps"]) + "</div>")
    width = ' style="flex-grow:1.85"' if spec.get("wide_pair") else ""
    figure = framed_image(image, spec["frame"]) if "frame" in spec else f'<div class="fig"{width}>{image}</div>'
    return (f'<div class="ex">{figure}'
            f'<div class="side fitbox">{steps(spec["steps"])}</div></div>')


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
    markup = E.table_html(dict(table, rows=rows))
    if spec["type"] == "table_code":
        # Reserve space for intact step names beside the full NumPy program.
        markup = markup.replace("<thead>", '<colgroup><col style="width:18%"><col style="width:36%">'
                                '<col style="width:46%"></colgroup><thead>', 1)
    return markup


def code_block(chapter, s, blocks, copies, *, copy_button=True):
    full = [b["text"] for b in blocks if b["t"] == "code" and b["lang"] == "python"][s["block"] - 1]
    key = f'copy-ch{chapter}-{s["block"]}'
    copies[key] = full
    lines = full.splitlines()
    last = s.get("last", len(lines))
    if not 1 <= s["first"] <= last <= len(lines):
        raise ValueError(f'Code range outside {key}')
    excerpt = "\n".join(lines[s["first"] - 1:last])
    button = (f'<button class="copy" data-full="{key}" '
              'title="คัดลอกโค้ดทั้งบล็อกจาก README">คัดลอกทั้งบล็อก</button>') if copy_button else ""
    return (f'<pre class="code">{button}'
            f'<span class="t" tabindex="0" data-scroll-x>{E.hl_py(excerpt)}</span></pre>')


def render(chapter, s, blocks, copies, notebook, chapter_title, ending_topics):
    kind = s["type"]
    body = []
    if "lead" in s:
        body.append('<p class="eqlead">' + E.inline(s["lead"]) + "</p>")
    if kind == "figure":
        body.append(figure_body(s))
        if "formulas" in s:
            body.append(E.eqbox(s["formulas"]))
    elif kind == "derivation":
        loss, derivative = s["formulas"]
        body.append('<div style="display:flex;align-items:center;gap:2em;color:var(--navy)">'
                    f'<div style="font-size:1.25em">{E.tex(loss, True)}</div>'
                    f'<p>{E.inline(s["loss_label"])}</p></div>')
        body.append(E.note(s["hint"], label="สูตรที่ใช้"))
        body.append('<div style="align-self:center;padding-top:.3em">'
                    f'{E.tex(derivative, True)}</div>')
    elif kind == "equation":
        body.append(E.eqbox(s["formulas"]))
    elif kind == "steps":
        body.append(f'<div class="side fitbox">{steps(s["steps"], s.get("step_topics"))}</div>')
    elif kind == "table":
        body.append(table_block(blocks, s))
    elif kind == "numbers":
        if not 1 <= len(s["items"]) <= 3:
            raise ValueError(s["title"])
        body.append(E.tiles([(name, html.escape(number), detail, "")
                             for number, name, detail in s["items"]]))
    elif kind == "table_code":
        split_at = s["loop_first"]
        body.append('<div class="cols" style="align-items:center;gap:24px">'
                    '<div class="col" style="flex:0 0 45%">'
                    + table_block(blocks, s) + '</div><div class="col">'
                    + code_block(chapter, dict(s, last=split_at - 1), blocks, copies) + '</div></div>')
        body.append(code_block(chapter, dict(s, first=split_at), blocks, copies, copy_button=False))
    elif kind == "code":
        body.append(code_block(chapter, s, blocks, copies))
    else:
        raise ValueError(kind)
    if kind in ("equation", "numbers") and "steps" in s:
        body.append(f'<div class="side fitbox">{steps(s["steps"], s.get("step_topics"))}</div>')
    if s.get("caption", "-") != "-":
        labels = {"table": "อ่านตาราง", "code": "เมื่อรัน", "equation": "อ่านสมการ"}
        if kind == "figure":
            labels[kind] = "ผลการทดลอง" if s["image"].endswith(".png") else "ในโปรแกรม"
        body.append(E.note(s["caption"], label=s.get("label", labels.get(kind, "อ่านผล"))))
    for label, detail in s.get("notes", []):
        body.append(E.note(detail, label=label))

    notebook_label = f"Notebook {chapter:02}"
    if ending_topics:
        body.append(E.note(f"รันต่อใน {notebook_label} · หัวข้อ {' และ '.join(ending_topics)}", kind="result"))
    notebook_label += " · " + (s["notebook_section"] or "ท้ายบท")
    title = html.escape(s["title"])
    group = GROUPS[chapter - 1]
    cls = "slide" if kind == "figure" else "slide mid"
    maximum = {"figure": "1.25", "code": "1.30", "equation": "1.30",
               "derivation": "1.40", "table_code": "1.03"}.get(kind, "1.40")
    sources = ",".join(map(str, s["source_pages"]))
    return (f'<section class="{cls}" data-title="{title}" data-group="{group}" data-max="{maximum}" data-source-pages="{sources}">'
            f'<header class="hd"><div class="kicker-row"><div class="kicker">บทที่ {chapter} · {html.escape(chapter_title)}</div>'
            f'<a class="notebook-link" href="{notebook}" target="_blank" rel="noopener">{notebook_label}</a>'
            f'</div><h2><span class="tt">{title}</span></h2></header><div class="body">'
            + "".join(body) + "</div></section>")


def chapter_slides(chapter, readme, copies, notebook):
    section = re.search(rf"^## บทที่ {chapter} —.*?(?=^## บทที่ )", readme, re.M | re.S)[0]
    blocks = E.parse(section.splitlines())
    results = json.loads((WEEK / "results" / f"ch{chapter:02}.json").read_text())
    outline = json.loads((WEEK / "slides" / f"part1_ch{chapter:02}.json").read_text())
    outline = fill(outline, results)
    if chapter == 1:
        gradient = section.split("#### Gradient บอกทิศและความชัน\n", 1)[1].split("\n#### ", 1)[0]
        displays = re.findall(r"^\$\$\n(.*?)\n\$\$$", gradient, re.M | re.S)
        proof = dict(zip(("loss", "dm", "db"), displays, strict=True))
        for slide in outline:
            if "source_equations" in slide:
                slide["formulas"] = [proof[name] for name in slide["source_equations"]]
    topic_table, = [b for b in blocks if b["t"] == "table"
                    and b["head"][-1] == f"หัวข้อในโน้ตบุ๊ก {chapter:02}"]
    expected = {topic for row in topic_table["rows"] for topic in re.findall(r"\b[A-E]\d*\b", row[1])}
    topics = [slide["notebook_section"].split("–") if slide["notebook_section"] else []
              for slide in outline]
    if {topic for page in topics for topic in page} != expected:
        raise ValueError(f"Chapter {chapter}: notebook sections differ from the README mapping")
    for slide in outline:
        for item in slide.get("step_topics", []):
            if item != f"Notebook {chapter:02}" and not set(item.split(" และ ")) <= expected:
                raise ValueError(f"Unknown notebook reference: {item}")
    # Every nonblank line in a copied program must also be visible in the deck.
    programs = [b["text"].splitlines() for b in blocks if b["t"] == "code" and b["lang"] == "python"]
    for block, lines in enumerate(programs, 1):
        shown = set()
        for slide in outline:
            if slide.get("block") == block:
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
    title = section.splitlines()[0].split(" — ", 1)[1]
    last_use = {topic: i for i, page_topics in enumerate(topics) for topic in page_topics}
    return [render(chapter, slide, blocks, copies, notebook, title,
                   [topic for topic in topics[i] if last_use[topic] == i])
            for i, slide in enumerate(outline)]


def flat_text(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, (list, dict)):
        for child in value.values() if isinstance(value, dict) else value:
            yield from flat_text(child)


def framed_slide(kind, title, group, inner):
    return (f'<section class="slide {kind}" data-title="{html.escape(title)}" '
            f'data-group="{html.escape(group)}" data-max="1" style="background:var(--navy)">'
            '<div class="inner" style="width:100%;max-width:none;padding:80px 100px 68px">'
            + inner + '</div></section>')


def framing_figure(group, kicker, spec):
    title = html.escape(spec["title"])
    body = figure_body(spec)
    for label, detail in spec["notes"]:
        body += E.note(detail, label=label)
    return (f'<section class="slide" data-title="{title}" data-group="{group}" data-max="1.25">'
            f'<header class="hd"><div class="kicker">{kicker}</div>'
            f'<h2><span class="tt">{title}</span></h2></header><div class="body">{body}</div></section>')


def chapter_divider(chapter, readme, notebook):
    part = f"บทที่ {chapter}"
    title, question = re.search(rf"^## บทที่ {chapter} — ([^\n]+)\n\n[^\n]*?\*\*([^*]+)\*\*", readme, re.M).groups()
    group = GROUPS[chapter - 1]
    display_title = html.escape(title).replace(" และ", "<br>และ", 1)
    inner = (f'<div class="small">Week 03 · ชุดที่ 1</div>'
             f'<div style="margin:auto 0"><div class="big" style="font-size:40px;color:#8fe0dc">{part}</div>'
             f'<h1 style="margin:24px 0 32px;font-size:68px;line-height:1.22">{display_title}</h1>'
             f'<div class="sub" style="font-size:32px;max-width:1260px"><p>{E.inline(question)}?</p></div></div>'
             f'<div class="sub" style="font-size:24px"><p>โน้ตบุ๊กประจำบท · '
             f'<a href="{notebook}" target="_blank" rel="noopener">{Path(notebook).name}</a></p></div>')
    return framed_slide("divider", part + " · " + title, group, inner)


def deck_navigation(readme):
    rows = re.findall(r"^\| \[ชุดที่ ([123]) · ([^\]]+)\]\(([^)]+\.html)\)", readme, re.M)
    if [number for number, _, _ in rows] != ["1", "2", "3"]:
        raise ValueError("Expected three slide decks in the README navigation table")
    labels = {"1": "บท 1–2", "2": "บท 3–5 และการบ้าน"}
    links = []
    for number, name, path in rows:
        current = ' aria-current="page"' if number == "1" else ""
        links.append(f'<a href="{html.escape(path)}#1"{current}>ชุดที่ {number} · '
                     f'{html.escape(labels.get(number, name))}</a>')
    return ('<nav class="deck-switcher" aria-label="สลับชุดสไลด์ Week 03">'
            + ''.join(links) + '<a href="README.md">README.md</a></nav>')


def opening_slide(cover, nav):
    group = "เริ่มต้น · ชุดที่ 1"
    hint = re.search(r'<div class="hint">.*?</div>', cover, re.S)[0]
    inner = ('<div class="small">Week 03 · 06048303 Deep Learning for Computer Vision</div>'
             '<h1 style="font-size:84px;line-height:1.22;margin-top:auto">Gradient Descent, PyTorch<br>และโครงข่ายประสาท</h1>'
             '<div class="sub">บทที่ 1–2 · จากการฟิตเส้นตรงสู่การจำแนกวงแหวนและการฝึกโครงข่ายลึก</div>'
             + hint + nav)
    return framed_slide("cover", "Gradient Descent, PyTorch และโครงข่ายประสาท", group, inner)


def closing_slides(nav):
    group = "ปิดชุดที่ 1"
    summary = {
        "title": "จากเส้นตรงถึงโครงข่ายลึก เราตรวจทั้งคำทำนายและ gradient",
        "image": "n06_same_loop_new_model.jpg",
        "steps": [
            "กล่อง Linear แทนโมเดลที่ให้คำทำนายบนเส้นตรง",
            "กล่อง MLP แทนโมเดลที่ส่งค่าผ่านชั้นที่เชื่อมต่อกัน",
            "ลูกศรจากทั้งสองกล่องเข้าสู่ลูปเดียวกัน เราจึงเปลี่ยนโมเดลแล้วใช้ลำดับการฝึกเดิมได้",
        ],
        "notes": [
            ("สิ่งที่ตรวจ", "เส้นตรงตรวจ gradient ด้วยการขยับพารามิเตอร์ทีละตัว ส่วน MLP ตรวจเส้นโค้งหรือขอบเขตคลาสที่ทำนาย เมื่อเพิ่มชั้นให้ดูว่า gradient ย้อนถึงชั้นแรกเพียงใด"),
            ("ต่อในชุดที่ 2", "ใช้ DataLoader ป้อนภาพจาก Hugging Face เพื่อฝึกและวัดผล MLP แล้วนำลูปเดียวกันไปใช้กับ CNN"),
        ],
    }
    title = "ต่อด้วย Hugging Face, Training Loop และ CNN"
    inner = ('<div class="small">Week 03 · บทที่ 1–2</div>'
             '<div style="margin:auto 0"><div class="big" style="font-size:84px;line-height:1.3">จบชุดที่ 1</div>'
             f'<h1 style="margin-top:30px;line-height:1.35">{title}</h1></div>{nav}')
    return [framing_figure(group, "Week 03 · สรุปชุดที่ 1", summary),
            framed_slide("divider", "จบชุดที่ 1 · " + title, group, inner)]


def build(template):
    E.ROOT = str(WEEK)
    E.MATH_ON[0] = True
    readme = (WEEK / "README.md").read_text()
    original = template.read_text()
    frames = list(SECTIONS.finditer(original))
    cover = frames[0][0]
    copies = {}
    nav = deck_navigation(readme)
    slides = [opening_slide(cover, nav)]
    for chapter in (1, 2):
        notebook = re.search(rf"\]\((notebooks/{chapter:02}_[^)]+\.ipynb)\)", readme)[1]
        slides.append(chapter_divider(chapter, readme, notebook))
        slides.extend(chapter_slides(chapter, readme, copies, notebook))
    slides.extend(closing_slides(nav))
    prefix = original[:frames[0].start()]
    # Escape coincidental topic abbreviations inside base64 URLs. The decoded
    # WOFF2 bytes, font faces and CSS declarations are unchanged.
    prefix = re.sub(r"(data:font/woff2;base64,)[A-Za-z0-9+/=%]+",
                    lambda m: re.sub(r"HWC|CHW|BGR|RGB", lambda t: "%" + format(ord(t[0][0]), "02X") + t[0][1:], m[0]),
                    prefix)
    tail = original[frames[-1].end():]
    stage_end = tail.index("</div></div>") + len("</div></div>")
    footer = tail[tail.index('<div id="bar">'):]
    footer = re.sub(r'<nav class="deck-switcher".*?</nav>', lambda _: nav, footer, count=1, flags=re.S)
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
