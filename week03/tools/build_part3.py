#!/usr/bin/env python3
"""Build the Hugging Face teaching deck with the Part 1 presentation shell.

Run from any directory with Python 3. KaTeX uses Node and the readme-slides
cache. All teaching material, screenshots and fonts are local to this copy.
"""
import argparse
import html
import json
import re
import sys
from pathlib import Path

WEEK = Path(__file__).resolve().parents[1]
GUIDE = "huggingface/README.md"
NOTEBOOK = "huggingface/hf_playground.ipynb"
PART1 = "week03_Part1_Gradients_Networks_Slides.html"
PART3 = "week03_Part3_HuggingFace_Slides.html"
sys.dont_write_bytecode = True
sys.path.insert(0, str(WEEK.parent / "skill" / "scripts"))
import slides_engine as E

E.ROOT = str(WEEK)
CODE_SECTIONS = {4: ("A1", "A2"), 5: ("B",), 6: ("C1", "C2", "C3", "C4-setup", "C4"), 7: ("D",)}
TOPICS = ("A", "B", "C", "C1", "C2", "C3", "C4", "D", "E")
FRAMES = re.compile(r"<section\b[^>]*>.*?</section>", re.S)

# The stage, headers, notes, typography, KaTeX fonts and controls come from
# Part 1. Only the geometry of the source-image crops and this cover differ.
LAYOUT = """
body[data-part="3"] { --accent:#1d4e89; --tint:#eaf2fc; --on-dark:#9ac5fc; }
body[data-part="3"] { --mono:'JetBrains Mono','IBM Plex Sans Thai',monospace; }
.cover>.inner { max-width:none; }
.cover>.inner .kicker-row { justify-content:space-between; }
.cover>.inner .notebook-link { position:absolute; top:40px; right:72px; color:var(--accent); }
.cover>.inner h1 { font-size:100px; margin-top:110px; }
.cover>.inner .sub { margin-top:20px; }
.cover>.inner .hint { font-size:22px; }
.ex>.fig,.ex>.media-pair { flex:1.9 1 0; }
.media-pair { min-width:0; min-height:0; display:flex; flex-direction:column; gap:16px; }
.ex>.media-pair>.fig { flex:var(--share,1) 1 0; }
.body .fig { container-type:size; min-height:0; }
.fig>img,.fig>.crop { width:min(100cqw, calc(100cqh * var(--aspect))); }
.crop { position:relative; display:block; overflow:hidden; overflow:clip; aspect-ratio:var(--aspect); border-radius:10px; }
.fig img.crop-image,#lb img.crop-image {
  position:absolute; max-width:none; max-height:none; width:var(--image-width);
  height:auto; top:var(--top); left:var(--left); border-radius:0; box-shadow:none;
}
.crop:focus-within { outline:3px solid var(--accent); outline-offset:3px; }
#lb>.crop { width:min(100%,2000px); margin:0 auto; }
#lb>.crop[hidden],#lb>img[hidden] { display:none; }
.ex:has(.native-picture)>.fig { flex:0 1 810px; }
.fig .native-picture { max-width:min(100%, calc(var(--native-width) / var(--stage-upscale, 1))); }
#lb>.native-picture { width:min(100%, var(--native-width)); }
.screen-details { flex:1; display:grid; grid-template-columns:minmax(0,800px) minmax(0,1fr);
  align-content:center; align-items:center; gap:.7em 42px; }
.screen-detail { display:grid; justify-items:center; gap:8px; margin:0; }
.screen-detail .fig { width:100%; container-type:normal; }
.screen-detail figcaption { color:var(--navy); font-size:1em; font-weight:600; }
.screen-details .crop { width:var(--native-width); }
.screen-details .stp { align-items:baseline; padding:.65em 0; }
.screen-details .stp:nth-child(2) { border-top:0; }
.plot-panels { flex:1; min-height:0; display:grid; place-items:center; container-type:size; }
.plot-panels>div { display:grid; aspect-ratio:var(--aspect); width:min(100cqw,calc(100cqh * var(--aspect))); }
.plot-panels .crop { border-radius:0; }
.body:has(.plot-panels) { gap:8px; }
.body:has(.plot-panels) .wsteps,.body:has(.plot-panels) .note.eye { font-size:.88em; }
.hub-search { display:grid; grid-template-columns:minmax(496px,1fr) 2fr; gap:28px; align-items:start; }
.hub-search>div { min-width:0; }
.hub-search pre.code { margin:.35em 0 .7em; font-size:16.5px; padding-top:2.45rem; }
.hub-search pre.code .t { display:block; white-space:pre; }
.hub-search .note { margin-top:.9em; }
.hub-search .table-scroll { font-size:.88em; }
.hub-search .table-scroll code { overflow-wrap:anywhere; }
.hub-search .eqlead { margin-bottom:.35em; }
.body .wsteps .stp { margin:0; }
.body .wsteps { font-size:.95em; }
body[data-part="3"] .body>pre.code .t { white-space:pre-wrap; overflow-wrap:anywhere; overflow-x:visible; }
.body>pre.code:has([data-full="code-B"],[data-full="code-C3"]) { font-size:.65em; }
.follow-row { display:flex; align-items:center; justify-content:space-between; gap:1em; }
.follow-row .copy.big { font-size:16px; }
.note.result a { color:var(--navy); }
.transcript { margin:0; color:var(--navy); font-size:1.17em; font-weight:600; line-height:1.45; }
.eqbox .katex-display { padding-bottom:.12em; }
.slide .table-scroll th { white-space:normal; }
.slide .table-scroll td { overflow-wrap:break-word; }
"""


def read_json(path):
    return json.loads((WEEK / path).read_text(encoding="utf-8"))


def restore_notebook():
    """The lesson copy supplies the ordered cell transcript instead of ipynb."""
    target = WEEK / NOTEBOOK
    if target.is_file():
        return
    transcript = target.with_suffix(".txt").read_text(encoding="utf-8")
    cells = []
    for match in re.finditer(
        r"^=== \[(\d+)\] (markdown|code) ===\n(.*?)(?=^=== \[|\Z)",
        transcript, re.M | re.S,
    ):
        index, kind, body = match.groups()
        if int(index) != len(cells):
            raise ValueError("Cell numbers in the notebook transcript are discontinuous")
        # The transcript abbreviates some recorded outputs. Preserve the cell
        # sources, leave execution counts unset, and never synthesize outputs.
        source = re.split(r"^--- out(?: data)?:", body, maxsplit=1, flags=re.M)[0].rstrip("\n")
        cell = {"id": f"hf-{int(index):02}", "cell_type": kind, "metadata": {},
                "source": source.splitlines(keepends=True)}
        if kind == "code":
            compile(source, f"hf_playground cell {index}", "exec")
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    if not cells:
        raise ValueError("No notebook cells found in the transcript")
    notebook = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "source_transcript": "hf_playground.txt",
    }, "nbformat": 4, "nbformat_minor": 5}
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def guide_data(readme):
    blocks = E.parse(readme.splitlines())
    headings = {0: "เริ่มต้น"}
    code = {}
    section = None
    tables = {}
    text_output = None
    code_index = 0
    for block in blocks:
        if block["t"] == "h" and block["level"] == 2:
            number, title = block["text"].split(". ", 1)
            section = int(number)
            code_index = 0
            headings[section] = title.replace("`", "")
        elif block["t"] == "code" and block["lang"] == "python":
            section_keys = CODE_SECTIONS.get(section, ())
            if code_index >= len(section_keys):
                raise ValueError(f"Unexpected Python block in guide section {section}")
            code[section_keys[code_index]] = block["text"]
            code_index += 1
        elif block["t"] == "code" and block["lang"] == "text":
            if text_output is not None:
                raise ValueError("Expected one printed ViT result")
            text_output = block["text"]
        elif block["t"] == "table":
            tables[block["head"][0]] = block
    if set(code) != {key for keys in CODE_SECTIONS.values() for key in keys} or len(headings) != 10 or not text_output:
        raise ValueError("Reconcile the outline with the current guide")
    return headings, code, tables, text_output


def lesson_values(readme):
    values = read_json("results/hf_playground.json")
    values["beans_total"] = sum(values[key] for key in ("beans_train", "beans_val", "beans_test"))
    # Some measured values appear only in the guide, not in the JSON export.
    patterns = {
        "detect_count": r"มี (\d+) กรอบผ่านเกณฑ์",
        "whisper_array": r"อาร์เรย์มีรูปทรง .(\(\d+,\)).",
        "vit_size": r"Taj_Mahal\.jpg. ขนาด .(\(\d+, \d+\)).",
        "vit_input": r"กลายเป็นอินพุต .(\([\d, ]+\)).",
        "prob_sum": r"ผลรวมหลัง softmax เป็น ([\d.]+)",
        "vit_index": r"ดัชนีที่ argmax เลือกคือ \*\*(\d+)\*\*",
    }
    for name, pattern in patterns.items():
        found, = re.findall(pattern, readme)
        values[name] = found
    return values


def bind(value, facts):
    if isinstance(value, list):
        return [bind(item, facts) for item in value]
    if isinstance(value, dict):
        return {key: (item if key == "formula" else bind(item, facts)) for key, item in value.items()}
    return value.format_map(facts) if isinstance(value, str) else value


def badge(topic):
    label = f"hf_playground · {topic}" if topic else "คู่มือ Hugging Face"
    path = NOTEBOOK if topic else GUIDE
    return f'<a class="notebook-link" href="{path}" target="_blank" rel="noopener">{label}</a>'


def step(number, line):
    return f'<div class="stp"><span class="n">{number}</span><span>{E.inline(line)}</span></div>'


def steps(lines, wide=False):
    style = "wsteps fitbox" if wide else "side fitbox"
    columns = f' style="--cols:{len(lines)}"' if wide else ""
    return f'<div class="{style}"{columns}>' + "".join(
        step(i, line) for i, line in enumerate(lines, 1)
    ) + "</div>"


def picture(spec):
    src = spec["src"]
    if not (WEEK / src).is_file():
        raise FileNotFoundError(src)
    width, height = E.img_size(src)
    image = E.img_tag(spec)
    # Low-resolution Hub screenshots stay at or below their native pixel size,
    # including after cropping, in full screen, and in the lightbox.
    native = Path(src).name.startswith("hub_") or src.endswith("hf_08_models_compare.png")
    share = f'--share:{float(spec["share"])};' if "share" in spec else ""
    if "crop" not in spec:
        if native:
            image = image.replace("<img ", f'<img class="native-picture" style="--native-width:{width}px" ', 1)
        return f'<div class="fig" style="{share}--aspect:{width / height:.8f}">{image}</div>'
    x, y, w, h = spec["crop"]
    if not (0 <= x < x + w <= width and 0 <= y < y + h <= height):
        raise ValueError(f"Crop outside source image: {src}")
    style = (f"--aspect:{w / h:.8f};--image-width:{100 * width / w:.8f}%;"
             f"--left:{-100 * x / w:.8f}%;--top:{-100 * y / h:.8f}%")
    image = image.replace("<img ", '<img class="crop-image" ', 1)
    cls = "crop native-picture" if native else "crop"
    if native:
        style += f";--native-width:{w}px"
    return f'<div class="fig" style="{share}"><div class="{cls}" style="{style}">{image}</div></div>'


def figure(spec):
    layout = spec.get("layout")
    if layout == "details":
        rows = "".join(
            '<figure class="screen-detail">' + picture(img) +
            f'<figcaption>{E.inline(label)}</figcaption></figure>' + step(i, line)
            for i, (img, label, line) in
            enumerate(zip(spec["images"], spec["labels"], spec["steps"], strict=True), 1)
        )
        return f'<div class="screen-details fitbox">{rows}</div>'
    wide = layout in ("wide", "panels")
    pictures = "".join(picture(img) for img in spec["images"])
    if layout == "panels":
        # Show the parallel plots at one scale. The model names on the first
        # y-axis apply to the same rows in the other two panels.
        height, = {img["crop"][3] for img in spec["images"]}
        widths = [img["crop"][2] for img in spec["images"]]
        cols = " ".join(f"{w}fr" for w in widths)
        pictures = (f'<div class="plot-panels"><div style="--aspect:{sum(widths)/height:.8f};'
                    f'grid-template-columns:{cols}">{pictures}</div></div>')
    elif len(spec["images"]) > 1:
        pictures = f'<div class="media-pair">{pictures}</div>'
    content = pictures + steps(spec["steps"], wide)
    return content if wide else f'<div class="ex">{content}</div>'


def teaching_table(spec, tables, facts):
    key = spec.get("table_source")
    if key == "clip":
        head = ["ภาพ", "ข้อความอันดับแรก", "คะแนน", "ข้อความอันดับสอง", "คะแนน"]
        rows = [[name, f"**{label}**", f"{score:.4f}", second, f"{other:.4f}"]
                for name, ((label, score), (second, other)) in facts["clip"].items()]
    elif key:
        head, rows = tables[key]["head"], tables[key]["rows"]
        if key == "โมเดล":
            # The published guide is authoritative. Check every measurement
            # against the run log before rendering its units and precision.
            expected = [[f"`{b['model']}`", f"{b['params_million']:,.1f}", f"`{b['dtype']}`",
                         f"{b['weights_gb']:.2f}", f"{b['peak_vram_gb']:.2f}", f"{b['ms_per_call']:.1f}"]
                        for b in facts["bench"]]
            if expected != rows:
                raise ValueError("The benchmark table differs from the saved run")
            head = [label.replace(" (", " <br>(") for label in head]
    else:
        head, rows = spec["head"], spec["rows"]
    table = E.table_html({"head": head, "rows": rows})
    widths = {"อยากได้อะไร": [30, 25, 45], "งาน": [15, 23, 25, 37],
              "โมเดล": [31, 14, 11, 18, 13, 13], "clip": [24, 26, 12, 26, 12],
              "โมเดลในผลค้นหา A2": [70, 30],
              None: [28, 72]}[key]
    columns = "".join(f'<col style="width:{v}%">' for v in widths)
    return '<div class="table-scroll">' + table.replace("<thead>", f"<colgroup>{columns}</colgroup><thead>") + "</div>"


def code_block(key, code):
    return (f'<pre class="code"><button type="button" class="copy" data-full="code-{key}">'
            'คัดลอกโค้ด</button><span class="t" tabindex="0" data-scroll-x>'
            + E.hl_py(code[key]) + "</span></pre>")


def render(spec, headings, code, tables, facts, last):
    topic = spec.get("topic")
    kind = spec["type"]
    title = html.escape(spec["title"])
    number = spec["section"]
    group = f"{number}. {headings[number]}" if number else headings[0]
    attrs = f'data-title="{title}" data-group="{html.escape(group)}"'
    if kind == "cover":
        return (f'<section class="slide cover" {attrs} data-max="1"><div class="inner">'
                f'<div class="kicker-row"><div class="small">Week 03 · ชุดที่ 3</div>{badge(None)}</div>'
                f'<h1>{title}</h1><div class="sub">{E.inline(spec["subtitle"])}</div>'
                f'<p class="hint">โน้ตบุ๊กประจำบท &nbsp; <a href="{NOTEBOOK}" target="_blank" rel="noopener">'
                f'{NOTEBOOK}</a></p></div></section>')
    body = []
    note = E.note(spec["note"][1], label=html.escape(spec["note"][0])) if "note" in spec else ""
    if "lead" in spec:
        body.append('<p class="eqlead">' + E.inline(spec["lead"]) + "</p>")
    if kind == "figure":
        body.append(figure(spec))
    elif kind == "code":
        if topic == "A":
            results = teaching_table({"table_source": "โมเดลในผลค้นหา A2"}, tables, facts)
            body.append('<div class="hub-search"><div><p class="eqlead"><b>A1</b> ตรวจว่าพบตัวแปร</p>'
                        + code_block("A1", code) + note + '</div><div><p class="eqlead"><b>A2</b> ค้นตามประเภทงาน</p>'
                        + code_block("A2", code) + '<p class="eqlead"><b>ผลของ A2</b> · Image Classification</p>'
                        + results + '</div></div>')
            note = ""
        else:
            if topic == "C4":
                body.append(code_block("C4-setup", code))
                body.append('<p class="eqlead">' + E.inline(spec["excerpt_lead"]) + '</p>')
            body.append(code_block(topic, code))
    elif kind == "table":
        body.append(teaching_table(spec, tables, facts))
    elif kind == "equation":
        body.extend([E.eqbox(spec["formula"], spec["equation_label"]), steps(spec["steps"], wide=True)])
    else:
        raise ValueError(f"Unknown slide type {kind}")
    if "quote" in spec:
        body.append(f'<blockquote class="transcript" lang="en">{html.escape(facts[spec["quote"]])}</blockquote>')
    if note:
        body.append(note)
    if "after" in spec:
        body.append('<p class="eqlead">' + E.inline(spec["after"]) + "</p>")
    if last:
        link = (f'<div class="note result"><a href="{NOTEBOOK}" target="_blank" rel="noopener">'
                f'รันต่อใน hf_playground · หัวข้อ {topic}</a></div>')
        if spec.get("output"):
            link = ('<div class="follow-row">' + link + '<button type="button" class="copy big" '
                    'data-full="result-1">คัดลอกผลรันสามอันดับ</button></div>')
        body.append(link)
    maximum = {"cover": 1, "figure": 1.24, "code": 1.20, "table": 1.32, "equation": 1.36}[kind]
    cls = "slide" if kind == "figure" else "slide mid"
    return (f'<section class="{cls}" {attrs} data-max="{maximum}">'
            f'<header class="hd"><div class="kicker-row"><div class="kicker">Hugging Face · {html.escape(group)}</div>'
            f'{badge(topic)}</div><h2><span class="tt">{title}</span></h2></header>'
            '<div class="body">' + "\n".join(body) + "</div></section>")


def build():
    readme = (WEEK / GUIDE).read_text(encoding="utf-8")
    headings, code, tables, vit_result = guide_data(readme)
    facts = lesson_values(readme)
    outline = bind(read_json("slides/part3_hf.json"), facts)
    if not 32 <= len(outline) <= 38 or {s.get("topic") for s in outline} != {None, *TOPICS}:
        raise ValueError("Check the page budget and the notebook topics")
    if [s["section"] for s in outline] != sorted(s["section"] for s in outline):
        raise ValueError("Slides must follow the guide section order")
    last = {s["topic"]: i for i, s in enumerate(outline) if s.get("topic")}
    slides = [render(s, headings, code, tables, facts, i == last.get(s.get("topic")))
              for i, s in enumerate(outline)]
    template = (WEEK / PART1).read_text(encoding="utf-8")
    frames = list(FRAMES.finditer(template))
    head = template[:frames[0].start()]
    head = re.sub(r"<title>.*?</title>", "<title>Week 03 (ชุดที่ 3) · Hugging Face Hub</title>", head)
    head = re.sub(r'<link\b[^>]*href="https://fonts\.[^"]+"[^>]*>\s*', "", head)
    fonts = Path(__file__).with_name("part3_webfonts.css").read_text(encoding="utf-8")
    head = head.replace("</head>", "<style>\n" + fonts + LAYOUT + "</style>\n</head>")
    head = head.replace('data-part="1">', 'data-part="3">').replace("tools/build_slides.py", "tools/build_part3.py")
    footer = template[template.index('<div id="bar">', frames[-1].end()):]
    nav = (f'<nav class="deck-switcher" aria-label="เอกสาร Week 03">'
           f'<a href="{PART1}">ชุดที่ 1 · บท 1–2</a>'
           f'<a href="{PART3}" aria-current="page">ชุดที่ 3 · Hugging Face</a>'
           f'<a href="{GUIDE}">คู่มือ Hugging Face</a></nav>')
    footer = re.sub(r'<nav class="deck-switcher".*?</nav>', nav, footer, count=1, flags=re.S)
    scale = "Math.min(innerWidth/1600,innerHeight/900)"
    old_fit = f"deck.style.transform='scale('+{scale}+')';"
    if footer.count(old_fit) != 1:
        raise ValueError("Check the stage scaling in Part 1")
    footer = footer.replace(old_fit, "const ratio=" + scale + "; deck.style.transform='scale('+ratio+')';"
                            "deck.style.setProperty('--stage-upscale',Math.max(1,ratio));")
    # Open each excerpt at its own source rectangle. Parallel plots share a
    # y-axis, so opening any panel shows the full chart with all model names.
    zoom = """const crop=im.closest('.plot-panels') ? null : im.closest('.crop');
    const prior=lb.querySelector('.crop'); if(prior) prior.remove();
    lbi.hidden=!!crop;
    if(crop){
      const detail=crop.cloneNode(true), pic=detail.querySelector('img');
      pic.removeAttribute('role'); pic.removeAttribute('tabindex'); pic.removeAttribute('aria-label');
      lb.appendChild(detail);
    } else {
      lbi.classList.toggle('native-picture', im.classList.contains('native-picture'));
      lbi.style.setProperty('--native-width', im.naturalWidth+'px');
      lbi.src=im.src; lbi.alt=im.alt;
    }"""
    old_zoom = "lbi.src=im.src; lbi.alt=im.alt;"
    if footer.count(old_zoom) != 1:
        raise ValueError("Check the lightbox implementation in Part 1")
    footer = footer.replace(old_zoom, zoom)
    copies = {f"code-{t}": v for t, v in code.items()}
    copies["result-1"] = vit_result
    raw = [f'<pre class="full" id="{key}">{html.escape(value, quote=False)}</pre>'
           for key, value in copies.items()]
    return head + "\n".join(slides) + "\n</div></div>\n" + "\n".join(raw) + "\n" + footer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WEEK / PART3)
    args = parser.parse_args()
    content = build()
    restore_notebook()
    args.output.write_text(content, encoding="utf-8")
    print(f"{len(FRAMES.findall(content))} slides -> {args.output}")
