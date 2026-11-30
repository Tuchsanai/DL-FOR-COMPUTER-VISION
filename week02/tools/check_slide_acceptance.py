#!/usr/bin/env python3
"""Validate the three built decks, including each actual clipboard payload.

Run with Python 3, beautifulsoup4 and Pillow. Notebook examples run separately
using --python in a temporary copy of the notebook directory layout.
"""
import argparse
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from decimal import Decimal, InvalidOperation
from functools import cache
from pathlib import Path
from urllib.parse import unquote, urlsplit
from urllib.request import urlopen

from bs4 import BeautifulSoup
from PIL import Image

import build_slides as B

ROOT = Path(__file__).resolve().parents[1]
UNITS = ([f"ch{n:02d}" for n in range(1, 9)], [f"ch{n:02d}" for n in range(9, 18)],
         [f"app{n}" for n in range(1, 9)])
KINDS = {"explain": ".fig img", "fig": ".fig img", "table": "table", "code": "pre.code",
         "versus": ".vs", "equation": ".eqbox .katex"}
NUM = re.compile(r"(?<![\d.a-zA-Z_])[-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
                 r"(?:[eE][+-]?\d+)?(?![\da-zA-Z_]|\.[\da-zA-Z_.])")
URL = re.compile(r"url\(\s*['\"]?([^)'\"\s]+)['\"]?\s*\)", re.I)
CHAPTER = re.compile(r"บท(?:ที่)?\s*(\d+)(?![\d.])")
DEGREE_RANGE = re.compile(r"(?<![\d.-])(\d+)\s*[-–]\s*(\d+)°")
SECTION_ID = r"(A?\d+\.\d+)(?![A-Za-z0-9_]|\.\d)"
REFERENCE = re.compile(r"สูตร\s*\((A?\d+\.\d+)\)|หัวข้อ\s*" + SECTION_ID)
RESULT_SOURCE = re.compile(
    r"(?:จาก|อ้างอิง(?:จาก)?|ที่มา|ผล(?:การทดลอง)?)\s*[:：]?\s*"
    r"(?:การทดลอง\s*)?(?:ใน\s*)?(?:โน้ตบุ๊ก\s*)?หัวข้อ\s*" + SECTION_ID
)
# In a symbolic expression such as t/2 the denominator is part of the formula.
SYMBOLIC_RATIO = re.compile(r"\b[A-Za-z_]\w*\s*/\s*\d+(?:\.\d+)?", re.ASCII)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, where, problem):
    if not ok:
        raise ValueError(f"{where} · {problem}")


def leaves(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from leaves(item)


def numbers(text):
    return {Decimal(word.replace(",", "").replace("−", "-")) for word in NUM.findall(text)}


def section_unit(number):
    chapter = number.split(".")[0]
    return "app" + chapter[1:] if chapter.startswith("A") else f"ch{int(chapter):02d}"


@cache
def cited_markdown(number):
    info = B.notebook_map().get(section_unit(number))
    if info is None:
        return ""
    return "\n".join("".join(c["source"]) for c in read_json(ROOT / info[0])["cells"]
                     if c["cell_type"] == "markdown")


def has_section(number):
    return re.search(r"^## " + re.escape(number) + r"(?=\s|:|$)", cited_markdown(number), re.M)


def numeric_problems(raw, source, source_numbers, units, *, code_post=False):
    problems = []

    def reference(match):
        formula, section = match.groups()
        if formula:
            valid = r"\tag{" + formula + "}" in cited_markdown(formula)
        else:
            valid = has_section(section)
        if not valid:
            problems.append(f"ไม่พบ {match[0]} ในโน้ตบุ๊กที่อ้าง")
        return " "

    def chapter(match):
        if f"ch{int(match[1]):02d}" not in units:
            problems.append(f"ไม่พบ {match[0]}")
        return " "

    def degrees(match):
        # Integer degree labels 0–359° describe the ticks in [0,360).
        lo, hi = map(int, match.groups())
        if hi >= lo and re.search(rf"\[\s*{lo}\s*,\s*{hi + 1}\s*\)", source):
            return " "
        return match[0]

    literals = B.PH.sub(" ", raw)
    literals = CHAPTER.sub(chapter, REFERENCE.sub(reference, literals))
    if code_post:
        # The result claims themselves are checked after executing the clipboard.
        literals = " ".join(SYMBOLIC_RATIO.findall(literals))
    missing = numbers(DEGREE_RANGE.sub(degrees, literals)) - source_numbers
    if missing:
        problems.append("เลขที่ไม่พบในโน้ตบุ๊ก " + ", ".join(map(str, sorted(missing))))
    return problems


@cache
def resource(path):
    require(path.exists(), path, "missing local target")
    if path.suffix.lower() in (".png", ".jpg", ".jpeg"):
        with Image.open(path) as img:
            img.load()


@cache
def stylesheet(url):
    with urlopen(url, timeout=20) as result:
        require(result.status == 200 and b"@font-face" in result.read(), url, "font stylesheet unavailable")


def audit_links(doc, path, counts, stats):
    def check(url, kind):
        dest = urlsplit(url)
        if dest.scheme == "data":
            header, payload = url.split(",", 1)
            require(";base64" in header and base64.b64decode(payload, validate=True), path, "invalid embedded resource")
            return
        if dest.scheme or dest.netloc:
            require(kind == "stylesheet" and dest.scheme == "https", path, f"unexpected external {url}")
            stylesheet(url)
            stats["remote stylesheets"] += 1
            return
        target = path.parent / unquote(dest.path) if dest.path else path
        resource(target)
        if target.is_dir():
            require(kind == "href" and dest.path.endswith("/"), path, f"expected a file at {url}")
        if dest.fragment:
            require(target.name in counts and dest.fragment.isdigit() and
                    1 <= int(dest.fragment) <= counts[target.name], path, f"invalid slide target {url}")
        stats[kind] += 1

    for tag in doc.select("[href], [src]"):
        if tag.name == "link" and "preconnect" in tag.get("rel", []):
            continue  # Origin hint, not a file.
        for attr in ("href", "src"):
            if tag.has_attr(attr):
                check(tag[attr], "stylesheet" if tag.name == "link" else attr)
    for tag in doc.select("style, [style]"):
        for url in URL.findall(tag.get("style", "") if tag.has_attr("style") else tag.get_text()):
            check(url, "css urls")


def post_literals(post):
    text = REFERENCE.sub(" ", B.PH.sub(" ", post))
    return numbers(SYMBOLIC_RATIO.sub(" ", CHAPTER.sub(" ", text)))


def run_code(copied, python, scratch, where, values, stats, problems, post, results):
    script = scratch / "clipboard.py"
    script.write_text(copied, encoding="utf-8")
    run = subprocess.run([python, str(script)], cwd=scratch / "week02/notebooks",
                         env={**os.environ, "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1"},
                         capture_output=True, text=True, timeout=180)
    stats["code runs"] += 1
    if run.returncode:
        problems.append(f"{where} · exit {run.returncode}: {run.stderr[-1500:]}")
        return
    printed = numbers(run.stdout)
    cited_units = {section_unit(n) for n in RESULT_SOURCE.findall(post) if has_section(n)}
    missing = []
    for key, shown, recorded in values:
        try:
            matched = any(Decimal(v.replace(",", "")) in printed for v in (shown, recorded))
        except InvalidOperation:
            matched = shown in run.stdout or recorded in run.stdout
        if matched:
            stats["stdout values"] += 1
        elif key.partition(".")[0] in cited_units:
            # shown was already resolved from this named key in this unit's results JSON.
            stats["cited values"] += 1
        else:
            missing.append(f"{key}={shown}")
    for value in sorted(post_literals(post)):
        if value in printed:
            stats["stdout literals"] += 1
        elif any(isinstance(v, (int, float)) and not isinstance(v, bool) and Decimal(str(v)) == value
                 for unit in cited_units for v in results.get(unit, {}).values()):
            stats["cited literals"] += 1
        else:
            missing.append(str(value))
    if missing:
        problems.append(f"{where} · {', '.join(missing)} · ขาด stdout หรือที่มาของค่าจากหัวข้อที่อ้างใน post"
                        f" · stdout = {run.stdout.strip() or '(empty)'}")


def check_unit(unit, models, sections, doc, args, scratch, results, stats, problems):
    nbs = B.notebook_map()
    B.E.MATH_ON[0] = True
    B.E.SL.clear()
    B.E.COPY_FULL.clear()
    B.unit(unit, nbs.get(unit))  # The built files must meet the current input schema too.
    if unit != "hw":
        href, _ = nbs[unit]
        nb_label = Path(href).name
        notebook = read_json(ROOT / href)
        source = "\n".join("".join(c["source"]) for c in notebook["cells"])
        source_numbers = numbers(source)
    for i, (s, page) in enumerate(zip(models, sections, strict=True), 1):
        where = f"slides/{unit}.json · หน้า {i}"
        kind = s["type"]
        require(page.select_one(KINDS[kind]), where, f"missing {kind} layout")
        if unit == "hw":
            key = s["nb"]
            if key == "all":
                href, label = "exercises/", "การบ้าน 6 ข้อ · exercises/"
            else:
                notebook = next((ROOT / "exercises").glob(key + "_*.ipynb"))
                href = label = notebook.relative_to(ROOT).as_posix()
        else:
            label = f"{nb_label} · หัวข้อ {s['sec']}"
        links = page.select("a.notebook-link")
        require(len(links) == 1 and links[0]["href"] == href and links[0].get_text() == label,
                where, "wrong Notebook link or section")
        stats["notebook buttons"] += 1
        runs = page.select("a.run-link")
        if "run" in s or (unit == "hw" and key != "all"):
            target = label if unit == "hw" else f"{nb_label} หัวข้อ {s['run']}"
            require(len(runs) == 1 and runs[0]["href"] == href and
                    runs[0].get_text() == f"▶ ลองรัน: {target}", where, "wrong run link")
        else:
            require(not runs, where, "unexpected run link")
        if "img" in s:
            require(page.select_one(".fig img")["src"] == B.img_path(unit, s["img"]), where, "wrong image")

        # Compare visible text (including TeX source) against the current unit, in order.
        expected_page = BeautifulSoup(B.E.slide_html(B.E.SL[i-1]), "html.parser")
        for fragment in (expected_page, page):
            for math in fragment.select(".katex"):
                annotation = math.select_one('annotation[encoding="application/x-tex"]')
                require(annotation, where, "missing KaTeX source")
                math.replace_with(annotation.get_text())
        for selector in (".tt", ".body"):
            require(page.select_one(selector).get_text() == expected_page.select_one(selector).get_text(),
                    where, f"{selector} differs from slides/{unit}.json")
        post_values = []
        for field, obj in s.items():
            if field in {"type", "sec", "run", "nb", "img", "code", "copy_code"}:
                continue
            for raw in leaves(obj):
                for match in B.PH.finditer(raw):
                    prefix, name, fmt = match.groups()
                    require(prefix in results and name in results[prefix], where, f"missing result {prefix}.{name}")
                    value = results[prefix][name]
                    recorded = str(value)
                    if fmt:
                        value = format(int(value) if fmt.endswith("d") else float(value), fmt)
                    elif isinstance(value, float):
                        value = f"{value:.4f}".rstrip("0").rstrip(".")
                    stats["HTML result references"] += 1
                    if field == "post" and kind == "code":
                        post_values.append((f"{prefix}.{name}", str(value), recorded))
                    require(str(value) in page.get_text(), where, f"missing results value {value}")
                if unit != "hw":
                    for issue in numeric_problems(raw, source, source_numbers, nbs,
                                                  code_post=field == "post" and kind == "code"):
                        problems.append(f"{where} · {field} · {raw} · {issue}")
        if kind == "code":
            buttons = page.select("pre.code button.copy[data-full]")
            require(len(buttons) == 1, where, "missing or duplicate copy button")
            target = buttons[0]["data-full"]
            hidden = doc.select(f"pre.full[id='{target}']")
            require(len(hidden) == 1, where, f"missing or duplicate copy target {target}")
            copied = hidden[0].get_text()
            shown = page.select_one("pre.code .t").get_text()
            require(copied == s["copy_code"] and shown == s["code"], where, "clipboard/display differs from JSON")
            require(all(line in copied.splitlines() for line in shown.splitlines() if line.strip()),
                    where, "displayed code absent from full copy")
            run_code(copied, args.python, scratch, where, post_values, stats, problems, s["post"], results)


def table_cells(slide):
    rows = []
    for row in slide.select("table tr"):
        cells = row.select("th,td")
        for cell in cells:
            for br in cell.select("br"):
                br.replace_with(", ")
        rows.append([cell.get_text().replace("\xa0", " ") for cell in cells])
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    default_py = "/workspace/week02_cv/.venv/bin/python"
    cli.add_argument("--python", default=default_py if Path(default_py).exists() else sys.executable)
    cli.add_argument("--literal-lines", action="store_true", help="ใช้การตรวจบรรทัดตรงตัว (เปิดเสมอ)")
    cli.add_argument("--nb-clean", type=Path, help="รองรับคำสั่งเดิม ปัจจุบันอ่าน .ipynb โดยตรง")
    args = cli.parse_args()
    B.E.load("README.md")
    manifest = read_json(ROOT / "slides/deck_manifest.json")
    decks = manifest["decks"]
    counts = {d["out"]: d["count"] for d in decks}
    require(sorted(counts) == sorted(p.name for p in ROOT.glob("week02_Part*_Slides.html")), "HTML", "unexpected file list")
    require([d["id"] for d in decks] == ["1", "2", "3"] and
            sum(counts.values()) == manifest["total_slides"], "manifest", "deck IDs or total")
    prefixes = {key for group in UNITS for key in group} | {"hw", "deck_manifest"}
    require(prefixes == {p.stem for p in (ROOT / "slides").glob("*.json")}, "slides", "unexpected or missing JSON")
    results = {p.stem: read_json(p) for p in (ROOT / "results").glob("*.json")}
    all_stats = Counter()
    problems = []
    with tempfile.TemporaryDirectory(prefix="week02-acceptance-") as tmp:
        scratch = Path(tmp)
        # Clipboard examples keep their normal relative paths, including video output.
        (scratch / "week02/notebooks").mkdir(parents=True)
        (scratch / "week02/images/results").mkdir(parents=True)
        (scratch / "images").symlink_to(ROOT.parent / "images", target_is_directory=True)
        (scratch / "week02/images/data").symlink_to(ROOT / "images/data", target_is_directory=True)
        for d, units in zip(decks, UNITS, strict=True):
            previous_problems = len(problems)
            path = ROOT / d["out"]
            stats = Counter()
            doc = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
            pages = doc.select("#deck > section.slide")
            require(len(pages) == d["count"] <= B.MAX_SLIDES_PER_DECK, path.name, "slide count")
            require(list(d["units"]) == units, path.name, "unit inventory")
            for page in (pages[0], pages[-1], doc.select_one("#ov")):
                switch = page.select_one("nav.deck-switcher")
                require(switch and [a["href"] for a in switch.select("a")] == [n + "#1" for n in counts] + ["README.md"],
                        path.name, "deck switcher")
            for i, page in enumerate(pages, 1):
                special = {"cover", "divider"}.intersection(page["class"])
                require(special or any(page.select_one(selector) for selector in KINDS.values()),
                        f"{path.name} · {i}", "text-only page")
            if d["id"] == "2":
                require("divider" in pages[1]["class"] and "ภาค C" in pages[1].get_text(), path.name, "part C divider")
            else:
                intro = "f26_week_roadmap" if d["id"] == "1" else "f27_app_pipeline"
                require(pages[1].select_one(f'img[src="images/slides/{intro}.jpg"]') and
                        3 <= len(pages[1].select(".stp")) <= 4, path.name, "intro image / steps")
            tables = len(doc.select("#deck table"))
            require(tables <= 4, path.name, f"{tables} tables")
            require(not any(tag.get_text() == "ตารางหลัก" for tag in doc.select(".hd .tag")), path.name, "table badge")
            audit_links(doc, path, counts, stats)
            occupied = set()
            for unit in units:
                slides = read_json(ROOT / "slides" / (unit + ".json"))
                entry = d["units"][unit]
                start = entry["start"] - 1
                require(4 <= len(slides) == entry["slides"] <= 9, unit, "unit size")
                positions = set(range(start, start + len(slides)))
                require(start >= 0 and not (positions & occupied), unit, "overlapping or invalid manifest range")
                occupied.update(positions)
                check_unit(unit, slides, pages[start:start + len(slides)], doc, args, scratch, results, stats, problems)
            if d["id"] == "3":
                start = d["hw_start"] - 1
                hw = read_json(ROOT / "slides/hw.json")
                count = d["hw_slides"]
                require(4 <= len(hw) == count <= 9 and start == max(occupied) + 1 and
                        start + count + 3 == len(pages), path.name, "homework start / count")
                check_unit("hw", hw, pages[start:start+count], doc, args, scratch, results, stats, problems)
                overview = B.table("ภาพรวมของการบ้าน", "ข้อ")
                expected_hw = table_cells(BeautifulSoup(B.E.table_html(overview), "html.parser"))
                require(table_cells(pages[start]) == expected_hw, path.name, "homework table")
                exercises = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "exercises").glob("hw[1-6]_*.ipynb"))
                require([(a["href"], a.get_text()) for a in pages[start].select("td a")] ==
                        [(href, Path(href).name) for href in exercises], path.name, "exercise filenames / links")
                require(any(s["nb"] == "hw1" and s.get("img", "").startswith("hw1_") for s in hw),
                        path.name, "missing illustrated exercise 1")
                choices = B.table("เลือกเทคนิคตามโจทย์", "ถ้าโจทย์")
                keep = [i for i, head in enumerate(choices["head"]) if head != "สไลด์ชุด"]
                expected = [[row[i].replace("`", "") for i in keep] for row in [choices["head"], *choices["rows"]]]
                require(table_cells(pages[-3]) == expected, path.name, "technique table")
                require(pages[-2].select_one('img[src="images/slides/f28_classical_limits.jpg"]') and
                        3 <= len(pages[-2].select(".stp")) <= 4, path.name, "limits image / steps")
            else:
                require("hw_start" not in d, path.name, "unexpected homework")
            # Check both clipboard payloads. Execute only the Python version check.
            if d["id"] == "1":
                setup = pages[1].select(".setup pre.code")
                require(len(setup) == 2 and "divider" in pages[2]["class"] and "ภาค A" in pages[2].get_text(),
                        path.name, "merged setup / part A divider")
                for block, lang in zip(setup, ("bash", "python"), strict=True):
                    source = B.E.codes("การเตรียมเครื่อง", lang)[0]["text"]
                    require(block.select_one(".t").get_text() == source and
                            len(block.select("button.copy:not([data-full])")) == 1, path.name, "setup clipboard")
                    if lang == "python":
                        run_code(source, args.python, scratch, path.name, [], stats, problems, "", results)
                        stats["setup Python runs"] += 1
            require(len(doc.select("pre.code button.copy:not([data-full])")) == (2 if d["id"] == "1" else 0),
                    path.name, "unexpected fallback copy")
            targets_html = [b["data-full"] for b in doc.select(".copy[data-full]")]
            require(len(targets_html) == len(set(targets_html)) and
                    sorted(targets_html) == sorted(b["id"] for b in doc.select("pre.full")) and
                    len(targets_html) == stats["code runs"] - stats["setup Python runs"], path.name, "orphan or untested copy")
            stats.update(slides=len(pages), tables=tables)
            all_stats.update(stats)
            status = "PASS" if len(problems) == previous_problems else "FAIL"
            print(f"{status} {path.name}: {dict(stats)}", flush=True)
    for problem in problems:
        print("FAIL", problem)
    print("FAIL" if problems else "PASS", dict(all_stats), flush=True)
    return int(bool(problems))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError, IndexError, StopIteration, subprocess.SubprocessError) as exc:
        sys.exit(f"FAIL {exc}")
