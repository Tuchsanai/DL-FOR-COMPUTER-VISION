#!/usr/bin/env python3
"""Validate the three built decks, including each actual clipboard payload.

Run with Python 3, beautifulsoup4 and Pillow. Notebook examples run separately
using --python from the notebooks directory, independently of this process.
"""
import argparse
import ast
import base64
import io
import json
import os
import operator
import re
import subprocess
import sys
import tempfile
import tokenize
from collections import Counter
from decimal import Decimal
from functools import cache
from pathlib import Path
from urllib.parse import unquote, urlsplit
from urllib.request import urlopen

from bs4 import BeautifulSoup
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PLAN = ((10, 10, 11, 10, 10, 10, 9, 9), (9, 10, 10, 9, 11, 8, 10, 10, 8), (6, 7, 7, 7, 7, 6, 8, 7))
UNITS = ([f"ch{n:02d}" for n in range(1, 9)], [f"ch{n:02d}" for n in range(9, 18)],
         [f"app{n}" for n in range(1, 9)])
KINDS = {"explain": ".fig img", "fig": ".fig img", "table": "table", "code": "pre.code",
         "versus": ".vs", "equation": ".eqbox .katex"}
REF = re.compile(r"\{\{\s*(\w+)\.(\w+)(?::([^}]+))?\s*}}")
API = re.compile(r"\b(?:cv2|np)\.[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*|\bdef [A-Za-z_]\w*")
NUM = re.compile(r"(?<![\d.a-zA-Z_])[-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\d.a-zA-Z_])")
URL = re.compile(r"url\(\s*['\"]?([^)'\"\s]+)['\"]?\s*\)", re.I)
BANNED = {"ch01": ("cv2.resize", "INTER_AREA"), "ch02": ("cv2.absdiff",),
          "ch04": ("COLOR_HSV2BGR_FULL", "cv2.bitwise_or"), "ch07": ("cv2.arrowedLine", "7 รูปทรง"),
          "ch08": ("cv2.threshold",), "ch09": ("IMREAD_GRAYSCALE",), "ch12": ("IMREAD_GRAYSCALE",),
          "ch15": ("159.66",), "ch16": ("NORM_HAMMING2",), "app5": ("img[:800, :]",),
          "app3": ("1,222",), "app8": ("warpPerspective", "CLAHE"), "app1": ("watershed", "solidity"),
          "app6": ("watershed", "solidity")}

# Blueprint requirements for each displayed code excerpt, in lesson order.
# The 20-line exceptions explicitly permitted by the plan are checked against the full copy below.
CORE = {
    "ch01": ("cv2.imread .shape .dtype .size .nbytes os.path.getsize", "reduce_bits np.zeros_like np.repeat"),
    "ch02": ("cv2.IMREAD_GRAYSCALE cv2.IMREAD_UNCHANGED cv2.IMREAD_REDUCED_COLOR_2 load",
             "cv2.imwrite cv2.IMWRITE_JPEG_QUALITY cv2.imencode cv2.imdecode cv2.PSNR",
             "np.fromfile cv2.imdecode cv2.imencode .tofile"),
    "ch03": ("cv2.split cv2.merge cv2.add cv2.subtract np.clip cv2.absdiff",
             "adjust gamma_lut cv2.LUT cv2.normalize cv2.NORM_MINMAX cv2.addWeighted cv2.convertScaleAbs"),
    "ch04": ("cv2.COLOR_BGR2HSV cv2.COLOR_BGR2Lab cv2.COLOR_BGR2YCrCb cv2.split cv2.inRange red_low red_high",),
    "ch05": ("cv2.calcHist .ravel np.percentile mask_sky",
             "cv2.createCLAHE .apply cv2.COLOR_BGR2Lab cv2.COLOR_Lab2BGR hs_hist cv2.normalize cv2.NORM_L1 cv2.compareHist cv2.HISTCMP_CORREL"),
    "ch06": ("resize_keep_aspect letterbox cv2.resize cv2.flip cv2.rotate cv2.ROTATE_90_CLOCKWISE",
             "rotate_bound cv2.getRotationMatrix2D cv2.warpAffine cv2.getAffineTransform cv2.getPerspectiveTransform cv2.warpPerspective np.float32"),
    "ch07": ("cv2.line cv2.rectangle cv2.circle cv2.ellipse cv2.polylines cv2.fillPoly",
             "put_thai_text Image.fromarray ImageDraw.Draw ImageFont.truetype draw.text cv2.FontFace cv2.putText",
             "draw_detection cv2.getTextSize cv2.rectangle cv2.putText luma"),
    "ch08": ("cv2.circle cv2.bitwise_and cv2.inRange cv2.bitwise_or cv2.bitwise_not",
             "overlay_logo cv2.inRange cv2.bitwise_not cv2.bitwise_and cv2.bitwise_or"),
    "ch09": ("cv2.threshold cv2.THRESH_BINARY cv2.THRESH_BINARY_INV cv2.THRESH_TRUNC cv2.THRESH_TOZERO cv2.THRESH_TOZERO_INV cv2.THRESH_OTSU cv2.THRESH_TRIANGLE otsu_numpy",
             "cv2.adaptiveThreshold cv2.ADAPTIVE_THRESH_MEAN_C cv2.ADAPTIVE_THRESH_GAUSSIAN_C cv2.THRESH_BINARY"),
    "ch10": ("cv2.filter2D cv2.CV_32F cv2.flip cv2.copyMakeBorder cv2.BORDER_REFLECT_101 cv2.getGaussianKernel cv2.sepFilter2D cv2.GaussianBlur cv2.addWeighted",
             "cv2.blur cv2.GaussianBlur cv2.medianBlur cv2.bilateralFilter cv2.PSNR"),
    "ch11": ("cv2.Sobel cv2.CV_64F cv2.magnitude cv2.phase cv2.convertScaleAbs cv2.Scharr cv2.Laplacian cv2.GaussianBlur",
             "cv2.GaussianBlur cv2.Canny L2gradient cv2.countNonZero cv2.threshold cv2.THRESH_OTSU"),
    "ch12": ("cv2.getStructuringElement cv2.MORPH_RECT cv2.MORPH_ELLIPSE cv2.MORPH_CROSS cv2.erode cv2.dilate",
             "cv2.morphologyEx cv2.MORPH_OPEN cv2.MORPH_CLOSE cv2.MORPH_GRADIENT cv2.MORPH_TOPHAT cv2.MORPH_BLACKHAT cv2.MORPH_HITMISS cv2.threshold cv2.THRESH_BINARY cv2.THRESH_OTSU"),
    "ch13": ("cv2.threshold cv2.findContours cv2.RETR_EXTERNAL cv2.RETR_TREE cv2.contourArea cv2.arcLength cv2.boundingRect cv2.moments cv2.approxPolyDP cv2.drawContours",
             "cv2.boundingRect cv2.minAreaRect cv2.boxPoints cv2.minEnclosingCircle cv2.convexHull cv2.convexityDefects",
             "cv2.HuMoments cv2.moments cv2.matchShapes cv2.CONTOURS_MATCH_I1 cv2.connectedComponentsWithStats cv2.CC_STAT_AREA"),
    "ch14": ("cv2.Canny cv2.HoughLines cv2.HoughLinesP cv2.line", "cv2.GaussianBlur cv2.HoughCircles cv2.HOUGH_GRADIENT np.round cv2.circle"),
    "ch15": ("cv2.distanceTransform cv2.DIST_L2 cv2.threshold cv2.dilate cv2.subtract cv2.connectedComponents cv2.watershed",
             "cv2.grabCut cv2.GC_INIT_WITH_RECT cv2.GC_FGD cv2.GC_PR_FGD cv2.GC_BGD cv2.GC_INIT_WITH_MASK",
             "np.zeros cv2.floodFill cv2.FLOODFILL_FIXED_RANGE flags_fixed flags_float",
             "np.float32 cv2.TERM_CRITERIA_EPS cv2.TERM_CRITERIA_MAX_ITER cv2.setRNGSeed cv2.kmeans cv2.KMEANS_PP_CENTERS cv2.PSNR"),
    "ch16": ("cv2.cornerHarris np.float32 cv2.goodFeaturesToTrack",
             "cv2.ORB_create orb.detectAndCompute cv2.drawKeypoints cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS",
             "cv2.BFMatcher cv2.NORM_HAMMING .knnMatch cv2.findHomography cv2.RANSAC cv2.perspectiveTransform",
             "cv2.matchTemplate cv2.TM_CCOEFF_NORMED cv2.minMaxLoc nms_match"),
    "ch17": ("cv2.VideoWriter_fourcc cv2.VideoWriter .write .release cv2.VideoCapture cv2.CAP_PROP_FRAME_COUNT cv2.CAP_PROP_FPS .read",
             "cv2.absdiff cv2.threshold cv2.createBackgroundSubtractorMOG2 .apply cv2.morphologyEx cv2.MORPH_OPEN cv2.MORPH_CLOSE cv2.connectedComponentsWithStats"),
    "app1": ("cv2.cvtColor cv2.COLOR_BGR2HSV cv2.inRange cv2.bitwise_or cv2.getStructuringElement cv2.MORPH_ELLIPSE cv2.morphologyEx cv2.findContours cv2.contourArea cv2.boundingRect cv2.bitwise_and",),
    "app2": ("cv2.GaussianBlur cv2.Canny cv2.dilate cv2.findContours cv2.RETR_LIST cv2.CHAIN_APPROX_SIMPLE cv2.arcLength cv2.approxPolyDP cv2.contourArea order_points",
             "run_scanner_pipeline order_points w_out h_out cv2.getPerspectiveTransform cv2.warpPerspective cv2.adaptiveThreshold"),
    "app3": ("run_text_pipeline cv2.threshold cv2.connectedComponentsWithStats cv2.morphologyEx cv2.MORPH_CLOSE cv2.findContours cv2.boundingRect cv2.bitwise_not",),
    "app4": ("run_egg_pipeline cv2.COLOR_BGR2LAB cv2.threshold cv2.THRESH_OTSU cv2.morphologyEx cv2.erode cv2.MORPH_BLACKHAT cv2.bitwise_and cv2.Canny cv2.arcLength",),
    "app5": ("cv2.GaussianBlur cv2.HoughCircles cv2.HOUGH_GRADIENT .mean cv2.cvtColor cv2.setRNGSeed cv2.kmeans cv2.KMEANS_PP_CENTERS np.arctan2 hue_to_name",),
    "app6": ("cv2.cvtColor cv2.COLOR_BGR2YCrCb cv2.inRange cv2.MORPH_ELLIPSE cv2.MORPH_CLOSE cv2.MORPH_OPEN cv2.bitwise_and cv2.findContours cv2.RETR_CCOMP",
             "count_fingers_from_mask cv2.findContours cv2.convexHull cv2.convexityDefects np.linalg.norm np.clip math.acos"),
    "app7": ("cv2.inRange cv2.morphologyEx cv2.findContours cv2.drawContours cv2.GaussianBlur cv2.HoughCircles frac_w frac_b",
             "clean_shirt_mask cv2.MORPH_OPEN cv2.MORPH_CLOSE extract_boxes cv2.inRange cv2.bitwise_or min_area"),
    "app8": ("make_road_roi_mask cv2.fillPoly cv2.GaussianBlur cv2.Canny cv2.bitwise_and",
             "detect_and_average_lanes cv2.HoughLinesP left_segs right_segs center_segs rejected_segs weighted_line np.average cv2.addWeighted"),
}
# Numerical evidence for comparative lesson titles (in worksheet/page order).
CLAIMS = {
    "ch02": {6: ["35 < jpeg_q70_psnr", "jpeg_q70_kb < raw_kb"], 10: ["mask_png_unique_values < mask_jpeg_unique_values"]},
    "ch03": {3: ["ms_index_view < ms_split"], 8: ["shadow_mean_original < gamma_0p5_shadow_mean", "ms_gamma_lut < ms_gamma_pow"]},
    "ch04": {1: ["gray_pure_red < gray_pure_green", "gray_pure_blue < gray_pure_green"],
             9: ["iou_hsv_v100_x03 < iou_hsv_v30_x03"], 10: ["skin_iou_hsv < skin_iou_ycrcb"]},
    "ch05": {3: ["ms_calchist < ms_bincount", "ms_calchist < ms_nphistogram"],
             5: ["eq_low_levels_after <= eq_low_levels_before"], 6: ["scan_paper_gap_clahe < scan_paper_gap_orig < scan_paper_gap_eq"],
             8: ["color_shift_lab_l < color_shift_per_channel"]},
    "ch10": {3: ["ms_sepfilter_9x9 < ms_filter2d_9x9"], 9: ["ms_gaussian_k5 < ms_bilateral_k5",
             "edge_keep_mean_k5 < edge_keep_bilateral_k5", "edge_keep_gaussian_k5 < edge_keep_bilateral_k5",
             "edge_keep_median_k5 < edge_keep_bilateral_k5"]},
    "ch11": {5: ["ring_err_scharr_mean < ring_err_sobel3_mean"], 9: ["canny_l100_h300 < canny_l25_h100"],
             10: ["blur_noisy_s1_sky_pct < blur_noisy_s0_sky_pct", "blur_noisy_s3_edges < blur_noisy_s1_edges"]},
    "ch12": {5: ["iou_salt < iou_salt_open", "iou_pepper < iou_pepper_close"],
             9: ["pitfall_open3_lost_pct < pitfall_open5_lost_pct < pitfall_open7_lost_pct"]},
    "ch13": {6: ["banana_bbox_fill < banana_minrect_fill"]},
    "ch15": {3: ["coins_plain_contour_count < coins_watershed_count == coins_true_count"],
             5: ["karate_heldout_bg_fp_refined < karate_heldout_bg_fp_rect"]},
    "ch16": {6: ["taj_good_matches < taj_raw_matches"], 10: ["game0_det_070 == game0_yellow_total_gt",
             "game0_max_065x < 0.70", "game0_max_135x < 0.70"]},
    "ch17": {6: ["mog2_all_mean_iou < mog2_fg_mean_iou < mog2_clean_mean_iou"], 7: ["mog2_f20_iou < mog2_f35_iou"]},
    "app2": {5: ["otsu_black_pct < adaptive_black_pct"]},
    "app3": {6: ["failure_open5_roi_px < fail_base_roi_px"]},
    "app4": {6: ["failure_gray_egg_px < egg_mask_px", "canny_raw_edge_px < failure_no_erode_edge_px"]},
    "app5": {6: ["n_fail_high_param2 < n_total < n_fail_param2_12_only"], 7: ["n_fail_dark04 < n_fail_dark04_p1_32 == n_total"]},
    "app6": {1: ["hand00_hsv_skin_px < hand00_ycrcb_skin_px"], 4: ["hand_valid_defects < hand_raw_defects"],
             6: ["fail_zero_finger_est == fail_one_finger_est"]},
    "app8": {5: ["day_total_lines < day_no_roi_lines"], 7: ["day_roi_edge_px < shadow_roi_edge_px", "shadow_rejected_lines < shadow_total_lines"]},
    "hw3": {4: ["count_total_baseline < count_total_detected == 7"]},
    "hw4": {5: ["filtered_text_components < raw_white_components"]},
}


def check_comparisons(prefix, index, results, where):
    comparisons = {"<": operator.lt, "<=": operator.le, "==": operator.eq}
    count = 0
    for claim in CLAIMS.get(prefix, {}).get(index, ()):
        words = claim.split()
        values = [results[w] if w in results else float(w) for w in words[::2]]
        for left, symbol, right in zip(values[:-1], words[1::2], values[1:], strict=True):
            require(comparisons[symbol](left, right), where, f"results contradict {claim}")
            count += 1
    if prefix == "ch15" and index == 9:
        psnr = [results[f"kmeans_k{k}_psnr"] for k in (2, 4, 8, 16)]
        require(all(3 <= b - a <= 4 for a, b in zip(psnr, psnr[1:])), where, "PSNR gain per doubling")
        count += 3
    if prefix == "hw1" and index == 2:
        require(results["lap_var_emboss_50"] / results["lap_var_blur_50"] >= 20, where, "sharpness ratio")
        count += 1
    return count


FULL_CORE = {
    ("ch06", 1): "def letterbox(", ("ch09", 1): "def otsu_numpy(", ("ch10", 2): "def add_gaussian_noise( def add_salt_pepper(",
    ("ch13", 1): "def classify(", ("ch16", 2): "cv2.getRotationMatrix2D cv2.warpPerspective",
    ("app1", 1): "color_specs", ("app5", 1): "def hue_to_name(", ("app8", 2): "cv2.fillPoly cv2.line",
}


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


def statements(code):
    """Logical Python lines. Visual wrapping, indentation and comments carry no operands."""
    skip = {tokenize.INDENT, tokenize.DEDENT, tokenize.NL, tokenize.COMMENT, tokenize.ENDMARKER}
    line = []
    for token in tokenize.generate_tokens(io.StringIO(code).readline):
        if token.type == tokenize.NEWLINE:
            if line:
                yield tuple(line)
                line = []
        elif token.type not in skip:
            line.append(token.string)


def numbers(text):
    return {Decimal(word.replace(",", "").replace("−", "-")) for word in NUM.findall(text)}


def has_value(text, value):
    # A comma between adjacent integers in a tuple is not a thousands separator.
    text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
    return re.search(r"(?<![\d.−-])" + re.escape(value.replace(",", "")) + r"(?:\.0+)?(?![\d.])", text) is not None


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


def verify_source(unit, index, cells, shown, copied, where, stats, literal_failures):
    source = {stmt for cell in cells if cell["cell_type"] == "code"
              for stmt in statements("".join(cell["source"]))}
    if unit == "ch02" and index == 9:
        # C39 gives a Markdown writing template. Instantiate its encoder from C23.
        text = "\n".join("".join(c["source"]) for c in cells)
        template = re.search(r'cv2\.imencode\(\.\.\.\)\[1\]\.tofile\(path\)', text)
        encoder = re.search(r'^_, png_buf = cv2\.imencode\((.+)\)$', text, re.M)
        require(template and encoder, where, "Unicode-path example lost its source")
        source.update(statements(template[0].replace("...", encoder[1])))
    source_lines = {line.strip() for cell in cells for line in "".join(cell["source"]).splitlines()}
    for line_no, line in enumerate(shown.splitlines(), 1):
        line = line.strip()
        if line and not line.startswith("#"):
            stats["display lines"] += 1
            if line in source_lines:
                stats["verbatim lines"] += 1
            elif line.startswith(("print(", "import ", "from ")):
                stats["summary/import lines"] += 1
            else:
                stats["reformatted/template lines"] += 1
                if literal_failures is not None:
                    literal_failures.append(f"{where} · บรรทัด {line_no} · {line} · ไม่ตรงบรรทัดต้นฉบับ")
    full = set(statements(copied))
    for statement in statements(shown):
        if statement[0] not in ("import", "from", "print"):
            require(statement in source, where, f"absent from cited cells: {' '.join(statement)}")
        require(statement in full, where, f"absent from full copy: {' '.join(statement)}")
        stats["shown statements"] += 1


def run_code(copied, python, scratch, where, values, stats):
    script = scratch / "clipboard.py"
    script.write_text(copied, encoding="utf-8")
    run = subprocess.run([python, str(script)], cwd=ROOT / "notebooks",
                         env={**os.environ, "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1"},
                         capture_output=True, text=True, timeout=180)
    require(run.returncode == 0, where, f"exit {run.returncode}: {run.stderr[-1500:]}")
    for value in values:
        require(has_value(run.stdout, value), where, f"{value} missing from stdout: {run.stdout[-1000:]}")
    stats["code runs"] += 1
    stats["stdout values"] += len(values)


def check_unit(unit, models, sections, doc, args, scratch, results, stats):
    homework = unit == "hw"
    if not homework:
        notebook = next((ROOT / "notebooks").glob(unit.removeprefix("ch") + "_*.ipynb"))
        cells = read_json(notebook)["cells"]
        clean_file = args.nb_clean / notebook.with_suffix(".md").name
        clean = clean_file.read_text(encoding="utf-8") if clean_file.exists() else "\n".join("".join(c["source"]) for c in cells)
        allowed = set(API.findall(clean))
    copies = 0
    distinct = set()
    for i, (s, page) in enumerate(zip(models, sections, strict=True), 1):
        where = f"slides/{unit}.json · หน้า {i}"
        kind = s["type"]
        require(kind in KINDS and page.select_one(KINDS[kind]), where, f"missing {kind} layout")
        raw = json.dumps(s, ensure_ascii=False)
        require(all(word.lower() not in raw.lower() for word in BANNED.get(unit, ())), where, "prohibited term")
        if homework:
            key = s.get("nb")
            require(key == (f"hw{i-1}" if i > 1 else None), where, "wrong homework order or nb")
            if key:
                notebook = next((ROOT / "exercises").glob(key + "_*.ipynb"))
                sol = next((ROOT / "solutions").glob(key + "_*.ipynb"))
                cells = read_json(sol)["cells"]
        else:
            key = unit
            # Search decoded fields separately (an escaped newline is not part of a Python identifier).
            names = {name for v in s.values() for field in leaves(v) for name in API.findall(field)}
            require(names <= allowed, where, f"names absent from nb_clean: {sorted(names - allowed)}")
            stats["cv2 names by slide"] += sum(name.startswith("cv2.") for name in names)
        link = page.select("a.notebook-link")
        if key:
            require(len(link) == 1 and link[0]["href"] == notebook.relative_to(ROOT).as_posix(), where, "wrong Notebook")
            if homework:
                require(link[0].get_text() == f"โจทย์การบ้านข้อ {i-1}", where, "incorrect homework button")
            cell_ids = re.findall(r"\bC(\d+)", s["src"])
            require(cell_ids, where, "missing cell citations")
            cited = [cells[int(n)] for n in cell_ids]
            source = "\n".join("".join(c["source"]) for c in cited)
            stats["notebook buttons"] += 1
        else:
            require(not link, where, "unexpected Notebook button")
            source = ""
        if homework:
            part = "homework" if key else "hw_intro"
            source += (ROOT / "readme_parts" / (part + ".md")).read_text(encoding="utf-8")
        require(s["src"] not in page.get_text(), where, "visible src metadata")
        if key:
            stats["result comparisons"] += check_comparisons(key, i, results[key], where)
        # Keep the original TeX when checking prose that includes inline math.
        for math in page.select(".katex"):
            annotation = math.select_one('annotation[encoding="application/x-tex"]')
            require(annotation, where, "missing KaTeX source")
            math.replace_with("$" + annotation.get_text() + "$")
        values = []
        source_numbers = numbers(source)

        def substitute(match):
            prefix, name, fmt = match.groups()
            require(prefix == key and name in results[prefix], where, f"wrong reference {prefix}.{name}")
            val = results[prefix][name]
            if fmt:
                expected = format(int(val) if fmt.endswith("d") else float(val), fmt)
            else:
                expected = f"{val:.4f}".rstrip("0").rstrip(".") if isinstance(val, float) else str(val)
            values.append(expected)
            distinct.add((prefix, name))
            return expected

        for field, obj in s.items():
            if field in ("src", "nb", "img", "type", "code", "copy_code"):
                continue
            for position, text in enumerate(leaves(obj)):
                require("{{" not in REF.sub("", text), where, "invalid placeholder")
                if REF.search(text):
                    expected_text = REF.sub(substitute, text).replace("**", "").replace("`", "")
                    selector = {"title": ".tt", "post": ".note > span:last-child",
                                "steps": ".stp > span:last-child", "rows": "tbody td", "head": "thead th",
                                "bad": ".sidebox.bad > *", "good": ".sidebox.good > *"}
                    if field in selector:
                        actual = page.select(selector[field])[position].get_text()
                        require(actual == expected_text, where, f"{field}: {actual!r} != {expected_text!r}")
                    else:
                        require(expected_text in page.get_text(), where, f"unrendered {field}: {expected_text}")
                literal = numbers(REF.sub(" ", text))
                missing = literal - source_numbers
                require(not missing, where, f"literal(s) absent from cited cells / README: {missing}")
        stats["HTML result references"] += len(values)
        if kind != "code":
            continue
        target = page.select_one(".copy")["data-full"]
        hidden = doc.select(f"pre.full[id='{target}']")
        require(len(hidden) == 1, where, f"missing or duplicate copy target {target}")
        copied = hidden[0].get_text()
        shown = page.select_one("pre.code .t").get_text()
        require(copied == s["copy_code"] and shown == s["code"], where, "HTML differs from JSON")
        require(1 <= len(shown.splitlines()) <= 20 and max(map(len, shown.splitlines())) <= 88, where, "display size")
        verify_source(unit, i, cited, shown, copied, where, stats, args.literal_failures)
        if unit == "ch15" and "cv2.DIST_MASK_PRECISE" in copied:
            for node in ast.walk(ast.parse(copied)):
                if isinstance(node, ast.Call) and ast.unparse(node.func) == "cv2.distanceTransform":
                    if any(ast.unparse(arg) == "cv2.DIST_MASK_PRECISE" for arg in node.args):
                        require(ast.unparse(node.args[0]) == "circle", where, "precise distance applied outside the test circle")
        for word in CORE[unit][copies].split():
            require(re.search(re.escape(word) + r"(?![A-Za-z_0-9])", shown), where, f"required in displayed code: {word}")
        copies += 1
        for word in FULL_CORE.get((unit, copies), "").split():
            require(word in copied, where, f"required in full copy: {word}")
        run_code(copied, args.python, scratch, where, values, stats)
    if not homework:
        require(len(distinct) >= 5 and copies == len(CORE[unit]), unit, "missing values or code pages")


def readme_table(part, header):
    section = (ROOT / "readme_parts" / part).read_text(encoding="utf-8").split("| " + header, 1)[1]
    lines = ("| " + header + section).split("\n\n", 1)[0].splitlines()
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in (lines[:1] + lines[2:])]


def table_cells(slide):
    return [[cell.get_text() for cell in row.select("th,td")] for row in slide.select("table tr")]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    default_py = "/workspace/week02_cv/.venv/bin/python"
    cli.add_argument("--python", default=default_py if Path(default_py).exists() else sys.executable)
    cli.add_argument("--nb-clean", type=Path, default=ROOT.parents[1] / "nb_clean")
    cli.add_argument("--literal-lines", action="store_true",
                     help="also fail on physical source lines rewrapped for the 88-character limit")
    args = cli.parse_args()
    args.literal_failures = [] if args.literal_lines else None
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
    with tempfile.TemporaryDirectory(prefix="week02-acceptance-") as tmp:
        scratch = Path(tmp)
        for d, units, targets in zip(decks, UNITS, PLAN, strict=True):
            path = ROOT / d["out"]
            stats = Counter()
            doc = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
            pages = doc.select("#deck > section.slide")
            require(len(pages) == d["count"] <= 95, path.name, "slide count")
            require(list(d["units"]) == units, path.name, "unit inventory")
            for page in (pages[0], pages[-1], doc.select_one("#ov")):
                switch = page.select_one("nav.deck-switcher")
                require(switch and [a["href"] for a in switch.select("a")] == [n + "#1" for n in counts] + ["README.md"],
                        path.name, "deck switcher")
            for i, page in enumerate(pages, 1):
                special = {"cover", "divider"}.intersection(page["class"])
                require(special or any(page.select_one(selector) for selector in KINDS.values()),
                        f"{path.name} · {i}", "text-only page")
            intro = ("n20_week02_roadmap", "n21_deck2_roadmap", "n22_app_pipeline_map")[int(d["id"]) - 1]
            require(pages[1].select_one(f'img[src="images/slides/{intro}.jpg"]') and len(pages[1].select(".stp")) == 4,
                    path.name, "intro image / steps")
            tables = len(doc.select("#deck table"))
            require(tables <= 4, path.name, f"{tables} tables")
            audit_links(doc, path, counts, stats)
            occupied = set()
            for unit, target in zip(units, targets, strict=True):
                slides = read_json(ROOT / "slides" / (unit + ".json"))
                entry = d["units"][unit]
                start = entry["start"] - 1
                require(len(slides) == entry["slides"] and abs(len(slides) - target) <= 1, unit, "unit size")
                positions = set(range(start, start + len(slides)))
                require(start >= 0 and not (positions & occupied), unit, "overlapping or invalid manifest range")
                occupied.update(positions)
                check_unit(unit, slides, pages[start:start + len(slides)], doc, args, scratch, results, stats)
            if d["id"] == "3":
                start = d["hw_start"] - 1
                hw = read_json(ROOT / "slides/hw.json")
                require(len(hw) == 7 and start == max(occupied) + 1 and start + 10 == len(pages), path.name, "homework start")
                check_unit("hw", hw, pages[start:start+7], doc, args, scratch, results, stats)
                require(table_cells(pages[start]) == readme_table("hw_intro.md", "ข้อ |"), path.name, "homework table")
                choices = readme_table("99_closing.md", "ถ้าโจทย์คือ")
                expected = [[row[i].replace("`", "") for i in (0, 1, 2, 4)] for row in choices]
                for row in expected[1:]:
                    if row[2] in ("4, 8", "6, 13"):
                        row[2] = row[2].replace(" ", "\u00a0")
                require(table_cells(pages[-3]) == expected, path.name, "technique table")
                require(pages[-2].select_one('img[src="images/slides/n24_classical_limits.jpg"]') and
                        len(pages[-2].select(".stp")) == 4, path.name, "limits image / steps")
            else:
                require("hw_start" not in d, path.name, "unexpected homework")
            # Includes the unchanged preparation slide, whose button copies the visible text.
            for page in pages:
                for button in page.select("pre.code button.copy:not([data-full])"):
                    require(d["id"] == "1" and page is pages[2], path.name, "unexpected fallback copy")
                    run_code(button.parent.select_one(".t").get_text(), args.python, scratch, path.name, [], stats)
                    stats["setup copies"] += 1
            targets_html = [b["data-full"] for b in doc.select(".copy[data-full]")]
            require(len(targets_html) == len(set(targets_html)) and
                    sorted(targets_html) == sorted(b["id"] for b in doc.select("pre.full")) and
                    len(targets_html) == stats["code runs"] - stats["setup copies"], path.name, "orphan or untested copy")
            stats.update(slides=len(pages), tables=tables)
            all_stats.update(stats)
            print(f"{path.name}: {dict(stats)}", flush=True)
    subprocess.run([sys.executable, str(ROOT / "tools/build_readme.py")], cwd=ROOT, check=True)
    if args.literal_failures:
        raise ValueError("\n".join(args.literal_failures) + f"\n{len(args.literal_failures)} non-verbatim lines")
    print("PASS", dict(all_stats), flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, IndexError, StopIteration, subprocess.SubprocessError) as exc:
        sys.exit(f"FAIL {exc}")
