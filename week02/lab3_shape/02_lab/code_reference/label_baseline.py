"""label_baseline.py - ลองอ่านป้าย challenge/label_tilted.png ด้วยวิธีของขั้นที่ 10 และ 11 โดยไม่แก้วิธี

วิธีรัน (รันจากโฟลเดอร์ 02_lab ใน container):
    python code/label_baseline.py

ผลที่ได้ (โฟลเดอร์ results/):
    15_label_baseline.png   กรอบของตัวอักษรที่ตัดได้ (สีตามบรรทัดที่ DBSCAN พบ)
    15_label_baseline.json  ตัวเลขทั้งหมด
"""
import json
import os
import sys

import cv2
import numpy as np
from sklearn.cluster import DBSCAN

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ocr  # noqa: E402  ใช้ฟังก์ชันของขั้นที่ 11 ซ้ำ

LAB_DIR = os.path.normpath(os.path.join(HERE, ".."))
IMAGE_PATH = os.path.join(LAB_DIR, "challenge", "label_tilted.png")
RESULTS_DIR = os.path.join(LAB_DIR, "results")

TRUTH = ["Parcel48217ZoneB7", "Lot2569RackQ3Row14", "Net1250gBox96of300", "Bangkok10520ThabRoad"]
EPS_Y, MIN_SAMPLES = 20, 3
MIN_AREA = 15
COLORS = [(0, 0, 255), (0, 160, 0), (255, 0, 0), (0, 140, 255), (200, 0, 200),
          (180, 130, 0), (0, 0, 130), (0, 200, 200), (130, 0, 60), (90, 90, 90)]


def find_pieces(gray):
    """แบ่งขาวดำแบบขั้นที่ 11: adaptive Gaussian 31/20 ตัวหนังสือขาว ลบชิ้นที่เล็กกว่า 15 พิกเซล"""
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 31, 20)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    stats, centroids = np.asarray(stats), np.asarray(centroids)
    pieces = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < MIN_AREA:
            continue
        x, y = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
        w, h = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
        pieces.append({"ids": [i], "box": [x, y, x + w, y + h], "cy": float(centroids[i, 1])})
    return labels, pieces


def find_lines(cy):
    """หาบรรทัดแบบขั้นที่ 10: DBSCAN 1 มิติบนพิกัด y เรียงบนลงล่าง (-1 = ไม่เข้ากลุ่ม)"""
    raw = DBSCAN(eps=EPS_Y, min_samples=MIN_SAMPLES).fit(cy.reshape(-1, 1)).labels_
    ids = sorted([k for k in np.unique(raw) if k != -1], key=lambda k: cy[raw == k].mean())
    line = np.full(len(cy), -1, dtype=int)
    for new, k in enumerate(ids):
        line[raw == k] = new
    return line, len(ids)


def merge_columns(pieces):
    """เรียงซ้ายไปขวา แล้วรวมชิ้นที่ช่วงคอลัมน์ซ้อนกันเกินครึ่งของชิ้นที่แคบกว่า (กฎเดียวกับ ocr.segment_line)"""
    merged = []
    for p in sorted(pieces, key=lambda q: q["box"][0]):
        if merged:
            a, b = merged[-1]["box"], p["box"]
            overlap = min(a[2], b[2]) - max(a[0], b[0])
            if overlap > 0.5 * min(a[2] - a[0], b[2] - b[0]):
                merged[-1]["ids"] = merged[-1]["ids"] + p["ids"]
                merged[-1]["box"] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                continue
        merged.append({"ids": list(p["ids"]), "box": list(p["box"])})
    return merged


def main():
    gray = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise SystemExit("อ่านภาพไม่ได้: %s" % IMAGE_PATH)

    # ---------- ตัวจำแนกของขั้นที่ 11: HOG + meta, SVM
    X, y, font, meta, chars = ocr.load_glyphs()
    clf = ocr.make_classifier("svm").fit(ocr.glyph_features(X, meta, "hog", True), y)

    # ---------- แบ่งขาวดำ + หาบรรทัด
    labels, pieces = find_pieces(gray)
    cy = np.array([p["cy"] for p in pieces])
    line, n_lines = find_lines(cy)
    n_noise = int((line == -1).sum())
    print("ภาพ %dx%d  ชิ้นของตัวหนังสือ %d ชิ้น" % (gray.shape[1], gray.shape[0], len(pieces)))
    print("DBSCAN บนพิกัด y (eps %d, min_samples %d): พบ %d บรรทัด  ชิ้นที่ไม่เข้ากลุ่ม %d ชิ้น  (บรรทัดจริง %d)"
          % (EPS_Y, MIN_SAMPLES, n_lines, n_noise, len(TRUTH)))

    # ---------- อ่านแต่ละบรรทัด
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    read_lines, detail = [], []
    for li in range(n_lines):
        members = [pieces[i] for i in np.flatnonzero(line == li)]
        glyphs = merge_columns(members)
        for g in glyphs:
            x0, y0, x1, y1 = g["box"]
            crop = np.where(np.isin(labels[y0:y1, x0:x1], g["ids"]), 255, 0).astype(np.uint8)
            g["glyph"] = ocr.normalize_glyph(crop)
        m, baseline, line_h = ocr.line_meta(glyphs)
        feats = ocr.glyph_features([g["glyph"] for g in glyphs], m, "hog", True)
        text = "".join(str(c) for c in clf.predict(feats))
        read_lines.append(text)
        ys = cy[line == li]
        detail.append({"line": li + 1, "pieces": len(members), "glyphs": len(glyphs),
                       "y_min": round(float(ys.min()), 1), "y_max": round(float(ys.max()), 1),
                       "baseline": round(baseline, 1), "line_height": round(line_h, 1), "text": text})
        print("  บรรทัดที่ %d: y ของจุดกลาง %.0f-%.0f  %d ชิ้น -> %d ตัว  ความสูงของบรรทัด %.0f  อ่านได้: %s"
              % (li + 1, ys.min(), ys.max(), len(members), len(glyphs), line_h, text))
        color = COLORS[li % len(COLORS)]
        for g in glyphs:
            x0, y0, x1, y1 = g["box"]
            cv2.rectangle(vis, (x0, y0), (x1 - 1, y1 - 1), color, 1)
    for i in np.flatnonzero(line == -1):
        x0, y0, x1, y1 = pieces[i]["box"]
        cv2.rectangle(vis, (x0, y0), (x1 - 1, y1 - 1), (0, 0, 0), 1)

    # ---------- เทียบกับข้อความจริงตามลำดับ
    print()
    print("%-22s | %-40s | %s" % ("บรรทัดจริง", "บรรทัดที่อ่านได้", "edit distance"))
    total_chars = sum(len(t) for t in TRUTH)
    total_dist, rows = 0, []
    for i, truth in enumerate(TRUTH):
        if i < len(read_lines):
            pred = read_lines[i]
            dist = ocr.edit_distance(pred, truth)
        else:
            pred, dist = None, len(truth)        # บรรทัดที่ขาด = ผิดทั้งบรรทัด
        total_dist += dist
        rows.append({"truth": truth, "pred": pred, "edit_distance": int(dist), "n_chars": len(truth)})
        print("%-22s | %-40s | %d / %d" % (truth, pred if pred is not None else "(ไม่มีบรรทัดนี้)", dist, len(truth)))
    extra = read_lines[len(TRUTH):]
    for t in extra:
        print("%-22s | %-40s | (บรรทัดเกิน ไม่ได้นับ)" % ("-", t))
    acc = 1.0 - total_dist / float(total_chars)
    print("edit distance รวม %d จาก %d ตัวอักษร  ความถูกต้องระดับตัวอักษรรวม = %.4f" % (total_dist, total_chars, acc))

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "15_label_baseline.png")
    cv2.imwrite(out, vis)
    print("บันทึก", out)
    report = {"image_size": [int(gray.shape[1]), int(gray.shape[0])], "pieces": len(pieces),
              "lines_found": int(n_lines), "noise_pieces": n_noise, "lines": detail, "compare": rows,
              "extra_lines": extra, "total_edit_distance": int(total_dist), "total_chars": int(total_chars),
              "char_accuracy": round(acc, 4)}
    out = os.path.join(RESULTS_DIR, "15_label_baseline.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("บันทึก", out)


if __name__ == "__main__":
    main()
