"""ocr.py - OCR ขนาดเล็ก: อ่านบรรทัดตัวเลขและอักษรอังกฤษจากภาพหน้ากระดาษด้วยตัวจำแนกของ scikit-learn

วิธีรัน (รันจากโฟลเดอร์ 02_lab ใน container):
    python code/ocr.py data/page_shaded.png --rows 545 615 --text "Threshold 0123456789 OpenCV" --feat hog --clf svm
        image       ไฟล์ภาพหน้ากระดาษ
        --rows      แถวบน แถวล่าง ของบรรทัดที่จะอ่าน (ใช้ชิ้นที่จุดกลางอยู่ในช่วงนี้)
        --text      ข้อความจริงของบรรทัด (ช่องว่างจะถูกตัดออกก่อนเทียบ)
        --feat      hog | pixel
        --clf       svm | knn | rf
        --no-meta   ไม่ใช้ขนาดเทียบกับบรรทัด (meta 3 ค่า)

ผลที่ได้ (โฟลเดอร์ results/):
    11_<ชื่อภาพ>_<แถวบน>_<feat>_<clf>[_nometa].png   กรอบและตัวอักษรที่อ่านได้ทับภาพบรรทัด
    11_<ชื่อภาพ>_<แถวบน>_<feat>_<clf>[_nometa].json  ตัวเลขทั้งหมด
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
from skimage.feature import hog
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
LAB_DIR = os.path.normpath(os.path.join(HERE, ".."))
GLYPHS_PATH = os.path.join(LAB_DIR, "data", "glyphs.npz")
RESULTS_DIR = os.path.join(LAB_DIR, "results")

SEED = 0
GLYPH = 32       # ขนาดภาพตัวอักษร
LONG_SIDE = 24   # ด้านยาวของตัวอักษรหลังย่อ
MIN_AREA = 15


def parse_args():
    p = argparse.ArgumentParser(description="OCR ขนาดเล็กด้วย scikit-learn")
    p.add_argument("image", help="ไฟล์ภาพหน้ากระดาษ")
    p.add_argument("--rows", type=int, nargs=2, required=True, metavar=("TOP", "BOTTOM"),
                   help="ช่วงแถวของบรรทัด")
    p.add_argument("--text", required=True, help="ข้อความจริงของบรรทัด")
    p.add_argument("--feat", choices=["hog", "pixel"], default="hog")
    p.add_argument("--clf", choices=["svm", "knn", "rf"], default="svm")
    p.add_argument("--no-meta", action="store_true", help="ไม่ใช้ขนาดเทียบกับบรรทัด")
    return p.parse_args()


# ---------------------------------------------------------------- feature
def glyph_features(images, meta, feat, use_meta):
    """images: (N, 32, 32) ตัวหนังสือขาว ค่า 0..255 -> ตาราง feature (ต่อท้ายด้วย meta ถ้าใช้)"""
    rows = []
    for im in images:
        im = np.asarray(im, dtype=np.float32) / 255.0
        if feat == "hog":
            v = hog(im, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
        else:
            v = cv2.resize(im, (16, 16), interpolation=cv2.INTER_AREA).ravel()
        rows.append(v)
    F = np.asarray(rows, dtype=np.float64)
    if use_meta:
        F = np.hstack([F, np.asarray(meta, dtype=np.float64)])
    return F


def make_classifier(kind):
    if kind == "svm":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, random_state=SEED))
    if kind == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3))
    return RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=4)


def load_glyphs():
    d = np.load(GLYPHS_PATH, allow_pickle=True)
    X = np.asarray(d["X"]).astype(np.float32)
    if X.max() <= 1.0:
        X = X * 255.0
    if X.mean() > 127:           # ถ้าพื้นหลังขาว กลับให้ตัวหนังสือเป็นขาวเหมือนที่ตัดจากภาพ
        X = 255.0 - X
    chars = list("".join(str(c) for c in np.atleast_1d(d["chars"])))
    y = np.asarray(d["y"])
    if y.dtype.kind in "iu":
        labels = np.array([chars[int(i)] for i in y])
    else:
        labels = np.array([str(v) for v in y])
    font = np.array([str(f) for f in np.asarray(d["font"])])
    meta = np.asarray(d["meta"], dtype=np.float64)
    return X, labels, font, meta, chars


# ---------------------------------------------------------------- ตัดตัวอักษรจากภาพ
def segment_line(gray, top, bottom):
    """คืน list ของ dict: box (x0, y0, x1, y1) และภาพตัวอักษร 32x32 เรียงซ้ายไปขวา"""
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 31, 20)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    stats, centroids = np.asarray(stats), np.asarray(centroids)
    pieces = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < MIN_AREA:
            continue
        if not (top <= centroids[i, 1] <= bottom):
            continue
        x, y = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
        w, h = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
        pieces.append({"ids": [i], "box": [x, y, x + w, y + h]})
    pieces.sort(key=lambda p: p["box"][0])

    # รวมชิ้นที่ช่วงคอลัมน์ซ้อนกันเกินครึ่งของชิ้นที่แคบกว่า (เช่น จุดของ i กับ j)
    merged = []
    for p in pieces:
        if merged:
            a, b = merged[-1]["box"], p["box"]
            overlap = min(a[2], b[2]) - max(a[0], b[0])
            if overlap > 0.5 * min(a[2] - a[0], b[2] - b[0]):
                merged[-1]["ids"] += p["ids"]
                merged[-1]["box"] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                continue
        merged.append(p)

    for m in merged:
        x0, y0, x1, y1 = m["box"]
        crop = np.where(np.isin(labels[y0:y1, x0:x1], m["ids"]), 255, 0).astype(np.uint8)
        m["glyph"] = normalize_glyph(crop)
    return merged


def normalize_glyph(crop):
    """ย่อ/ขยายให้ด้านยาวเป็น 24 พิกเซล แล้ววางกลางภาพ 32x32"""
    h, w = crop.shape
    scale = LONG_SIDE / float(max(h, w))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    small = cv2.resize(crop, (nw, nh), interpolation=interp)
    out = np.zeros((GLYPH, GLYPH), dtype=np.uint8)
    oy, ox = (GLYPH - nh) // 2, (GLYPH - nw) // 2
    out[oy:oy + nh, ox:ox + nw] = small
    return out


def line_meta(chars):
    """meta 3 ค่าของแต่ละตัว: ความสูง ความกว้าง (ขอบล่าง - เส้นฐาน) หารด้วยความสูงของบรรทัด"""
    boxes = np.array([c["box"] for c in chars], dtype=np.float64)
    baseline = float(np.median(boxes[:, 3]))           # มัธยฐานของขอบล่าง
    line_h = max(baseline - float(boxes[:, 1].min()), 1.0)   # เส้นฐาน - ขอบบนของตัวที่สูงที่สุด
    meta = np.column_stack([(boxes[:, 3] - boxes[:, 1]) / line_h,
                            (boxes[:, 2] - boxes[:, 0]) / line_h,
                            (boxes[:, 3] - baseline) / line_h])
    return meta, baseline, line_h


def edit_distance(a, b):
    """Levenshtein distance (แทรก ลบ แทนที่ อย่างละ 1)"""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main():
    args = parse_args()
    use_meta = not args.no_meta
    top, bottom = sorted(args.rows)
    t0 = time.time()

    gray = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise SystemExit("อ่านภาพไม่ได้: %s" % args.image)

    # ---------- ชุดฝึก
    X, y, font, meta, chars = load_glyphs()
    F = glyph_features(X, meta, args.feat, use_meta)
    fonts = sorted(set(font))
    print("ชุดฝึก: %d ภาพ  %d ตัวอักษร  %d ฟอนต์  feature %d ตัว (%s%s)"
          % (len(y), len(set(y)), len(fonts), F.shape[1], args.feat, " + meta" if use_meta else ""))

    # ---------- cross-validation 2 แบบ
    clf = make_classifier(args.clf)
    cv_random = cross_val_score(clf, F, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    cv_font = cross_val_score(clf, F, y, groups=font, cv=LeaveOneGroupOut())
    held_out = sorted(set(font))   # LeaveOneGroupOut เรียงกลุ่มตามชื่อ
    print("cross-validation สุ่มแบ่ง 5 พับ:        %.4f  %s" % (cv_random.mean(), np.round(cv_random, 4).tolist()))
    print("cross-validation กันฟอนต์ออกทีละแบบ: %.4f" % cv_font.mean())
    for f, s in zip(held_out, cv_font):
        print("    กันฟอนต์ %-28s %.4f" % (f, s))

    # ---------- อ่านบรรทัด
    clf.fit(F, y)
    line = segment_line(gray, top, bottom)
    if len(line) == 0:
        raise SystemExit("ไม่พบชิ้นของตัวหนังสือในช่วงแถว %d-%d" % (top, bottom))
    m, baseline, line_h = line_meta(line)
    G = glyph_features([c["glyph"] for c in line], m, args.feat, use_meta)
    pred = "".join(str(v) for v in clf.predict(G))
    truth = "".join(args.text.split())     # ตัดช่องว่างออก เพราะโค้ดไม่ได้อ่านช่องว่าง
    dist = edit_distance(pred, truth)
    acc = 1.0 - dist / float(len(truth)) if len(truth) else 0.0
    print("แถว %d-%d: ตัดได้ %d ตัว  เส้นฐาน y=%.1f  ความสูงของบรรทัด %.1f" % (top, bottom, len(line), baseline, line_h))
    print("อ่านได้ : %s" % pred)
    print("ของจริง : %s" % truth)
    print("edit distance %d  จำนวนตัวอักษรจริง %d  ความถูกต้องระดับตัวอักษร %.4f" % (dist, len(truth), acc))

    # ---------- วาดผล
    pad, band = 6, 30
    xs0 = max(min(c["box"][0] for c in line) - 10, 0)
    xs1 = min(max(c["box"][2] for c in line) + 10, gray.shape[1])
    ys0 = max(min(c["box"][1] for c in line) - pad, 0)
    ys1 = min(max(c["box"][3] for c in line) + pad, gray.shape[0])
    strip = cv2.cvtColor(gray[ys0:ys1, xs0:xs1], cv2.COLOR_GRAY2BGR)
    canvas = np.full((strip.shape[0] + band, strip.shape[1], 3), 255, dtype=np.uint8)
    canvas[band:] = strip
    for c, ch in zip(line, pred):
        x0, y0, x1, y1 = c["box"]
        cv2.rectangle(canvas, (x0 - xs0, y0 - ys0 + band), (x1 - xs0 - 1, y1 - ys0 + band - 1), (0, 160, 0), 1)
        cv2.putText(canvas, ch, (x0 - xs0, band - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    canvas = cv2.resize(canvas, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stem = "11_%s_%d_%s_%s%s" % (os.path.splitext(os.path.basename(args.image))[0], top,
                                 args.feat, args.clf, "" if use_meta else "_nometa")
    out = os.path.join(RESULTS_DIR, stem + ".png")
    cv2.imwrite(out, canvas)
    print("บันทึก", out)
    report = {"image": args.image, "rows": [top, bottom], "feat": args.feat, "clf": args.clf,
              "use_meta": use_meta, "n_features": int(F.shape[1]),
              "cv_random5": round(float(cv_random.mean()), 4),
              "cv_leave_font_out": round(float(cv_font.mean()), 4),
              "cv_per_font": {f: round(float(s), 4) for f, s in zip(held_out, cv_font)},
              "n_chars": len(line), "pred": pred, "truth": truth, "edit_distance": int(dist),
              "char_accuracy": round(acc, 4), "seconds": round(time.time() - t0, 1)}
    out = os.path.join(RESULTS_DIR, stem + ".json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("บันทึก", out)
    print("เวลารวม %.1f วินาที" % report["seconds"])


if __name__ == "__main__":
    main()
