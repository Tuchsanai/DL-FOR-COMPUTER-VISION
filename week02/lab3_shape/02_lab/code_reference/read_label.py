"""ขั้นที่ 15 (โจทย์ท้าทาย) — ตัวอย่างเฉลยของพรอมต์ 15.2: อ่านป้ายที่ถูกหมุนและแสงไม่สม่ำเสมอ (โค้ดของผู้สอน)

วิธีรัน (จากโฟลเดอร์ week02/lab3_shape/02_lab):
    python code_reference/read_label.py      # ได้ results/15_label_deskew.png และ .json
(โค้ดของพรอมต์ 15.1 ซึ่งไม่แก้การหมุน คือ label_baseline.py ที่ AI เขียนในรอบจริง)

แนวคิดของเฉลย (เลขข้อ = หัวข้อใน 01_theory/README.md)
  ข้อ 2   adaptive threshold แบ่งขาวดำภายใต้เงา · ข้อ 3 ลบชิ้นเล็ก
  ข้อ 10  หามุมเอียง: หมุนภาพขาวดำทีละมุม แล้วเลือกมุมที่ผลรวมของแต่ละแถว (projection profile) แยกบรรทัดกับช่องว่างได้ชัดที่สุด
          (แนวคิดเดียวกับ Hough transform: ลองทุกค่าของพารามิเตอร์ แล้วเลือกค่าที่ได้คะแนนสูงสุด)
  ข้อ 22  DBSCAN บนพิกัด y จัดชิ้นเป็นบรรทัด — ใช้ได้หลังจากหมุนกลับแล้วเท่านั้น
  ข้อ 18, 20  HOG + SVM อ่านตัวอักษรทีละตัว
ไฟล์นี้จบในตัวเอง: ฟังก์ชันของขั้นที่ 11 (ตัดตัวอักษร · feature · ตัวจำแนก) เขียนไว้ในไฟล์นี้ ไม่ได้ import จาก ocr.py
"""
import argparse
import json
import os

import cv2
import numpy as np
from skimage.feature import hog
from sklearn.cluster import DBSCAN
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.join(HERE, "..")
RESULTS = os.path.join(LAB, "results")
TRUTH = ["Parcel48217ZoneB7", "Lot2569RackQ3Row14", "Net1250gBox96of300", "Bangkok10520ThabRoad"]
G = 32


def normalize_glyph(mask):
    """ตัดกรอบของตัวอักษร ย่อให้ด้านยาวเท่ากับ 24 พิกเซลโดยคงสัดส่วน แล้ววางกลางภาพ 32x32 (แบบเดียวกับชุดฝึก)"""
    ys, xs = np.nonzero(mask)
    crop = (mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 0).astype(np.uint8) * 255
    h, w = crop.shape
    s = 24.0 / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    small = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((G, G), np.uint8)
    out[(G - nh) // 2:(G - nh) // 2 + nh, (G - nw) // 2:(G - nw) // 2 + nw] = small
    return out


def glyph_features(X, meta, kind, use_meta=True):
    """feature ของภาพตัวอักษร: HOG (ทิศของขอบในช่อง 8x8) หรือค่าพิกเซลที่ย่อเหลือ 16x16 · ต่อท้ายด้วยขนาดเทียบกับบรรทัด 3 ค่า"""
    if kind == "hog":
        F = np.array([hog(x, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2)) for x in X])
    else:
        F = np.array([cv2.resize(x, (16, 16), interpolation=cv2.INTER_AREA).ravel() / 255.0 for x in X])
    return np.hstack([F, meta]) if use_meta else F


def build_model(name):
    if name == "svm":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale"))
    if name == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(3))
    return RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)


def binarize(gray):
    """ตัวหนังสือเป็น 255: adaptive threshold 31/20 แล้วลบชิ้นที่เล็กกว่า 15 พิกเซล (ขั้นที่ 1-2)"""
    b = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 20)
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    keep = np.flatnonzero(st[:, cv2.CC_STAT_AREA] >= 15)
    return np.isin(lab, keep[keep > 0]).astype(np.uint8) * 255


def line_glyphs(binary, y0, y1):
    """ตัวอักษรของ 1 บรรทัด: ชิ้นที่จุดกลางอยู่ในแถว y0-y1 เรียงซ้ายไปขวา · ชิ้นที่ช่วงคอลัมน์ซ้อนกันเกินครึ่งรวมเป็นตัวเดียว (เช่น จุดของ i)"""
    n, lab, st, cen = cv2.connectedComponentsWithStats(binary, connectivity=8)
    ids = [i for i in range(1, n) if y0 <= cen[i][1] < y1]
    ids.sort(key=lambda i: st[i, cv2.CC_STAT_LEFT])
    groups = []
    for i in ids:
        x, w = st[i, cv2.CC_STAT_LEFT], st[i, cv2.CC_STAT_WIDTH]
        if groups:
            gx0, gx1 = groups[-1]["x0"], groups[-1]["x1"]
            overlap = min(gx1, x + w) - max(gx0, x)
            if overlap > 0.5 * min(w, gx1 - gx0):
                groups[-1]["ids"].append(i); groups[-1]["x1"] = max(gx1, x + w); continue
        groups.append({"ids": [i], "x0": x, "x1": x + w})
    glyphs = []
    for g in groups:
        m = np.isin(lab, g["ids"])
        ys, xs = np.nonzero(m)
        glyphs.append({"mask": m, "x0": int(xs.min()), "x1": int(xs.max()) + 1, "y0": int(ys.min()), "y1": int(ys.max()) + 1})
    return glyphs


def line_meta(glyphs):
    """ขนาดเทียบกับบรรทัด: เส้นฐาน = มัธยฐานของขอบล่าง · ความสูงของบรรทัด = เส้นฐาน − ขอบบนของตัวที่สูงที่สุด"""
    base = float(np.median([g["y1"] for g in glyphs]))
    href = base - min(g["y0"] for g in glyphs)
    return np.array([[(g["y1"] - g["y0"]) / href, (g["x1"] - g["x0"]) / href, (g["y1"] - base) / href] for g in glyphs], np.float32)


def edit_distance(a, b):
    """Levenshtein distance: จำนวนการแทรก ลบ หรือแทนที่ตัวอักษรที่น้อยที่สุดที่เปลี่ยน a เป็น b"""
    d = np.arange(len(b) + 1)
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return int(d[-1])


def read_line(clf, chars, glyphs, kind, use_meta=True):
    X = np.array([normalize_glyph(g["mask"]) for g in glyphs])
    pred = clf.predict(glyph_features(X, line_meta(glyphs), kind, use_meta))
    return "".join(chars[int(p)] for p in pred)


def estimate_skew(binary, max_angle=30.0, step=0.25):
    """มุมเอียงของบรรทัด (องศา): ลองหมุนทีละ step แล้วเลือกมุมที่ความแปรปรวนของผลรวมแต่ละแถวสูงที่สุด"""
    h, w = binary.shape
    small = cv2.resize(binary, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    best, best_score, scores = 0.0, -1.0, []
    for ang in np.arange(-max_angle, max_angle + 1e-9, step):
        M = cv2.getRotationMatrix2D((small.shape[1] / 2, small.shape[0] / 2), ang, 1.0)
        rot = cv2.warpAffine(small, M, (small.shape[1], small.shape[0]), flags=cv2.INTER_NEAREST)
        score = float(np.var(rot.sum(axis=1) / 255.0))
        scores.append((float(ang), score))
        if score > best_score:
            best, best_score = float(ang), score
    return best, scores


def find_lines(binary, eps_y=20):
    """บรรทัดจาก DBSCAN บนพิกัด y ของจุดกลางชิ้น · คืน list ของ (y0, y1) จากบนลงล่าง"""
    n, lab, st, cen = cv2.connectedComponentsWithStats(binary, connectivity=8)
    cy = cen[1:, 1]
    lab_y = DBSCAN(eps=eps_y, min_samples=3).fit_predict(cy.reshape(-1, 1))
    spans = [(float(cy[lab_y == k].min()), float(cy[lab_y == k].max()) + 1) for k in range(lab_y.max() + 1)]
    return sorted(spans)


def score_lines(read):
    """จับคู่บรรทัดที่อ่านได้กับบรรทัดจริงตามลำดับ · บรรทัดที่ขาดหรือเกินนับเป็นผิดทั้งบรรทัด"""
    total = sum(len(t) for t in TRUTH)
    dist = 0
    for i, t in enumerate(TRUTH):
        dist += min(edit_distance(read[i], t), len(t)) if i < len(read) else len(t)
    return dist, 1 - dist / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["deskew"], default="deskew")
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    gray = cv2.imread(os.path.join(LAB, "challenge", "label_tilted.png"), 0)
    d = np.load(os.path.join(LAB, "data", "glyphs.npz"))
    chars = [str(c) for c in d["chars"]]
    clf = build_model("svm").fit(glyph_features(d["X"], d["meta"], "hog"), d["y"])

    binary = binarize(gray)
    angle = 0.0
    if args.mode == "deskew":
        angle, _ = estimate_skew(binary)
        M = cv2.getRotationMatrix2D((gray.shape[1] / 2, gray.shape[0] / 2), angle, 1.0)
        gray = cv2.warpAffine(gray, M, (gray.shape[1], gray.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        binary = binarize(gray)                                              # แบ่งขาวดำใหม่บนภาพที่หมุนกลับแล้ว
        print(f"มุมที่หมุนกลับ {angle:.2f} องศา (ภาพถูกหมุนทวนเข็ม 17.00 องศา)")
    spans = find_lines(binary)
    read = []
    for y0, y1 in spans:
        glyphs = line_glyphs(binary, y0, y1)
        read.append(read_line(clf, chars, glyphs, "hog") if len(glyphs) >= 2 else "")
    dist, acc = score_lines(read)
    print(f"โหมด {args.mode}: พบ {len(spans)} บรรทัด (จริง 4)")
    for i, t in enumerate(TRUTH):
        r = read[i] if i < len(read) else "(ไม่มี)"
        print(f"  จริง    : {t}\n  อ่านได้ : {r}")
    print(f"edit distance รวม {dist} จาก {sum(len(t) for t in TRUTH)} ตัวอักษร · ความถูกต้องระดับตัวอักษร {acc:.3f}")
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for k, (y0, y1) in enumerate(spans):
        for g in line_glyphs(binary, y0, y1):
            cv2.rectangle(out, (g["x0"], g["y0"]), (g["x1"], g["y1"]), [(0, 0, 255), (0, 160, 0), (255, 0, 0), (200, 0, 200)][k % 4], 2)
    cv2.imwrite(os.path.join(RESULTS, f"15_label_{args.mode}.png"), out)
    with open(os.path.join(RESULTS, f"15_label_{args.mode}.json"), "w", encoding="utf-8") as f:
        json.dump({"mode": args.mode, "angle": angle, "lines_found": len(spans), "read": read, "truth": TRUTH, "edit_distance": dist,
                   "char_accuracy": round(acc, 4)}, f, ensure_ascii=False, indent=1)
    print(f"บันทึก results/15_label_{args.mode}.png และ .json")


if __name__ == "__main__":
    main()
