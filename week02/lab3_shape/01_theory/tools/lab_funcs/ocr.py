# ฟังก์ชันของผู้สอนที่ make_figures.py ใช้สร้างภาพประกอบทฤษฎี (เดิมอยู่ที่ 02_lab/code_reference) · โค้ดที่ AI เขียนในรอบจริงของ LAB อยู่ที่ 02_lab/code_reference
"""ขั้นที่ 11 — OCR ขนาดเล็ก: connected components → feature ของตัวอักษร → ตัวจำแนก → ข้อความ

วิธีรัน (จากโฟลเดอร์ week02/lab3_shape/02_lab):
    python code/ocr.py --image data/page_shaded.png --rows 545 640 --text Threshold0123456789OpenCV --features hog --model svm
"""
import argparse
import json
import os

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.feature import hog
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.join(HERE, "..", "..", "..", "02_lab")
RESULTS = os.path.join(LAB, "results")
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="data/page_shaded.png")
    ap.add_argument("--rows", type=int, nargs=2, default=[545, 640], help="ช่วงแถวของบรรทัดที่จะอ่าน")
    ap.add_argument("--text", default="Threshold0123456789OpenCV", help="ข้อความจริงของบรรทัด (ไม่มีช่องว่าง)")
    ap.add_argument("--features", choices=["hog", "pixel"], default="hog")
    ap.add_argument("--model", choices=["svm", "knn", "rf"], default="svm")
    ap.add_argument("--no-meta", action="store_true", help="ไม่ใช้ขนาดเทียบกับบรรทัด")
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    use_meta = not args.no_meta

    # 1) ชุดฝึก: ตัวอักษรที่วาดจากฟอนต์ 6 แบบ
    d = np.load(os.path.join(LAB, "data", "glyphs.npz"))
    chars = [str(c) for c in d["chars"]]
    F, y, font = glyph_features(d["X"], d["meta"], args.features, use_meta), d["y"], d["font"]
    # 2) cross-validation 2 แบบ: สุ่มแบ่ง 5 พับ กับ กันฟอนต์ออกทีละแบบ (ฟอนต์ที่ทดสอบไม่อยู่ในชุดฝึก)
    cv_random = cross_val_score(build_model(args.model), F, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), n_jobs=5)
    cv_font = cross_val_score(build_model(args.model), F, y, groups=font, cv=GroupKFold(6), n_jobs=6)
    print(f"feature {args.features}{'' if use_meta else ' (ไม่ใช้ขนาดเทียบกับบรรทัด)'} · ตัวจำแนก {args.model} · {F.shape[0]} ตัวอย่าง x {F.shape[1]} feature · 62 คลาส")
    print(f"cross-validation สุ่ม 5 พับ: {cv_random.mean():.4f}   กันฟอนต์ออกทีละแบบ: {cv_font.mean():.4f}  (แต่ละฟอนต์ {cv_font.round(3)})")
    clf = build_model(args.model).fit(F, y)

    # 3) อ่านบรรทัดจากภาพ
    gray = cv2.imread(os.path.join(LAB, args.image), 0)
    binary = binarize(gray)
    glyphs = line_glyphs(binary, *args.rows)
    text = read_line(clf, chars, glyphs, args.features, use_meta)
    dist = edit_distance(text, args.text)
    acc = 1 - dist / len(args.text)
    wrong = [(t, p) for t, p in zip(args.text, text) if t != p] if len(text) == len(args.text) else "จำนวนตัวไม่เท่ากัน"
    print(f"\nจำนวนตัวอักษรที่ตัดได้ {len(glyphs)} (จริง {len(args.text)})")
    print(f"อ่านได้ : {text}\nจริง    : {args.text}")
    print(f"edit distance {dist} · ความถูกต้องระดับตัวอักษร {acc:.3f} · คู่ที่ผิด (จริง, อ่านได้): {wrong}")

    # 4) ภาพผล
    stem = os.path.splitext(os.path.basename(args.image))[0]
    tag = f"{stem}_{args.rows[0]}_{args.features}_{args.model}" + ("" if use_meta else "_nometa")
    y0 = max(0, min(g["y0"] for g in glyphs) - 30); y1 = min(gray.shape[0], max(g["y1"] for g in glyphs) + 12)
    fig, ax = plt.subplots(figsize=(16, 2.6))
    ax.imshow(gray[y0:y1], cmap="gray", vmin=0, vmax=255)
    for k, (g, p) in enumerate(zip(glyphs, text)):
        ok = len(text) == len(args.text) and args.text[k] == p
        ax.add_patch(plt.Rectangle((g["x0"], g["y0"] - y0), g["x1"] - g["x0"], g["y1"] - g["y0"], fill=False, color="lime" if ok else "red", lw=1))
        ax.text((g["x0"] + g["x1"]) / 2, min(gl["y0"] for gl in glyphs) - y0 - 6, p, ha="center", color="blue" if ok else "red", fontsize=13)
    ax.set_title(f"{args.image} rows {args.rows[0]}-{args.rows[1]} · {args.features}+{args.model} · character accuracy {acc:.3f}"); ax.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, f"11_{tag}.png"), dpi=100); plt.close(fig)
    with open(os.path.join(RESULTS, f"11_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump({"image": args.image, "rows": args.rows, "features": args.features, "model": args.model, "use_meta": use_meta,
                   "cv_random": round(float(cv_random.mean()), 4), "cv_leave_font_out": round(float(cv_font.mean()), 4),
                   "cv_per_font": cv_font.round(4).tolist(), "n_glyphs": len(glyphs), "read": text, "truth": args.text,
                   "edit_distance": dist, "char_accuracy": round(acc, 4)}, f, ensure_ascii=False, indent=1)
    print(f"บันทึก results/11_{tag}.png และ .json")


if __name__ == "__main__":
    main()
