# ฟังก์ชันของผู้สอนที่ make_figures.py ใช้สร้างภาพประกอบทฤษฎี (เดิมอยู่ที่ 02_lab/code_reference) · โค้ดที่ AI เขียนในรอบจริงของ LAB อยู่ที่ 02_lab/code_reference
"""ขั้นที่ 10 — จัดกลุ่มชิ้นของตัวหนังสือเป็นบรรทัดและคำด้วย DBSCAN

วิธีรัน (จากโฟลเดอร์ week02/lab3_shape/02_lab):
    python code/layout.py --eps-y 20 --eps-x 10
"""
import argparse
import json
import os

import cv2
import numpy as np
from sklearn.cluster import DBSCAN, KMeans

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.join(HERE, "..", "..", "..", "02_lab")
RESULTS = os.path.join(LAB, "results")
TRUE_LINES, TRUE_WORDS = 8, [1, 1, 1, 1, 1, 1, 1, 3]          # บรรทัดไทยไม่มีช่องว่าง = 1 กลุ่ม · บรรทัดสุดท้ายมี 3 คำ


def binarize(gray):
    """ตัวหนังสือเป็น 255: adaptive threshold 31/10 แล้วลบชิ้นที่เล็กกว่า 15 พิกเซล (ค่าที่ดีที่สุดของขั้นที่ 2)"""
    b = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10)
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    keep = np.flatnonzero(st[:, cv2.CC_STAT_AREA] >= 15)
    return np.isin(lab, keep[keep > 0]).astype(np.uint8) * 255


def find_lines(cy, eps_y):
    """บรรทัด: DBSCAN บนพิกัด y ของจุดกลางชิ้น (ข้อมูล 1 มิติ) แล้วเรียงเลขบรรทัดจากบนลงล่าง"""
    lab = DBSCAN(eps=eps_y, min_samples=3).fit_predict(cy.reshape(-1, 1))
    order = np.argsort([cy[lab == k].mean() for k in range(lab.max() + 1)])
    remap = {int(old): new for new, old in enumerate(order)}
    return np.array([remap.get(int(v), -1) for v in lab])


def find_words(x0, x1, eps_x):
    """คำ: DBSCAN ด้วยระยะที่กำหนดเอง = ช่องว่างแนวนอนระหว่างกรอบของ 2 ชิ้น (0 ถ้าซ้อนกัน)"""
    gap = np.maximum(0, np.maximum(x0[:, None], x0[None, :]) - np.minimum(x1[:, None], x1[None, :])).astype(float)
    lab = DBSCAN(eps=eps_x, min_samples=1, metric="precomputed").fit_predict(gap)
    order = np.argsort([x0[lab == k].min() for k in range(lab.max() + 1)])
    remap = {int(old): new for new, old in enumerate(order)}
    return np.array([remap[int(v)] for v in lab])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps-y", type=float, default=20)
    ap.add_argument("--eps-x", type=float, default=10)
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    gray = cv2.imread(os.path.join(LAB, "data", "page_shaded.png"), 0)
    binary = binarize(gray)
    n, lab, st, cen = cv2.connectedComponentsWithStats(binary, connectivity=8)
    st, cen = st[1:], cen[1:]
    x0, x1 = st[:, cv2.CC_STAT_LEFT], st[:, cv2.CC_STAT_LEFT] + st[:, cv2.CC_STAT_WIDTH]
    cy = cen[:, 1]
    print(f"จำนวนชิ้น {n - 1}")

    lines = find_lines(cy, args.eps_y)
    n_lines = int(lines.max() + 1)
    words = []
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    colors = [(0, 0, 255), (0, 140, 255), (0, 190, 0), (255, 0, 0), (200, 0, 200), (0, 200, 200), (120, 60, 0), (60, 0, 160)]
    for k in range(n_lines):
        idx = np.flatnonzero(lines == k)
        w = find_words(x0[idx], x1[idx], args.eps_x)
        words.append(int(w.max() + 1))
        for j in range(w.max() + 1):
            m = idx[w == j]
            xa, xb = x0[m].min(), x1[m].max()
            ya, yb = st[m, cv2.CC_STAT_TOP].min(), (st[m, cv2.CC_STAT_TOP] + st[m, cv2.CC_STAT_HEIGHT]).max()
            cv2.rectangle(out, (int(xa) - 3, int(ya) - 3), (int(xb) + 3, int(yb) + 3), colors[k % len(colors)], 2)
        for i in idx:
            cv2.circle(out, (int(cen[i][0]), int(cen[i][1])), 3, colors[k % len(colors)], -1)
    noise = int((lines == -1).sum())
    sizes = [int((lines == k).sum()) for k in range(n_lines)]
    print(f"eps_y {args.eps_y:g}: บรรทัด {n_lines} (จริง {TRUE_LINES}) · ชิ้นต่อบรรทัด {sizes} · ชิ้นที่ไม่เข้ากลุ่ม {noise}")
    print(f"eps_x {args.eps_x:g}: จำนวนกลุ่มคำต่อบรรทัด {words} รวม {sum(words)} (จริง {TRUE_WORDS} รวม {sum(TRUE_WORDS)})")
    ok = n_lines == TRUE_LINES and words == TRUE_WORDS
    print("ตรงกับเฉลยทั้งบรรทัดและคำ" if ok else "ไม่ตรงกับเฉลย")

    # เทียบกับ k-means ที่ต้องบอกจำนวนกลุ่ม: บอกถูก (8) กับบอกผิด (7)
    km = {}
    for k in (8, 7):
        m = KMeans(k, n_init=10, random_state=0).fit(cy.reshape(-1, 1))
        km[k] = sorted(np.bincount(m.labels_).tolist(), reverse=True)
        print(f"k-means k={k}: ขนาดกลุ่ม {km[k]}")
    # ช่องว่างของพิกัด y ที่เรียงแล้ว: ช่องว่างภายในบรรทัดกับระหว่างบรรทัด
    gaps = np.sort(np.diff(np.sort(cy)))[::-1]
    print(f"ช่องว่างของพิกัด y ที่เรียงแล้ว 10 ค่าที่ใหญ่ที่สุด: {gaps[:10].round(1)}")

    tag = f"10_layout_y{args.eps_y:g}_x{args.eps_x:g}"
    cv2.imwrite(os.path.join(RESULTS, tag + ".png"), out)
    with open(os.path.join(RESULTS, tag + ".json"), "w", encoding="utf-8") as f:
        json.dump({"eps_y": args.eps_y, "eps_x": args.eps_x, "components": n - 1, "lines": n_lines, "line_sizes": sizes, "noise": noise,
                   "words": words, "match": ok, "kmeans": km, "top_y_gaps": gaps[:10].round(1).tolist()}, f, ensure_ascii=False, indent=1)
    print(f"บันทึก results/{tag}.png และ .json")


if __name__ == "__main__":
    main()
