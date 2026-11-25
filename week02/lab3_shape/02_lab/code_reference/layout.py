"""layout.py - จัดกลุ่มชิ้นของตัวหนังสือใน data/page_shaded.png เป็นบรรทัดและคำด้วย DBSCAN

วิธีรัน (รันจากโฟลเดอร์ 02_lab ใน container):
    python code/layout.py --eps_y 15 --eps_x 15
        --eps_y  eps ของ DBSCAN ตอนหาบรรทัด (พิกเซล บนพิกัด y ของจุดกลางชิ้น)
        --eps_x  eps ของ DBSCAN ตอนหาคำ (พิกเซล ช่องว่างแนวนอนระหว่างกรอบของชิ้น)

ผลที่ได้ (โฟลเดอร์ results/):
    10_layout_y<eps_y>_x<eps_x>.png   กรอบของแต่ละคำ สีต่างกันตามบรรทัด
    10_layout_y<eps_y>_x<eps_x>.json  ตัวเลขทั้งหมด
"""
import argparse
import json
import os

import cv2
import numpy as np
from sklearn.cluster import DBSCAN, KMeans

HERE = os.path.dirname(os.path.abspath(__file__))
LAB_DIR = os.path.normpath(os.path.join(HERE, ".."))
IMAGE_PATH = os.path.join(LAB_DIR, "data", "page_shaded.png")
RESULTS_DIR = os.path.join(LAB_DIR, "results")

BLOCK, C = 31, 10        # adaptive threshold แบบขั้นที่ 2
MIN_AREA = 15            # ลบชิ้นที่พื้นที่น้อยกว่านี้
MIN_SAMPLES_LINE = 3
EXPECTED_WORDS = [1, 1, 1, 1, 1, 1, 1, 3]   # เฉลย: 8 บรรทัด รวม 10 กลุ่ม

# สีของแต่ละบรรทัด (BGR) วนใช้ถ้าบรรทัดมากกว่านี้
COLORS = [(0, 0, 255), (0, 160, 0), (255, 0, 0), (0, 140, 255), (200, 0, 200),
          (180, 130, 0), (0, 0, 130), (90, 90, 90), (0, 200, 200), (130, 0, 60)]


def parse_args():
    p = argparse.ArgumentParser(description="จัดบรรทัดและคำด้วย DBSCAN")
    p.add_argument("--eps_y", type=float, default=15.0, help="eps ของการหาบรรทัด (พิกเซล)")
    p.add_argument("--eps_x", type=float, default=15.0, help="eps ของการหาคำ (พิกเซล)")
    return p.parse_args()


def find_pieces(gray):
    """แบ่งขาวดำ (ตัวหนังสือ = ขาว) แล้วคืนชิ้นที่พื้นที่ >= MIN_AREA
    คืน (mask ที่ลบชิ้นเล็กแล้ว, boxes[N,4] = x,y,w,h, centers[N,2] = cx,cy, จำนวนชิ้นก่อนลบ)"""
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, BLOCK, C)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    stats, centroids = np.asarray(stats), np.asarray(centroids)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= MIN_AREA]   # 0 = พื้นหลัง
    boxes = stats[keep][:, [cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT]]
    centers = centroids[keep]
    mask = np.where(np.isin(labels, keep), 255, 0).astype(np.uint8)
    return mask, boxes.astype(int), centers.astype(float), n - 1


def find_lines(cy, eps_y):
    """DBSCAN 1 มิติบนพิกัด y -> label ของบรรทัดเรียงบนลงล่าง (0 = บนสุด, -1 = ไม่เข้ากลุ่ม)"""
    raw = DBSCAN(eps=eps_y, min_samples=MIN_SAMPLES_LINE).fit(cy.reshape(-1, 1)).labels_
    ids = [k for k in np.unique(raw) if k != -1]
    ids.sort(key=lambda k: cy[raw == k].mean())
    line = np.full(len(cy), -1, dtype=int)
    for new, k in enumerate(ids):
        line[raw == k] = new
    return line, len(ids)


def horizontal_gap_matrix(boxes):
    """ระยะของ 2 ชิ้น = ช่องว่างแนวนอนระหว่างกรอบ (ซ้อนกันในแนวนอน = 0)"""
    left = boxes[:, 0].astype(float)
    right = left + boxes[:, 2]
    gap = np.maximum(left[:, None], left[None, :]) - np.minimum(right[:, None], right[None, :])
    return np.maximum(gap, 0.0)


def find_words(boxes, eps_x):
    """DBSCAN ด้วยระยะที่กำหนดเอง (precomputed) -> label ของคำเรียงซ้ายไปขวา"""
    raw = DBSCAN(eps=eps_x, min_samples=1, metric="precomputed").fit(
        horizontal_gap_matrix(boxes)).labels_
    ids = sorted(np.unique(raw), key=lambda k: boxes[raw == k, 0].min())
    word = np.zeros(len(boxes), dtype=int)
    for new, k in enumerate(ids):
        word[raw == k] = new
    return word, len(ids)


def union_box(boxes):
    x0, y0 = boxes[:, 0].min(), boxes[:, 1].min()
    x1, y1 = (boxes[:, 0] + boxes[:, 2]).max(), (boxes[:, 1] + boxes[:, 3]).max()
    return int(x0), int(y0), int(x1), int(y1)


def main():
    args = parse_args()
    if args.eps_y <= 0 or args.eps_x <= 0:
        raise SystemExit("eps ต้องมากกว่า 0")
    gray = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise SystemExit("อ่านภาพไม่ได้: %s" % IMAGE_PATH)

    # ---------- 1) ชิ้นของตัวหนังสือ
    mask, boxes, centers, n_before = find_pieces(gray)
    cy = centers[:, 1]
    print("ภาพ %dx%d  ชิ้นก่อนลบ %d  หลังลบชิ้นที่พื้นที่ < %d: %d ชิ้น"
          % (gray.shape[1], gray.shape[0], n_before, MIN_AREA, len(boxes)))
    report = {"eps_y": args.eps_y, "eps_x": args.eps_x,
              "pieces_before": int(n_before), "pieces": int(len(boxes))}

    # ---------- 2) บรรทัด
    line, n_lines = find_lines(cy, args.eps_y)
    n_noise = int((line == -1).sum())
    print("DBSCAN บนพิกัด y (eps_y=%g, min_samples=%d): %d บรรทัด  ชิ้นที่ไม่เข้ากลุ่ม %d ชิ้น"
          % (args.eps_y, MIN_SAMPLES_LINE, n_lines, n_noise))
    report["lines"] = n_lines
    report["noise_pieces"] = n_noise

    # ---------- 3) คำในแต่ละบรรทัด
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    words_per_line, detail = [], []
    for li in range(n_lines):
        idx = np.flatnonzero(line == li)
        word, n_words = find_words(boxes[idx], args.eps_x)
        words_per_line.append(n_words)
        color = COLORS[li % len(COLORS)]
        word_boxes = []
        for wi in range(n_words):
            x0, y0, x1, y1 = union_box(boxes[idx[word == wi]])
            word_boxes.append([x0, y0, x1, y1])
            cv2.rectangle(vis, (x0, y0), (x1, y1), color, 2)
        cv2.putText(vis, "L%d:%d" % (li + 1, n_words), (2, int(cy[idx].mean()) + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        detail.append({"line": li + 1, "pieces": int(len(idx)), "y_mean": round(float(cy[idx].mean()), 1),
                       "words": n_words, "word_boxes": word_boxes})
        print("  บรรทัดที่ %d: y เฉลี่ย %.1f  %d ชิ้น  %d กลุ่ม(คำ)" % (li + 1, cy[idx].mean(), len(idx), n_words))
    for i in np.flatnonzero(line == -1):   # ชิ้นที่ไม่เข้ากลุ่ม: กรอบสีดำเส้นบาง
        x, y, w, h = boxes[i]
        cv2.rectangle(vis, (int(x), int(y)), (int(x + w), int(y + h)), (0, 0, 0), 1)
    total = int(sum(words_per_line))
    report["words_per_line"] = words_per_line
    report["total_groups"] = total
    report["detail"] = detail

    # ---------- 4) เทียบเฉลย
    ok = words_per_line == EXPECTED_WORDS
    report["match"] = bool(ok)
    print("ผล: %d บรรทัด  จำนวนกลุ่มต่อบรรทัด %s  รวม %d กลุ่ม" % (n_lines, words_per_line, total))
    print("เฉลย: %d บรรทัด  จำนวนกลุ่มต่อบรรทัด %s  รวม %d กลุ่ม  ->  %s"
          % (len(EXPECTED_WORDS), EXPECTED_WORDS, sum(EXPECTED_WORDS), "ตรงเฉลย" if ok else "ไม่ตรงเฉลย"))

    # ---------- 5) เทียบกับ k-means บนพิกัด y
    report["kmeans"] = {}
    for k in (8, 7):
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(cy.reshape(-1, 1))
        order = np.argsort(km.cluster_centers_.ravel())
        sizes = [int((km.labels_ == c).sum()) for c in order]
        centers_y = [round(float(km.cluster_centers_[c, 0]), 1) for c in order]
        report["kmeans"][str(k)] = {"sizes": sizes, "centers_y": centers_y}
        print("k-means k=%d: ขนาดกลุ่ม (บนลงล่าง) %s  จุดศูนย์กลาง y %s" % (k, sizes, centers_y))

    # ---------- 6) ช่องว่าง 10 ค่าที่ใหญ่ที่สุดของพิกัด y ที่เรียงแล้ว
    ys = np.sort(cy)
    gaps = np.diff(ys)
    top = np.argsort(gaps)[::-1][:10]
    report["top_gaps"] = [{"gap": round(float(gaps[i]), 2), "from_y": round(float(ys[i]), 1),
                           "to_y": round(float(ys[i + 1]), 1)} for i in top]
    print("ช่องว่าง 10 ค่าที่ใหญ่ที่สุดของพิกัด y ที่เรียงแล้ว (ช่องว่าง: จาก y -> ถึง y):")
    for g in report["top_gaps"]:
        print("  %7.2f : %7.1f -> %7.1f" % (g["gap"], g["from_y"], g["to_y"]))

    # ---------- 7) เก็บผล
    os.makedirs(RESULTS_DIR, exist_ok=True)
    stem = "10_layout_y%g_x%g" % (args.eps_y, args.eps_x)
    out = os.path.join(RESULTS_DIR, stem + ".png")
    cv2.imwrite(out, vis)
    print("บันทึก", out)
    out = os.path.join(RESULTS_DIR, stem + ".json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("บันทึก", out)


if __name__ == "__main__":
    main()
