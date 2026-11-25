"""coins_count.py - นับเหรียญที่วางติดกันใน challenge/coins.jpg ด้วย 3 วิธี
  1) erosion  2) ยอดของ distance transform  3) HoughCircles

วิธีรัน (รันจากโฟลเดอร์ 02_lab):
    python code/coins_count.py --window 41 --param2 30
"""
import argparse
import os

import cv2
import numpy as np
from sklearn.cluster import KMeans

HERE = os.path.dirname(os.path.abspath(__file__))
LAB_DIR = os.path.normpath(os.path.join(HERE, ".."))
IMAGE_PATH = os.path.join(LAB_DIR, "challenge", "coins.jpg")
RESULTS_DIR = os.path.join(LAB_DIR, "results")

ERODE_SIZES = (15, 45, 105, 165)   # ขนาด kernel วงรีของวิธีที่ 1
DT_BLUR_SIGMA = 3                  # sigma ของ Gaussian ที่เบลอ distance transform
DT_MIN = 30                        # ยอดต้องมีค่า distance transform (ก่อนเบลอ) มากกว่านี้
REF_WINDOW = 41                    # หน้าต่างของยอดอ้างอิงที่ใช้ตรวจวงของ Hough
MATCH_DIST = 20                    # วงของ Hough ต้องห่างจากยอดไม่เกินนี้จึงนับว่าตรง
SIZE_NAMES = ("small", "medium", "large")
SIZE_NAMES_TH = ("เล็ก", "กลาง", "ใหญ่")
SIZE_COLORS = ((255, 200, 0), (0, 200, 0), (0, 0, 255))  # BGR: ฟ้า เขียว แดง


def parse_args():
    p = argparse.ArgumentParser(description="นับเหรียญ 3 วิธี")
    p.add_argument("--window", type=int, default=41,
                   help="ขนาดหน้าต่างวงรีที่ใช้หายอดของ distance transform (พิกเซล)")
    p.add_argument("--param2", type=float, default=30,
                   help="param2 ของ HoughCircles (เกณฑ์คะแนนโหวตของจุดศูนย์กลาง)")
    return p.parse_args()


def ellipse(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def count_components(mask):
    n, _ = cv2.connectedComponents(mask, connectivity=8)
    return n - 1


def make_mask(gray):
    """mask ของเหรียญ: Gaussian 5x5 -> Otsu -> closing วงรี 9 -> opening วงรี 15"""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    t, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # ให้เหรียญเป็นสีขาว: ถ้าขอบภาพส่วนใหญ่เป็นขาว แปลว่าพื้นหลังขาว จึงกลับสี
    border = np.concatenate([binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]])
    inverted = bool(np.mean(border > 0) > 0.5)
    if inverted:
        binary = cv2.bitwise_not(binary)
    mask = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, ellipse(9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ellipse(15))
    return mask, float(t), inverted


def dt_peaks(mask, window):
    """ยอดของ distance transform -> list ของ (x, y, รัศมี)"""
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    smooth = cv2.GaussianBlur(dist, (0, 0), DT_BLUR_SIGMA)
    local_max = cv2.dilate(smooth, ellipse(window))          # ค่าสูงสุดในหน้าต่างรอบตัว
    peaks = ((smooth == local_max) & (dist > DT_MIN)).astype(np.uint8) * 255
    peaks = cv2.dilate(peaks, np.ones((9, 9), np.uint8))     # รวมจุดยอดที่ติดกัน
    n, _, _, centroids = cv2.connectedComponentsWithStats(peaks, connectivity=8)
    centroids = np.asarray(centroids).reshape(-1, 2)
    h, w = mask.shape
    coins = []
    for i in range(1, n):                                    # ข้าม label 0 (พื้นหลัง)
        x = min(max(int(round(centroids[i][0])), 0), w - 1)
        y = min(max(int(round(centroids[i][1])), 0), h - 1)
        coins.append((x, y, float(dist[y, x])))              # รัศมี = ค่า DT ที่จุดกลางของชิ้น
    return coins


def size_classes(radii):
    """แบ่งรัศมีเป็น 3 ขนาดด้วย k-means -> (class ของแต่ละเหรียญ, ศูนย์กลางกลุ่มเรียงน้อยไปมาก)"""
    data = np.asarray(radii, dtype=np.float64).reshape(-1, 1)
    km = KMeans(n_clusters=3, random_state=0, n_init=10).fit(data)
    order = np.argsort(km.cluster_centers_.ravel())          # กลุ่มรัศมีน้อย -> มาก
    rank = np.empty(3, dtype=int)
    rank[order] = np.arange(3)
    return rank[km.labels_], km.cluster_centers_.ravel()[order]


def main():
    args = parse_args()
    if args.window < 3:
        raise SystemExit("--window ต้องไม่น้อยกว่า 3")
    bgr = cv2.imread(IMAGE_PATH, cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit("อ่านภาพไม่ได้: %s" % IMAGE_PATH)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("ภาพ: %s  ขนาด %dx%d" % (IMAGE_PATH, bgr.shape[1], bgr.shape[0]))

    # ---------- mask ของเหรียญ ----------
    mask, t, inverted = make_mask(gray)
    print("mask: Otsu threshold = %.0f  กลับสี: %s  จำนวนชิ้นของ mask = %d"
          % (t, "ใช่" if inverted else "ไม่", count_components(mask)))
    cv2.imwrite(os.path.join(RESULTS_DIR, "6_mask.png"), mask)

    # ---------- วิธีที่ 1: erosion ----------
    print()
    print("วิธีที่ 1 erosion")
    for k in ERODE_SIZES:
        eroded = cv2.erode(mask, ellipse(k))
        print("  kernel วงรี %3d: %d ชิ้น  (เหลือ %d พิกเซล)"
              % (k, count_components(eroded), int(np.count_nonzero(eroded))))
        cv2.imwrite(os.path.join(RESULTS_DIR, "6_erode_k%d.png" % k), eroded)

    # ---------- วิธีที่ 2: ยอดของ distance transform ----------
    print()
    print("วิธีที่ 2 ยอดของ distance transform (หน้าต่าง %d)" % args.window)
    coins = dt_peaks(mask, args.window)
    print("  จำนวนเหรียญ = %d" % len(coins))
    radii = [c[2] for c in coins]
    vis2 = bgr.copy()
    if len(coins) >= 3:
        classes, centers = size_classes(radii)
        for j in range(3):
            print("  ขนาด%s: %d เหรียญ  (รัศมีเฉลี่ยของกลุ่ม %.1f px)"
                  % (SIZE_NAMES_TH[j], int(np.sum(classes == j)), centers[j]))
    else:
        classes = np.zeros(len(coins), dtype=int)
        print("  เหรียญน้อยกว่า 3 จึงไม่แบ่งขนาดด้วย k-means")
    if radii:
        print("  รัศมี: ต่ำสุด %.1f  มัธยฐาน %.1f  สูงสุด %.1f px"
              % (min(radii), float(np.median(radii)), max(radii)))
    print("  %3s %6s %6s %8s  %s" % ("#", "x", "y", "รัศมี", "ขนาด"))
    for i, ((x, y, r), cls) in enumerate(zip(coins, classes), start=1):
        print("  %3d %6d %6d %8.1f  %s" % (i, x, y, r, SIZE_NAMES_TH[int(cls)]))
        color = SIZE_COLORS[int(cls)]
        cv2.circle(vis2, (x, y), int(round(r)), color, 3)
        cv2.circle(vis2, (x, y), 4, color, -1)
        cv2.putText(vis2, str(i), (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 4, cv2.LINE_AA)
        cv2.putText(vis2, str(i), (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 0), 2, cv2.LINE_AA)
    out2 = os.path.join(RESULTS_DIR, "6_dt_win%d.png" % args.window)
    cv2.imwrite(out2, vis2)

    # ---------- วิธีที่ 3: HoughCircles ----------
    print()
    print("วิธีที่ 3 HoughCircles (param2 = %g)" % args.param2)
    med = cv2.medianBlur(gray, 7)
    found = cv2.HoughCircles(med, cv2.HOUGH_GRADIENT, dp=1.5, minDist=80,
                             param1=150, param2=args.param2, minRadius=35, maxRadius=130)
    if found is None:
        circles = np.zeros((0, 3), dtype=np.float32)
    else:
        found = np.asarray(found)
        circles = found.reshape(-1, found.shape[-1])[:, :3]

    # ยอดอ้างอิงใช้หน้าต่าง 41 เสมอ ไม่ขึ้นกับ --window
    ref = coins if args.window == REF_WINDOW else dt_peaks(mask, REF_WINDOW)
    ref_xy = np.array([[c[0], c[1]] for c in ref], dtype=np.float64).reshape(-1, 2)
    ref_r = np.array([c[2] for c in ref], dtype=np.float64)

    matched, extra, diffs = 0, 0, []
    hit = np.zeros(len(ref), dtype=bool)
    vis3 = bgr.copy()
    for cx, cy, cr in circles:
        ok = False
        if len(ref) > 0:
            d = np.hypot(ref_xy[:, 0] - cx, ref_xy[:, 1] - cy)
            j = int(np.argmin(d))
            if d[j] <= MATCH_DIST:
                ok = True
                hit[j] = True
                diffs.append(float(cr) - ref_r[j])
        if ok:
            matched += 1
        else:
            extra += 1
        color = (0, 200, 0) if ok else (0, 0, 255)   # เขียว = ตรงกับเหรียญ, แดง = วงเกิน
        cv2.circle(vis3, (int(round(cx)), int(round(cy))), int(round(cr)), color, 3)
        cv2.circle(vis3, (int(round(cx)), int(round(cy))), 4, color, -1)

    print("  จำนวนวงทั้งหมด = %d" % len(circles))
    print("  วงที่ตรงกับเหรียญ (ห่างจากยอดหน้าต่าง %d ไม่เกิน %d px) = %d"
          % (REF_WINDOW, MATCH_DIST, matched))
    print("  วงเกิน = %d" % extra)
    print("  เหรียญ (ยอดอ้างอิง %d จุด) ที่ไม่มีวงตรง = %d" % (len(ref), int(np.sum(~hit))))
    if diffs:
        print("  ค่าต่างของรัศมี (Hough - วิธีที่ 2): มัธยฐาน = %+.1f px  มัธยฐานของค่าสัมบูรณ์ = %.1f px"
              % (float(np.median(diffs)), float(np.median(np.abs(diffs)))))
    else:
        print("  ไม่มีวงที่ตรงกับเหรียญ จึงไม่มีค่าต่างของรัศมี")
    out3 = os.path.join(RESULTS_DIR, "6_hough_p%g.png" % args.param2)
    cv2.imwrite(out3, vis3)

    print()
    print("บันทึกภาพ: %s" % out2)
    print("บันทึกภาพ: %s" % out3)
    print("บันทึกภาพ: %s" % ", ".join("6_erode_k%d.png" % k for k in ERODE_SIZES))


if __name__ == "__main__":
    main()
