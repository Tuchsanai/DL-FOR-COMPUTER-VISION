"""coins_watershed.py - แบ่งพื้นที่ของเหรียญที่ติดกันใน challenge/coins.jpg
ด้วย marker-based watershed แล้ววัดเหรียญทีละเหรียญ

วิธีรัน (รันจากโฟลเดอร์ 02_lab):
    python code/coins_watershed.py --surface distance --mask gray
    python code/coins_watershed.py --surface color --mask color
"""
import argparse
import csv
import math
import os

import cv2
import numpy as np
from skimage.segmentation import watershed as sk_watershed

HERE = os.path.dirname(os.path.abspath(__file__))
LAB_DIR = os.path.normpath(os.path.join(HERE, ".."))
IMAGE_PATH = os.path.join(LAB_DIR, "challenge", "coins.jpg")
RESULTS_DIR = os.path.join(LAB_DIR, "results")

# ค่าของ marker (เหมือนขั้นที่ 6)
DT_BLUR_SIGMA = 3
PEAK_WINDOW = 41
DT_MIN = 30
# สีผ้า (พื้นหลัง) ใน HSV ของ OpenCV: H 95-135 และ S >= 60
CLOTH_LOW = np.array([95, 60, 0], dtype=np.uint8)
CLOTH_HIGH = np.array([135, 255, 255], dtype=np.uint8)
CIRC_MIN = 0.85
CSV_COLUMNS = ["id", "x", "y", "r_dist", "area", "r_eq", "circularity",
               "H", "S", "V", "L", "a", "b"]


def parse_args():
    p = argparse.ArgumentParser(description="marker-based watershed สำหรับเหรียญที่ติดกัน")
    p.add_argument("--surface", choices=["distance", "color"], default="distance",
                   help="ผิวที่ให้น้ำท่วม: distance = distance transform, color = ภาพสี")
    p.add_argument("--mask", choices=["gray", "color"], default="gray",
                   help="แบบของ mask: gray = Otsu อย่างเดียว, color = ตัดพิกเซลสีผ้าออกด้วย")
    return p.parse_args()


def ellipse(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def make_mask(bgr, kind):
    """mask ของเหรียญ (เหรียญ = 255)"""
    blur = cv2.GaussianBlur(bgr, (5, 5), 0)
    gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # ให้เหรียญเป็นสีขาว: ถ้าขอบภาพส่วนใหญ่ขาว แปลว่าพื้นหลังขาว จึงกลับสี
    border = np.concatenate([binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]])
    if np.mean(border > 0) > 0.5:
        binary = cv2.bitwise_not(binary)
    mask = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, ellipse(9))
    if kind == "color":
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
        cloth = cv2.inRange(hsv, CLOTH_LOW, CLOTH_HIGH)
        mask[cloth > 0] = 0                      # ตัดพิกเซลสีผ้าออกก่อน opening
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ellipse(15))
    return mask


def make_markers(mask):
    """marker จากยอดของ distance transform: 1 เลขต่อ 1 ยอด
    คืน (markers int32, dist, dict ของ label -> (x, y, r_dist))"""
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)       # ทศนิยม float32
    smooth = cv2.GaussianBlur(dist, (0, 0), DT_BLUR_SIGMA)
    local_max = cv2.dilate(smooth, ellipse(PEAK_WINDOW))
    peaks = ((smooth == local_max) & (dist > DT_MIN)).astype(np.uint8) * 255
    peaks = cv2.dilate(peaks, np.ones((9, 9), np.uint8))
    n, labels, _, centroids = cv2.connectedComponentsWithStats(peaks, connectivity=8)
    centroids = np.asarray(centroids).reshape(-1, 2)
    h, w = mask.shape
    info = {}
    for lab in range(1, n):
        x = min(max(int(round(centroids[lab][0])), 0), w - 1)
        y = min(max(int(round(centroids[lab][1])), 0), h - 1)
        info[lab] = (x, y, float(dist[y, x]))
    return labels.astype(np.int32), dist, info


def segment_distance(dist, markers, mask):
    """ผิว distance: ท่วมบน -distance (กลางเหรียญเป็นก้นแอ่ง) จำกัดให้อยู่ใน mask"""
    return sk_watershed(-dist.astype(np.float64), markers, mask=mask > 0).astype(np.int32)


def segment_color(bgr, markers, mask, n_coins):
    """ผิว color: cv2.watershed บนภาพสี  พื้นหลัง = นอก mask ที่ขยายด้วยวงรี 15"""
    m = markers.copy()
    sure_bg = cv2.dilate(mask, ellipse(15)) == 0
    bg_label = n_coins + 1
    m[sure_bg] = bg_label
    out = cv2.watershed(bgr, m)                  # เส้นแบ่ง = -1
    out = np.asarray(out).copy()
    out[(out == bg_label) | (out < 0)] = 0       # เหลือเฉพาะเลขของเหรียญ
    return out.astype(np.int32)


def measure(labels, info, bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab_img = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)   # 8 บิต: L 0-255, a และ b เลื่อน +128
    rows = []
    for lab, (px, py, r_dist) in sorted(info.items()):
        region = (labels == lab).astype(np.uint8) * 255
        area = int(np.count_nonzero(region))
        if area == 0:
            continue
        m = cv2.moments(region, binaryImage=True)
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt = max(contours, key=cv2.contourArea)
        perim = float(cv2.arcLength(cnt, True))
        c_area = float(cv2.contourArea(cnt))
        circ = 4.0 * math.pi * c_area / (perim ** 2) if perim > 0 else 0.0
        inner = cv2.erode(region, ellipse(9))        # หดเข้าเพื่อไม่เอาสีขอบเหรียญ/เงามาปน
        if np.count_nonzero(inner) == 0:
            inner = region
        sel = inner > 0
        H, S, V = [float(v) for v in hsv[sel].mean(axis=0)]
        L, a, b = [float(v) for v in lab_img[sel].mean(axis=0)]
        rows.append({"id": lab, "x": cx, "y": cy, "r_dist": r_dist, "area": area,
                     "r_eq": math.sqrt(area / math.pi), "circularity": circ,
                     "H": H, "S": S, "V": V, "L": L, "a": a, "b": b})
    return rows


def draw(bgr, labels, rows):
    rng = np.random.RandomState(0)
    colors = rng.randint(60, 256, size=(int(labels.max()) + 1, 3)).astype(np.uint8)
    colors[0] = 0
    paint = colors[labels]
    vis = np.where((labels > 0)[:, :, None],
                   (0.45 * bgr + 0.55 * paint).astype(np.uint8), bgr)
    for r in rows:
        org = (int(round(r["x"])) - 12, int(round(r["y"])) + 8)
        cv2.putText(vis, str(r["id"]), org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 5, cv2.LINE_AA)
        cv2.putText(vis, str(r["id"]), org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    return vis


def main():
    args = parse_args()
    bgr = cv2.imread(IMAGE_PATH, cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit("อ่านภาพไม่ได้: %s" % IMAGE_PATH)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    mask = make_mask(bgr, args.mask)
    markers, dist, info = make_markers(mask)
    if args.surface == "distance":
        labels = segment_distance(dist, markers, mask)
    else:
        labels = segment_color(bgr, markers, mask, len(info))
    rows = measure(labels, info, bgr)

    print("ภาพ: %s  ขนาด %dx%d" % (IMAGE_PATH, bgr.shape[1], bgr.shape[0]))
    print("ผิว: %s  mask: %s  พื้นที่ mask = %d พิกเซล  จำนวน marker = %d"
          % (args.surface, args.mask, int(np.count_nonzero(mask)), len(info)))
    n_mask, _ = cv2.connectedComponents(mask, connectivity=8)
    print("จำนวนชิ้นของ mask = %d" % (n_mask - 1))
    print("จำนวนชิ้น = %d" % len(rows))
    if rows:
        worst = min(rows, key=lambda r: r["circularity"])
        print("circularity ต่ำสุด = %.3f (id %d)" % (worst["circularity"], worst["id"]))
    print("จำนวนชิ้นที่ circularity >= %.2f = %d"
          % (CIRC_MIN, sum(1 for r in rows if r["circularity"] >= CIRC_MIN)))
    if rows:
        diffs = np.array([abs(r["r_eq"] - r["r_dist"]) for r in rows])
        print("ค่าต่าง |r_eq - r_dist|: มัธยฐาน = %.2f px  สูงสุด = %.2f px (id %d)"
              % (float(np.median(diffs)), float(diffs.max()), rows[int(np.argmax(diffs))]["id"]))

    print("ตารางของทุกชิ้น (เรียงตาม r_eq)")
    print("%3s %7s %7s %7s %8s %7s %6s %6s %6s %6s %6s %6s %6s"
          % ("id", "x", "y", "r_dist", "area", "r_eq", "circ", "H", "S", "V", "L", "a", "b"))
    for r in sorted(rows, key=lambda r: r["r_eq"]):
        print("%3d %7.1f %7.1f %7.1f %8d %7.1f %6.3f %6.1f %6.1f %6.1f %6.1f %6.1f %6.1f"
              % (r["id"], r["x"], r["y"], r["r_dist"], r["area"], r["r_eq"], r["circularity"],
                 r["H"], r["S"], r["V"], r["L"], r["a"], r["b"]))

    out_img = os.path.join(RESULTS_DIR, "7_watershed_%s_%s.png" % (args.surface, args.mask))
    cv2.imwrite(out_img, draw(bgr, labels, rows))
    print("บันทึกภาพที่: %s" % out_img)

    if args.surface == "distance":
        out_csv = os.path.join(RESULTS_DIR, "7_coins_%s.csv" % args.mask)
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(CSV_COLUMNS)
            for r in rows:   # เรียงตาม id
                w.writerow([r["id"], "%.1f" % r["x"], "%.1f" % r["y"], "%.2f" % r["r_dist"],
                            r["area"], "%.2f" % r["r_eq"], "%.4f" % r["circularity"],
                            "%.2f" % r["H"], "%.2f" % r["S"], "%.2f" % r["V"],
                            "%.2f" % r["L"], "%.2f" % r["a"], "%.2f" % r["b"]])
        print("บันทึกตารางที่: %s" % out_csv)


if __name__ == "__main__":
    main()
