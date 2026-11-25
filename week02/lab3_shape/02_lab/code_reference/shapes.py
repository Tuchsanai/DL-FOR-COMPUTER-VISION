"""shapes.py - หา contour ของรูปทรงใน bunchofshapes.jpg แล้ววัดและจำแนกรูปทรง
และนับ contour ของ house.jpg ด้วย RETR_EXTERNAL กับ RETR_TREE

วิธีรัน (รันจากโฟลเดอร์ 02_lab):
    python code/shapes.py --channel gray --eps 0.02
    python code/shapes.py --channel s --eps 0.04
"""
import argparse
import math
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LAB_DIR = os.path.normpath(os.path.join(HERE, ".."))
REPO_DIR = os.path.normpath(os.path.join(LAB_DIR, "..", "..", ".."))
SHAPES_PATH = os.path.join(REPO_DIR, "images", "bunchofshapes.jpg")
HOUSE_PATH = os.path.join(REPO_DIR, "images", "house.jpg")
RESULTS_DIR = os.path.join(LAB_DIR, "results")

MIN_AREA = 100          # ตัด contour ที่พื้นที่น้อยกว่านี้
CIRCULARITY_MIN = 0.80  # วงกลมต้องมี circularity ตั้งแต่ค่านี้

NAMES_TH = {"triangle": "สามเหลี่ยม", "rectangle": "สี่เหลี่ยม",
            "circle": "วงกลม", "unknown": "ไม่ทราบ"}


def parse_args():
    p = argparse.ArgumentParser(description="หา contour วัด และจำแนกรูปทรง")
    p.add_argument("--channel", choices=["gray", "s"], default="gray",
                   help="ช่องที่ใช้แบ่งขาวดำ: gray = ภาพเทา, s = ช่อง S ของ HSV")
    p.add_argument("--eps", type=float, default=0.02,
                   help="epsilon ของ approxPolyDP เป็นสัดส่วนของเส้นรอบรูป")
    return p.parse_args()


def binarize(bgr, channel):
    """Otsu บนช่องที่เลือก ให้รูปทรงเป็นสีขาว (กลับสีถ้าขอบภาพส่วนใหญ่ขาว)"""
    if channel == "s":
        src = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 1]
    else:
        src = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    src = np.ascontiguousarray(src)
    t, binary = cv2.threshold(src, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]])
    inverted = bool(np.mean(border > 0) > 0.5)
    if inverted:
        binary = cv2.bitwise_not(binary)
    return binary, float(t), inverted


def classify(n_corners, circularity):
    if n_corners == 3:
        return "triangle"
    if n_corners == 4:
        return "rectangle"
    if n_corners > 4 and circularity >= CIRCULARITY_MIN:
        return "circle"
    return "unknown"


def measure(contour, eps_ratio):
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    m = cv2.moments(contour)
    if m["m00"] != 0:
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    else:  # contour เสื่อม (พื้นที่ 0) ใช้ค่าเฉลี่ยของจุดแทน
        pts = np.asarray(contour).reshape(-1, 2)
        cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
    circularity = 4.0 * math.pi * area / (perimeter ** 2) if perimeter > 0 else 0.0
    approx = cv2.approxPolyDP(contour, eps_ratio * perimeter, True)
    n_corners = len(approx)
    return {"area": area, "perimeter": perimeter, "cx": cx, "cy": cy,
            "circularity": circularity, "corners": n_corners,
            "shape": classify(n_corners, circularity)}


def analyse_shapes(channel, eps_ratio):
    bgr = cv2.imread(SHAPES_PATH, cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit("อ่านภาพไม่ได้: %s" % SHAPES_PATH)
    binary, t, inverted = binarize(bgr, channel)
    print("=== bunchofshapes.jpg  ขนาด %dx%d ===" % (bgr.shape[1], bgr.shape[0]))
    print("ช่อง: %s  Otsu threshold = %.0f  กลับสี: %s  epsilon = %g x เส้นรอบรูป"
          % (channel, t, "ใช่" if inverted else "ไม่", eps_ratio))

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    n_found = len(contours)
    contours = [c for c in contours if cv2.contourArea(c) >= MIN_AREA]
    contours.sort(key=lambda c: cv2.boundingRect(c)[0])  # ซ้ายไปขวา ตามขอบซ้ายของกรอบ
    print("contour ชั้นนอกสุดทั้งหมด %d ชิ้น  เหลือหลังตัดพื้นที่ < %d: %d ชิ้น"
          % (n_found, MIN_AREA, len(contours)))

    print("%3s %10s %10s %16s %12s %5s  %s"
          % ("#", "พื้นที่", "เส้นรอบรูป", "ศูนย์กลาง (x,y)", "circularity", "มุม", "รูปทรง"))
    vis = bgr.copy()
    counts = {}
    for i, c in enumerate(contours, start=1):
        r = measure(c, eps_ratio)
        counts[r["shape"]] = counts.get(r["shape"], 0) + 1
        print("%3d %10.1f %10.1f %16s %12.3f %5d  %s (%s)"
              % (i, r["area"], r["perimeter"], "(%.1f, %.1f)" % (r["cx"], r["cy"]),
                 r["circularity"], r["corners"], NAMES_TH[r["shape"]], r["shape"]))
        cv2.drawContours(vis, [c], -1, (0, 255, 0), 2)
        center = (int(round(r["cx"])), int(round(r["cy"])))
        cv2.circle(vis, center, 3, (0, 0, 255), -1)
        label = "%d %s" % (i, r["shape"])
        org = (center[0] - 40, center[1] - 8)
        cv2.putText(vis, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(vis, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    print("สรุปจำนวน: " + ", ".join("%s %d" % (NAMES_TH[k], v) for k, v in sorted(counts.items())))

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "4_%s_eps%g.png" % (channel, eps_ratio))
    cv2.imwrite(out_path, vis)
    print("บันทึกภาพที่: %s" % out_path)


def count_house_contours():
    bgr = cv2.imread(HOUSE_PATH, cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit("อ่านภาพไม่ได้: %s" % HOUSE_PATH)
    binary, t, inverted = binarize(bgr, "gray")
    print()
    print("=== house.jpg  ขนาด %dx%d  (Otsu บนภาพเทา threshold = %.0f  กลับสี: %s) ==="
          % (bgr.shape[1], bgr.shape[0], t, "ใช่" if inverted else "ไม่"))
    for mode_name, mode in (("RETR_EXTERNAL", cv2.RETR_EXTERNAL), ("RETR_TREE", cv2.RETR_TREE)):
        contours, hierarchy = cv2.findContours(binary, mode, cv2.CHAIN_APPROX_SIMPLE)
        print("%s: %d contour" % (mode_name, len(contours)))
        if len(contours) == 0:
            continue
        # hierarchy ของแต่ละ contour = [next, previous, first_child, parent]
        h = np.asarray(hierarchy).reshape(-1, 4)
        print("  %3s  %-28s %10s" % ("#", "[next, prev, child, parent]", "พื้นที่"))
        for i, c in enumerate(contours):
            print("  %3d  %-28s %10.1f" % (i, str(h[i].tolist()), cv2.contourArea(c)))


def main():
    args = parse_args()
    if args.eps <= 0:
        raise SystemExit("--eps ต้องมากกว่า 0")
    analyse_shapes(args.channel, args.eps)
    count_house_contours()


if __name__ == "__main__":
    main()
