"""fingers.py - นับนิ้วจากภาพรูปมือด้วย convex hull และ convexity defects

วิธีรัน (รันจากโฟลเดอร์ 02_lab):
    python code/fingers.py hand.jpg --depth 20
    (ถ้าไม่พบไฟล์ตาม path ที่ให้ จะหาในโฟลเดอร์ images ของรีโปให้)
"""
import argparse
import math
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LAB_DIR = os.path.normpath(os.path.join(HERE, ".."))
REPO_DIR = os.path.normpath(os.path.join(LAB_DIR, "..", "..", ".."))
IMAGES_DIR = os.path.join(REPO_DIR, "images")
RESULTS_DIR = os.path.join(LAB_DIR, "results")

MAX_ANGLE_DEG = 90.0  # ร่องระหว่างนิ้วต้องมีมุมที่จุดลึกสุดน้อยกว่าค่านี้


def parse_args():
    p = argparse.ArgumentParser(description="นับนิ้วด้วย convexity defects")
    p.add_argument("image", help="ไฟล์ภาพรูปมือ เช่น hand.jpg")
    p.add_argument("--depth", type=float, default=20.0,
                   help="ความลึกขั้นต่ำของ defect ที่จะนับ (พิกเซล)")
    return p.parse_args()


def resolve_image(path):
    """ใช้ path ที่ให้มาถ้ามีอยู่จริง ไม่อย่างนั้นลองหาในโฟลเดอร์ images ของรีโป"""
    if os.path.isfile(path):
        return path
    alt = os.path.join(IMAGES_DIR, os.path.basename(path))
    if os.path.isfile(alt):
        return alt
    raise SystemExit("ไม่พบไฟล์ภาพ: %s (และไม่พบใน %s)" % (path, IMAGES_DIR))


def binarize(gray):
    """Otsu บนภาพเทา ให้วัตถุเป็นสีขาว (กลับสีถ้าขอบภาพส่วนใหญ่ขาว)"""
    t, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]])
    inverted = bool(np.mean(border > 0) > 0.5)
    if inverted:
        binary = cv2.bitwise_not(binary)
    return binary, float(t), inverted


def angle_at(far, start, end):
    """มุม (องศา) ที่จุด far ระหว่างเส้นไป start กับเส้นไป end"""
    v1 = np.asarray(start, dtype=np.float64) - np.asarray(far, dtype=np.float64)
    v2 = np.asarray(end, dtype=np.float64) - np.asarray(far, dtype=np.float64)
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return 180.0
    cos = float(np.dot(v1, v2) / (n1 * n2))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def main():
    args = parse_args()
    image_path = resolve_image(args.image)
    bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit("อ่านภาพไม่ได้: %s" % image_path)

    # 2) แบ่งขาวดำ -> contour ใหญ่สุด -> convex hull -> solidity
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    binary, t, inverted = binarize(gray)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        raise SystemExit("ไม่พบ contour ในภาพ")
    cnt = max(contours, key=cv2.contourArea)
    pts = np.asarray(cnt).reshape(-1, 2)

    hull_pts = cv2.convexHull(cnt)                        # จุดของ hull (ไว้วาดและหาพื้นที่)
    hull_idx = cv2.convexHull(cnt, returnPoints=False)    # ดัชนีของจุด (ไว้หา defects)
    area = float(cv2.contourArea(cnt))
    hull_area = float(cv2.contourArea(hull_pts))
    solidity = area / hull_area if hull_area > 0 else 0.0

    print("ภาพ: %s  ขนาด %dx%d" % (image_path, bgr.shape[1], bgr.shape[0]))
    print("Otsu threshold = %.0f  กลับสี: %s  จำนวน contour ชั้นนอก: %d"
          % (t, "ใช่" if inverted else "ไม่", len(contours)))
    print("พื้นที่ contour = %.1f  พื้นที่ hull = %.1f  solidity = %.3f"
          % (area, hull_area, solidity))

    # 3) convexity defects
    defects = cv2.convexityDefects(cnt, hull_idx)
    rows = []
    if defects is not None:
        for s, e, f, d in np.asarray(defects).reshape(-1, 4):
            start, end, far = pts[int(s)], pts[int(e)], pts[int(f)]
            depth = float(d) / 256.0   # OpenCV เก็บความลึกเป็นค่าคูณ 256
            rows.append({"depth": depth, "angle": angle_at(far, start, end),
                         "start": start, "end": end, "far": far})
    rows.sort(key=lambda r: r["depth"], reverse=True)

    deep = [r for r in rows if r["depth"] > args.depth]
    deep_narrow = [r for r in deep if r["angle"] < MAX_ANGLE_DEG]

    # 4) พิมพ์ defect ทุกตัว เรียงจากลึกมากไปน้อย
    print("defect ทั้งหมด %d ตัว (เรียงจากลึกมากไปน้อย)" % len(rows))
    print("%3s %10s %10s %14s  %s" % ("#", "ลึก (px)", "มุม (องศา)", "จุดลึกสุด", "นับ"))
    for i, r in enumerate(rows, start=1):
        if r["depth"] > args.depth and r["angle"] < MAX_ANGLE_DEG:
            mark = "ลึก + มุม < 90"
        elif r["depth"] > args.depth:
            mark = "ลึก"
        else:
            mark = "-"
        print("%3d %10.1f %10.1f %14s  %s"
              % (i, r["depth"], r["angle"], "(%d, %d)" % (r["far"][0], r["far"][1]), mark))

    print("แบบที่ 1: defect ที่ลึกกว่า %g px = %d" % (args.depth, len(deep)))
    print("แบบที่ 2: defect ที่ลึกกว่า %g px และมุม < %g องศา = %d"
          % (args.depth, MAX_ANGLE_DEG, len(deep_narrow)))
    print("จำนวนนิ้ว = แบบที่ 2 + 1 = %d" % (len(deep_narrow) + 1))

    # 5) วาดผลทับภาพ
    vis = bgr.copy()
    cv2.drawContours(vis, [cnt], -1, (0, 255, 0), 2)        # contour สีเขียว
    cv2.drawContours(vis, [hull_pts], -1, (255, 0, 0), 2)   # hull สีน้ำเงิน
    for r in deep:
        far = (int(r["far"][0]), int(r["far"][1]))
        narrow = r["angle"] < MAX_ANGLE_DEG
        # แดง = นับเป็นร่องนิ้ว (แบบที่ 2), เหลือง = ลึกพอแต่มุมกว้าง (นับเฉพาะแบบที่ 1)
        color = (0, 0, 255) if narrow else (0, 255, 255)
        cv2.circle(vis, far, 8, color, -1)
        cv2.circle(vis, far, 8, (0, 0, 0), 1)
    text = "depth>%g: %d | +angle<90: %d | fingers=%d" % (
        args.depth, len(deep), len(deep_narrow), len(deep_narrow) + 1)
    cv2.putText(vis, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 4, cv2.LINE_AA)
    cv2.putText(vis, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stem = os.path.splitext(os.path.basename(image_path))[0]
    out_path = os.path.join(RESULTS_DIR, "5_%s_depth%g.png" % (stem, args.depth))
    cv2.imwrite(out_path, vis)
    print("บันทึกภาพที่: %s" % out_path)


if __name__ == "__main__":
    main()
