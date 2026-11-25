"""clean.py - ลบจุดดำเล็ก ๆ ออกจากผล adaptive threshold โดยไม่ทำให้ตัวหนังสือเสีย

วิธีรัน (รันจากโฟลเดอร์ 02_lab):
    python code/clean.py --method open --ksize 3      # opening ด้วย kernel วงรี 3x3
    python code/clean.py --method area --min-area 20  # ลบชิ้นที่พื้นที่ < 20 พิกเซล
"""
import argparse
import os

import cv2
import numpy as np
from skimage.morphology import skeletonize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
LAB_DIR = os.path.normpath(os.path.join(HERE, ".."))
IMAGE_PATH = os.path.join(LAB_DIR, "data", "page_shaded.png")
GT_PATH = os.path.join(LAB_DIR, "data", "page_gt.png")
RESULTS_DIR = os.path.join(LAB_DIR, "results")

BLOCK_SIZE = 31
C_VALUE = 10
# บริเวณที่ซูม: เริ่มแถว 20 คอลัมน์ 30 กว้าง 300 สูง 120
ZOOM_ROW, ZOOM_COL, ZOOM_W, ZOOM_H = 20, 30, 300, 120


def parse_args():
    p = argparse.ArgumentParser(description="ทำความสะอาดผล threshold")
    p.add_argument("--method", choices=["open", "area"], required=True,
                   help="open = opening ด้วย kernel วงรี, area = ลบชิ้นเล็กตามพื้นที่")
    p.add_argument("--ksize", type=int, default=3,
                   help="ขนาด kernel วงรีของ opening (ใช้กับ --method open)")
    p.add_argument("--min-area", type=int, default=20,
                   help="ลบชิ้นที่พื้นที่น้อยกว่าค่านี้ (ใช้กับ --method area)")
    return p.parse_args()


def ellipse_kernel(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def count_components(mask):
    """จำนวนชิ้นสีขาวแบบ 8 ทิศ (ไม่นับพื้นหลัง)"""
    n, _ = cv2.connectedComponents(mask, connectivity=8)
    return n - 1


def text_iou(mask, gt_mask):
    """IoU ของพิกเซลตัวหนังสือ (พิกเซล > 0) คิดทั้งภาพ"""
    a = mask > 0
    b = gt_mask > 0
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum()) / float(union) if union else 0.0


def clean_by_opening(mask, ksize):
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, ellipse_kernel(ksize))


def clean_by_area(mask, min_area):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = np.asarray(stats)[:, cv2.CC_STAT_AREA]
    keep = areas >= min_area
    keep[0] = False  # label 0 คือพื้นหลัง
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def stroke_width(gt_mask):
    """ความหนาเส้น = 2 x ระยะ (distance transform) - 1 อ่านบนเส้นแกนกลาง"""
    skel = skeletonize(gt_mask > 0)
    dist = cv2.distanceTransform(gt_mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    widths = 2.0 * dist[skel] - 1.0
    return widths


def main():
    args = parse_args()

    # 1) อ่านภาพ แล้วแบ่งขาวดำให้ตัวหนังสือเป็นสีขาวบนพื้นดำ
    gray = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE)
    gt = cv2.imread(GT_PATH, cv2.IMREAD_GRAYSCALE)
    if gray is None or gt is None:
        raise SystemExit("อ่านภาพหรือเฉลยไม่ได้: %s , %s" % (IMAGE_PATH, GT_PATH))
    before = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, BLOCK_SIZE, C_VALUE)
    # เฉลย: ตัวหนังสือ 0 กระดาษ 255 -> กลับเป็นตัวหนังสือ 255 พื้น 0 ให้ตรงกับผล
    gt_mask = np.where(gt < 128, 255, 0).astype(np.uint8)

    # 2) ทำความสะอาดตามวิธีที่เลือก
    if args.method == "open":
        if args.ksize < 1:
            raise SystemExit("--ksize ต้องเป็นจำนวนเต็มบวก")
        after = clean_by_opening(before, args.ksize)
        tag = "open_k%d" % args.ksize
        desc = "opening kernel วงรี %dx%d" % (args.ksize, args.ksize)
    else:
        after = clean_by_area(before, args.min_area)
        tag = "area_min%d" % args.min_area
        desc = "ลบชิ้นที่พื้นที่ < %d พิกเซล (8 ทิศ)" % args.min_area

    # 3) เทียบกับเฉลย (คิดทั้งภาพ)
    print("วิธีทำความสะอาด: %s" % desc)
    print("%-22s %10s %10s %14s" % ("ภาพ", "IoU", "จำนวนชิ้น", "พิกเซลตัวหนังสือ"))
    rows = [("ก่อนทำความสะอาด", before), ("หลังทำความสะอาด", after), ("เฉลย", gt_mask)]
    for name, m in rows:
        iou = "%.4f" % text_iou(m, gt_mask) if m is not gt_mask else "-"
        print("%-22s %10s %10d %14d" % (name, iou, count_components(m),
                                        int((m > 0).sum())))

    # 4) ความหนาของเส้นตัวหนังสือในเฉลย
    widths = stroke_width(gt_mask)
    print("ความหนาเส้นตัวหนังสือในเฉลย (2 x ระยะ - 1): มัธยฐาน = %.2f  สูงสุด = %.2f พิกเซล"
          % (float(np.median(widths)), float(widths.max())))

    # 5) erosion ของเฉลยด้วย kernel วงรีขนาด 2, 3, 5
    total = int((gt_mask > 0).sum())
    print("พิกเซลตัวหนังสือของเฉลย: %d" % total)
    for k in (2, 3, 5):
        eroded = cv2.erode(gt_mask, ellipse_kernel(k))
        left = int((eroded > 0).sum())
        print("  หลัง erosion kernel วงรี %dx%d เหลือ %d พิกเซล (%.1f%%)"
              % (k, k, left, 100.0 * left / total if total else 0.0))

    # 6) ภาพซูม: เฉลย / ก่อน / หลัง
    r0, c0 = ZOOM_ROW, ZOOM_COL
    sl = (slice(r0, r0 + ZOOM_H), slice(c0, c0 + ZOOM_W))
    panels = [
        ("Ground truth", gt_mask[sl]),
        ("Before cleaning (adaptive block=%d, C=%d)" % (BLOCK_SIZE, C_VALUE), before[sl]),
        ("After cleaning (%s)" % tag, after[sl]),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(10, 12))
    for ax, (title, im) in zip(axes, panels):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle("Zoom rows %d-%d, cols %d-%d" % (r0, r0 + ZOOM_H, c0, c0 + ZOOM_W))
    fig.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "2_%s.png" % tag)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print("บันทึกภาพซูมที่: %s" % out_path)


if __name__ == "__main__":
    main()
