"""crack.py - หารอยร้าวบนเปลือกไข่ในภาพ cegg.jpg ด้วย mask สี HSV + Canny

วิธีรัน (รันจากโฟลเดอร์ 02_lab):
    python code/crack.py --low 50 --high 150 --erode 15
    (--erode 0 คือไม่หด mask)
"""
import argparse
import os

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
LAB_DIR = os.path.normpath(os.path.join(HERE, ".."))
REPO_DIR = os.path.normpath(os.path.join(LAB_DIR, "..", "..", ".."))
IMAGE_PATH = os.path.join(REPO_DIR, "images", "cegg.jpg")
RESULTS_DIR = os.path.join(LAB_DIR, "results")

# ช่วงสีของไข่ (น้ำตาลส้ม) ใน HSV ของ OpenCV: H 0-30, S >= 60, V >= 50
HSV_LOW = np.array([0, 60, 50], dtype=np.uint8)
HSV_HIGH = np.array([30, 255, 255], dtype=np.uint8)


def parse_args():
    p = argparse.ArgumentParser(description="หารอยร้าวบนเปลือกไข่")
    p.add_argument("--low", type=float, default=50, help="threshold ต่ำของ Canny")
    p.add_argument("--high", type=float, default=150, help="threshold สูงของ Canny")
    p.add_argument("--erode", type=int, default=0,
                   help="ขนาด kernel วงรีที่ใช้หด mask ของไข่ (0 = ไม่หด)")
    return p.parse_args()


def egg_mask(bgr, erode_size):
    """mask ของไข่: เลือกสีใน HSV -> เก็บชิ้นใหญ่สุด -> ถมให้เต็ม -> หดด้วย erosion"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    color = cv2.inRange(hsv, HSV_LOW, HSV_HIGH)

    contours, _ = cv2.findContours(color, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        raise SystemExit("ไม่พบพิกเซลสีไข่ในภาพ")
    biggest = max(contours, key=cv2.contourArea)
    mask = np.zeros(color.shape, dtype=np.uint8)
    # วาดเส้นรอบรูปของชิ้นใหญ่สุดแบบระบายทึบ = ถมรูข้างในให้เต็ม
    cv2.drawContours(mask, [biggest], -1, 255, thickness=cv2.FILLED)

    if erode_size > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_size, erode_size))
        mask = cv2.erode(mask, kernel)
    return mask


def main():
    args = parse_args()
    if args.erode < 0:
        raise SystemExit("--erode ต้องไม่ติดลบ")

    bgr = cv2.imread(IMAGE_PATH, cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit("อ่านภาพไม่ได้: %s" % IMAGE_PATH)

    # 2) mask ของไข่
    mask = egg_mask(bgr, args.erode)

    # 3) ลด noise แล้วหาขอบ
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    smooth = cv2.bilateralFilter(gray, 9, 50, 50)
    edges = cv2.Canny(smooth, args.low, args.high)

    # 4) นับพิกเซลขอบ
    edges_in = cv2.bitwise_and(edges, mask)
    n_all = int(np.count_nonzero(edges))
    n_in = int(np.count_nonzero(edges_in))
    n_mask = int(np.count_nonzero(mask))
    print("ภาพ: %s  ขนาด %dx%d" % (IMAGE_PATH, bgr.shape[1], bgr.shape[0]))
    print("Canny low=%g high=%g  หด mask ด้วย kernel=%d" % (args.low, args.high, args.erode))
    print("พื้นที่ mask ของไข่: %d พิกเซล" % n_mask)
    print("พิกเซลขอบทั้งภาพ: %d" % n_all)
    print("พิกเซลขอบใน mask ของไข่: %d" % n_in)

    # 5) ภาพเทียบ 4 ช่อง
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    overlay = rgb.copy()
    # ขยายเส้นขอบเล็กน้อยให้มองเห็นง่ายเวลาวาดทับ (ไม่มีผลกับจำนวนที่นับ)
    thick = cv2.dilate(edges_in, np.ones((3, 3), np.uint8))
    overlay[thick > 0] = (0, 255, 0)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    panels = [
        ("Original", rgb, None),
        ("Egg mask (erode=%d): %d px" % (args.erode, n_mask), mask, "gray"),
        ("Canny edges, whole image: %d px" % n_all, edges, "gray"),
        ("Edges inside mask: %d px" % n_in, overlay, None),
    ]
    for ax, (title, im, cmap) in zip(axes.ravel(), panels):
        ax.imshow(im, cmap=cmap)
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle("Canny low=%g high=%g, mask erode=%d" % (args.low, args.high, args.erode))
    fig.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "3_low%g_high%g_erode%d.png"
                            % (args.low, args.high, args.erode))
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print("บันทึกภาพเทียบที่: %s" % out_path)


if __name__ == "__main__":
    main()
