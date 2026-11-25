"""threshold.py - แบ่งภาพหน้ากระดาษเป็นขาวดำด้วย threshold 3 วิธี

วิธีรัน (รันจากโฟลเดอร์ 02_lab):
    python code/threshold.py <ไฟล์ภาพ> [--gt <ไฟล์เฉลย>] [--block 31] [--C 10]
"""
import argparse
import os

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")  # ไม่มีหน้าจอใน container จึงวาดลงไฟล์อย่างเดียว
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def parse_args():
    p = argparse.ArgumentParser(description="Global / Otsu / Adaptive threshold")
    p.add_argument("image", help="ไฟล์ภาพหน้ากระดาษ")
    p.add_argument("--gt", default=None,
                   help="ไฟล์เฉลย (ตัวหนังสือ = 0, กระดาษ = 255) ไม่ใส่ก็ได้")
    p.add_argument("--block", type=int, default=31,
                   help="blockSize ของ adaptive threshold (เลขคี่ >= 3)")
    p.add_argument("--C", type=float, default=10,
                   help="ค่า C ที่ลบออกจากค่าเฉลี่ยในหน้าต่างของ adaptive threshold")
    return p.parse_args()


def text_iou(binary, gt):
    """IoU ของพิกเซลตัวหนังสือ (พิกเซลค่า 0) ระหว่างผลกับเฉลย"""
    pred_text = binary == 0
    gt_text = gt == 0
    inter = np.logical_and(pred_text, gt_text).sum()
    union = np.logical_or(pred_text, gt_text).sum()
    return float(inter) / float(union) if union > 0 else 0.0


def main():
    args = parse_args()

    # blockSize ต้องเป็นเลขคี่และไม่น้อยกว่า 3
    if args.block < 3 or args.block % 2 == 0:
        raise SystemExit("blockSize ต้องเป็นเลขคี่ตั้งแต่ 3 ขึ้นไป (ได้ %d)" % args.block)

    # 1) อ่านภาพ แล้วแปลงเป็นภาพเทา
    img = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit("อ่านภาพไม่ได้: %s" % args.image)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 2) แบ่งขาวดำ 3 วิธี (ผล: ตัวหนังสือ = 0, กระดาษ = 255)
    _, th_global = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    otsu_t, th_otsu = cv2.threshold(gray, 0, 255,
                                    cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th_adapt = cv2.adaptiveThreshold(gray, 255,
                                     cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, args.block, args.C)

    results = [
        ("Global (T=127)", th_global),
        ("Otsu (T=%d)" % int(otsu_t), th_otsu),
        ("Adaptive Gaussian (block=%d, C=%g)" % (args.block, args.C), th_adapt),
    ]

    print("ภาพ: %s  ขนาด %dx%d" % (args.image, gray.shape[1], gray.shape[0]))
    print("ค่า threshold ที่ Otsu เลือก: %.0f" % otsu_t)
    print("adaptive: blockSize=%d  C=%g" % (args.block, args.C))

    # 3) เทียบกับเฉลย (ถ้ามี)
    gt = None
    if args.gt:
        gt = cv2.imread(args.gt, cv2.IMREAD_GRAYSCALE)
        if gt is None:
            raise SystemExit("อ่านไฟล์เฉลยไม่ได้: %s" % args.gt)
        if gt.shape != gray.shape:
            raise SystemExit("ขนาดเฉลย %s ไม่เท่ากับภาพ %s" % (gt.shape, gray.shape))
        # ทำเฉลยให้เป็น 0/255 ชัด ๆ เผื่อไฟล์ถูกบีบอัดจนมีค่ากลาง ๆ
        gt = np.where(gt < 128, 0, 255).astype(np.uint8)
        print("พิกเซลตัวหนังสือในเฉลย: %d" % int((gt == 0).sum()))

    print("%-40s %14s %8s" % ("วิธี", "พิกเซลตัวหนังสือ", "IoU"))
    for name, binary in results:
        n_text = int((binary == 0).sum())
        if gt is not None:
            print("%-40s %14d %8.4f" % (name, n_text, text_iou(binary, gt)))
        else:
            print("%-40s %14d %8s" % (name, n_text, "-"))

    # 4) ภาพเทียบ: ภาพเทาเดิม + ผล 3 วิธี
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    panels = [("Gray (original)", gray)] + results
    for ax, (title, im) in zip(axes.ravel(), panels):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        if gt is not None and im is not gray:
            title += "\nIoU=%.3f" % text_iou(im, gt)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.image))[0]
    out_path = os.path.join(RESULTS_DIR,
                            "1_%s_block%d_C%g.png" % (stem, args.block, args.C))
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print("บันทึกภาพเทียบที่: %s" % os.path.normpath(out_path))


if __name__ == "__main__":
    main()
