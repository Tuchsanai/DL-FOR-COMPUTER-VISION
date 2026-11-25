"""ขั้นที่ 5: ทำภาพให้คมขึ้นด้วย unsharp mask แล้ววัด PSNR / SSIM เทียบภาพต้นฉบับ

วิธีรัน (ใน container deep_vision_5090_vllm ที่โฟลเดอร์ week02/lab2_filter/02_lab):
    python code/sharpen.py <ภาพที่จะทำให้คม> <ภาพต้นฉบับ> <amount>
ตัวอย่าง:
    python code/sharpen.py data/taj_noisy_a.png ../../../images/Taj_Mahal.jpg 1.0
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity

LAB_DIR = Path(__file__).resolve().parents[1]      # .../week02/lab2_filter/02_lab
REPO_DIR = Path(__file__).resolve().parents[4]     # โฟลเดอร์รีโป
OUT_DIR = LAB_DIR / "results"
SIGMA = 2.0                                        # sigma ของ Gaussian blur ใน unsharp mask


def find_file(text):
    """หาไฟล์จากที่อยู่ที่พิมพ์มา: ลองตามที่พิมพ์ก่อน แล้วลองใน 02_lab, 02_lab/data, และ images ของรีโป"""
    p = Path(text)
    candidates = [p, LAB_DIR / p, LAB_DIR / "data" / p.name, REPO_DIR / p, REPO_DIR / "images" / p.name]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"หาไฟล์ไม่เจอ: {text}")


def read_color(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)   # BGR uint8
    if img is None:
        raise ValueError(f"อ่านภาพไม่ได้: {path}")
    return img


def metrics(reference, img):
    """PSNR (dB) และ SSIM บนภาพสี เทียบกับภาพต้นฉบับ"""
    psnr = cv2.PSNR(reference, img)
    ssim = structural_similarity(reference, img, channel_axis=2, data_range=255)
    return float(psnr), float(ssim)


def unsharp_mask(img, amount, sigma=SIGMA):
    """ภาพคม = ภาพ + amount x (ภาพ - ภาพเบลอ)  คำนวณเป็นทศนิยมแล้วตัดเข้าช่วง 0..255"""
    img_f = img.astype(np.float32)
    blur_f = cv2.GaussianBlur(img_f, (0, 0), sigma)          # ksize=(0,0): OpenCV เลือกขนาด kernel จาก sigma
    sharp_f = img_f + amount * (img_f - blur_f)
    n_low = int((sharp_f < 0).sum())                         # จำนวนค่าที่หลุดช่วง (นับทีละช่องสี)
    n_high = int((sharp_f > 255).sum())
    sharp = np.clip(np.rint(sharp_f), 0, 255).astype(np.uint8)   # ตัดค่า ไม่ปล่อยให้วนกลับ
    return sharp, n_low, n_high


def label(img, text):
    bar = np.zeros((30, img.shape[1], 3), dtype=np.uint8)
    cv2.putText(bar, text, (5, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    parser = argparse.ArgumentParser(description="unsharp mask + PSNR/SSIM")
    parser.add_argument("image", help="ไฟล์ภาพที่จะทำให้คม")
    parser.add_argument("original", help="ไฟล์ภาพต้นฉบับที่ใช้วัดผล")
    parser.add_argument("amount", type=float, help="ค่า amount (เช่น 0.5, 1.0, 2.0)")
    args = parser.parse_args()

    img_path = find_file(args.image)
    orig_path = find_file(args.original)
    img = read_color(img_path)
    orig = read_color(orig_path)
    if img.shape != orig.shape:
        raise ValueError(f"ขนาดภาพไม่เท่ากัน: {img.shape} / {orig.shape}")

    sharp, n_low, n_high = unsharp_mask(img, args.amount)

    psnr_before, ssim_before = metrics(orig, img)
    psnr_after, ssim_after = metrics(orig, sharp)
    n_values = img.size

    print(f"ภาพ: {img_path.name}   ภาพต้นฉบับ: {orig_path.name}   ขนาดภาพ {img.shape}")
    print(f"amount = {args.amount:g}   sigma = {SIGMA:g}")
    print(f"{'ภาพ':<16}{'PSNR (dB)':>12}{'SSIM':>10}")
    print(f"{'ก่อนทำให้คม':<16}{psnr_before:>12.4f}{ssim_before:>10.4f}")
    print(f"{'หลังทำให้คม':<16}{psnr_after:>12.4f}{ssim_after:>10.4f}")
    print(f"{'เปลี่ยนไป':<16}{psnr_after - psnr_before:>+12.4f}{ssim_after - ssim_before:>+10.4f}")
    print(f"ค่าที่ถูกตัดเพราะหลุดช่วง: ต่ำกว่า 0 = {n_low} ({n_low / n_values * 100:.3f}%)   "
          f"เกิน 255 = {n_high} ({n_high / n_values * 100:.3f}%)")

    # ---------- ภาพซูมกลางภาพ 200x200 ----------
    h, w = orig.shape[:2]
    size = 200
    r0, c0 = (h - size) // 2, (w - size) // 2

    def crop(x):
        return x[r0:r0 + size, c0:c0 + size]

    tiles = [
        label(crop(orig), "original"),
        label(crop(img), f"before {psnr_before:.2f}dB"),
        label(crop(sharp), f"amount {args.amount:g}: {psnr_after:.2f}dB"),
    ]
    grid = cv2.resize(np.hstack(tiles), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    zoom_path = OUT_DIR / f"5_{img_path.stem}_amount{args.amount:g}_zoom.jpg"
    cv2.imwrite(str(zoom_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"บันทึก: {zoom_path}")


if __name__ == "__main__":
    main()
