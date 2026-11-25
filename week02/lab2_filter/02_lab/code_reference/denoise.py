"""ขั้นที่ 3: ลด noise ด้วยตัวกรอง 4 แบบ แล้ววัด PSNR / SSIM เทียบภาพต้นฉบับ

วิธีรัน (ใน container deep_vision_5090_vllm ที่โฟลเดอร์ week02/lab2_filter/02_lab):
    python code/denoise.py <ภาพที่มี noise> <ภาพต้นฉบับ> <ขนาด kernel>
ตัวอย่าง:
    python code/denoise.py data/taj_noisy_a.png ../../../images/Taj_Mahal.jpg 5
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity

LAB_DIR = Path(__file__).resolve().parents[1]      # .../week02/lab2_filter/02_lab
REPO_DIR = Path(__file__).resolve().parents[4]     # โฟลเดอร์รีโป
OUT_DIR = LAB_DIR / "results"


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


def label(img, text):
    bar = np.zeros((30, img.shape[1], 3), dtype=np.uint8)
    cv2.putText(bar, text, (5, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    parser = argparse.ArgumentParser(description="ลด noise ด้วย box / Gaussian / median / bilateral")
    parser.add_argument("noisy", help="ไฟล์ภาพที่มี noise")
    parser.add_argument("original", help="ไฟล์ภาพต้นฉบับ")
    parser.add_argument("ksize", type=int, help="ขนาด kernel (เลขคี่ตั้งแต่ 3 ขึ้นไป)")
    args = parser.parse_args()

    k = args.ksize
    if k < 3 or k % 2 == 0:
        parser.error("ขนาด kernel ต้องเป็นเลขคี่ตั้งแต่ 3 ขึ้นไป (median และ Gaussian รับเฉพาะเลขคี่)")

    noisy_path = find_file(args.noisy)
    orig_path = find_file(args.original)
    noisy = read_color(noisy_path)
    orig = read_color(orig_path)
    if noisy.shape != orig.shape:
        raise ValueError(f"ขนาดภาพไม่เท่ากัน: noisy {noisy.shape} / original {orig.shape}")

    # ---------- 2) กรอง 4 แบบ ด้วยขนาด kernel เดียวกัน ----------
    filtered = {
        "box": cv2.blur(noisy, (k, k)),
        "gaussian": cv2.GaussianBlur(noisy, (k, k), 0),          # sigma=0 -> OpenCV คำนวณจาก k เอง
        "median": cv2.medianBlur(noisy, k),
        "bilateral": cv2.bilateralFilter(noisy, k, 50, 50),      # d=k, sigmaColor=50, sigmaSpace=50
    }
    gauss_sigma = 0.3 * ((k - 1) * 0.5 - 1) + 0.8                # สูตรที่ OpenCV ใช้เมื่อ sigma=0

    # ---------- 3) PSNR / SSIM ----------
    rows = {"noisy": metrics(orig, noisy)}
    for name, img in filtered.items():
        rows[name] = metrics(orig, img)

    print(f"ภาพ noise  : {noisy_path.name}   ภาพต้นฉบับ: {orig_path.name}   ขนาดภาพ {orig.shape}")
    print(f"ขนาด kernel: {k}   (Gaussian sigma ที่ OpenCV คำนวณ = {gauss_sigma:.2f})")
    print(f"{'ภาพ':<12}{'PSNR (dB)':>12}{'SSIM':>10}")
    for name, (psnr, ssim) in rows.items():
        print(f"{name:<12}{psnr:>12.4f}{ssim:>10.4f}")
    best_psnr = max(filtered, key=lambda n: rows[n][0])
    best_ssim = max(filtered, key=lambda n: rows[n][1])
    print(f"PSNR สูงสุด: {best_psnr}   SSIM สูงสุด: {best_ssim}")

    # ---------- 4) เก็บผล ----------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base = f"3_{noisy_path.stem}_k{k}"

    # ภาพซูมกลางภาพ 200x200
    h, w = orig.shape[:2]
    size = 200
    r0, c0 = (h - size) // 2, (w - size) // 2

    def crop(img):
        return img[r0:r0 + size, c0:c0 + size]

    tiles = [label(crop(orig), "original"),
             label(crop(noisy), f"noisy {rows['noisy'][0]:.2f}dB")]
    for name, img in filtered.items():
        tiles.append(label(crop(img), f"{name} {rows[name][0]:.2f}dB"))
    grid = np.vstack([np.hstack(tiles[0:3]), np.hstack(tiles[3:6])])     # 2 แถว x 3 คอลัมน์
    grid = cv2.resize(grid, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    zoom_path = OUT_DIR / f"{base}_zoom.jpg"
    cv2.imwrite(str(zoom_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 95])

    # json
    result = {
        "noisy_image": noisy_path.name,
        "original_image": orig_path.name,
        "ksize": k,
        "gaussian_sigma": round(gauss_sigma, 4),
        "bilateral": {"d": k, "sigmaColor": 50, "sigmaSpace": 50},
        "zoom_region": {"row0": r0, "col0": c0, "size": size},
        "metrics": {name: {"psnr": round(psnr, 4), "ssim": round(ssim, 4)}
                    for name, (psnr, ssim) in rows.items()},
        "best_psnr": best_psnr,
        "best_ssim": best_ssim,
    }
    json_path = OUT_DIR / f"{base}.json"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"บันทึก: {zoom_path}")
    print(f"บันทึก: {json_path}")


if __name__ == "__main__":
    main()
