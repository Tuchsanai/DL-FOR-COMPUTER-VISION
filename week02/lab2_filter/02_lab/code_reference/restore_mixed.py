"""ขั้นที่ 7: กู้ภาพที่เสียหลายแบบพร้อมกันด้วยตัวกรองหลายขั้นต่อกัน วัดผลหลังทุกขั้น และเทียบลำดับ

วิธีรัน (ใน container deep_vision_5090_vllm ที่โฟลเดอร์ week02/lab2_filter/02_lab):
    python code/restore_mixed.py <ภาพที่เสีย> <ภาพต้นฉบับ>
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

ZOOM_R0, ZOOM_C0, ZOOM_SIZE = 380, 300, 160        # บริเวณซูม: เริ่มแถว 380 คอลัมน์ 300 ขนาด 160x160


# ---------- ตัวกรองแต่ละขั้น ----------
def median3(img):
    return cv2.medianBlur(img, 3)


def bilateral(img):
    return cv2.bilateralFilter(img, 9, 40, 5)                 # d=9, sigmaColor=40, sigmaSpace=5


def unsharp(img, amount=0.3, sigma=2.0):
    """ภาพคม = ภาพ + amount x (ภาพ - ภาพเบลอ)  คำนวณเป็นทศนิยมแล้วตัดเข้าช่วง 0..255"""
    img_f = img.astype(np.float32)
    blur_f = cv2.GaussianBlur(img_f, (0, 0), sigma)
    return np.clip(np.rint(img_f + amount * (img_f - blur_f)), 0, 255).astype(np.uint8)


def nlm(img):
    return cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)   # h=hColor=10, แพตช์ 7, ค้นหา 21


def gauss5(img):
    return cv2.GaussianBlur(img, (5, 5), 0)                   # sigma คำนวณจากขนาด kernel (1.1)


# ---------- pipeline: รายการของ (ชื่อขั้น, ฟังก์ชัน) ตามลำดับ ----------
PIPELINES = {
    "A": [("median 3x3", median3), ("bilateral 9,40,5", bilateral), ("unsharp 0.3", unsharp)],
    "B": [("median 3x3", median3), ("NLM h=10", nlm)],
    "C": [("gaussian 5x5", gauss5), ("median 3x3", median3)],
    "D": [("bilateral 9,40,5", bilateral), ("median 3x3", median3)],
}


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
    psnr = cv2.PSNR(reference, img)
    ssim = structural_similarity(reference, img, channel_axis=2, data_range=255)
    return float(psnr), float(ssim)


def label(img, text):
    bar = np.zeros((30, img.shape[1], 3), dtype=np.uint8)
    cv2.putText(bar, text, (3, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    parser = argparse.ArgumentParser(description="กู้ภาพด้วยตัวกรองหลายขั้นต่อกัน 4 pipeline")
    parser.add_argument("damaged", help="ไฟล์ภาพที่เสีย")
    parser.add_argument("original", help="ไฟล์ภาพต้นฉบับ")
    args = parser.parse_args()

    dmg_path = find_file(args.damaged)
    orig_path = find_file(args.original)
    damaged = read_color(dmg_path)
    orig = read_color(orig_path)
    if damaged.shape != orig.shape:
        raise ValueError(f"ขนาดภาพไม่เท่ากัน: {damaged.shape} / {orig.shape}")

    def crop(x):
        return x[ZOOM_R0:ZOOM_R0 + ZOOM_SIZE, ZOOM_C0:ZOOM_C0 + ZOOM_SIZE]

    psnr0, ssim0 = metrics(orig, damaged)
    print(f"ภาพที่เสีย: {dmg_path.name}   ภาพต้นฉบับ: {orig_path.name}   ขนาดภาพ {orig.shape}")
    print(f"{'pipeline / ขั้น':<34}{'PSNR (dB)':>12}{'SSIM':>10}{'เปลี่ยน PSNR':>14}")
    print(f"{'ภาพที่เสีย (ก่อนกรอง)':<34}{psnr0:>12.4f}{ssim0:>10.4f}")

    result = {
        "damaged_image": dmg_path.name,
        "original_image": orig_path.name,
        "zoom_region": {"row0": ZOOM_R0, "col0": ZOOM_C0, "size": ZOOM_SIZE},
        "damaged": {"psnr": round(psnr0, 4), "ssim": round(ssim0, 4)},
        "pipelines": {},
    }
    tiles = [label(crop(orig), "original"), label(crop(damaged), f"damaged {psnr0:.2f}dB")]

    # ---------- รันทุก pipeline และวัดผลหลังทุกขั้น ----------
    for name, steps in PIPELINES.items():
        print(f"--- pipeline {name}: " + " -> ".join(s for s, _ in steps) + " ---")
        img = damaged
        prev_psnr = psnr0
        rows = []
        for i, (step_name, func) in enumerate(steps, start=1):
            img = func(img)                                   # ผลของขั้นก่อนเป็นภาพเข้าของขั้นนี้
            psnr, ssim = metrics(orig, img)
            print(f"{name}{i} {step_name:<31}{psnr:>12.4f}{ssim:>10.4f}{psnr - prev_psnr:>+14.4f}")
            rows.append({"step": i, "filter": step_name, "psnr": round(psnr, 4), "ssim": round(ssim, 4),
                         "psnr_change": round(psnr - prev_psnr, 4)})
            tiles.append(label(crop(img), f"{name}{i} {step_name} {psnr:.2f}"))
            prev_psnr = psnr
        result["pipelines"][name] = {
            "order": [s for s, _ in steps],
            "steps": rows,
            "final": {"psnr": rows[-1]["psnr"], "ssim": rows[-1]["ssim"]},
        }

    # ---------- สรุปผลสุดท้ายของแต่ละ pipeline ----------
    print("\n=== ผลสุดท้ายของแต่ละ pipeline ===")
    for name, p in result["pipelines"].items():
        print(f"{name}: {' -> '.join(p['order']):<52} PSNR {p['final']['psnr']:.4f} dB   SSIM {p['final']['ssim']:.4f}")
    best_psnr = max(result["pipelines"], key=lambda n: result["pipelines"][n]["final"]["psnr"])
    best_ssim = max(result["pipelines"], key=lambda n: result["pipelines"][n]["final"]["ssim"])
    result["best_final_psnr"] = best_psnr
    result["best_final_ssim"] = best_ssim
    print(f"PSNR สุดท้ายสูงสุด: pipeline {best_psnr}   SSIM สุดท้ายสูงสุด: pipeline {best_ssim}")

    # ---------- เก็บผล ----------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base = f"7_{dmg_path.stem}"
    json_path = OUT_DIR / f"{base}.json"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    # ภาพซูม: 11 ภาพ (ต้นฉบับ, ภาพที่เสีย, ผล 9 ขั้น) จัดเป็น 3 แถว x 4 คอลัมน์
    blank = np.zeros_like(tiles[0])
    while len(tiles) % 4 != 0:
        tiles.append(blank)
    rows_img = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    grid = cv2.resize(np.vstack(rows_img), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    zoom_path = OUT_DIR / f"{base}_zoom.jpg"
    cv2.imwrite(str(zoom_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 95])

    print(f"\nบันทึก: {json_path}")
    print(f"บันทึก: {zoom_path}")


if __name__ == "__main__":
    main()
