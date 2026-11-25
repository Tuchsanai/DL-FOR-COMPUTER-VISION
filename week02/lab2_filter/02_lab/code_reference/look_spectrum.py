"""ขั้นที่ 17: ดู log ของสเปกตรัมของ thai_text1.jpg, challenge/text_shaken.png และ text_shaken.png ที่ผ่าน median 3x3

วิธีรัน (ใน container deep_vision_5090_vllm ที่โฟลเดอร์ week02/lab2_filter/02_lab):
    python code/look_spectrum.py
"""
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]      # .../week02/lab2_filter/02_lab
REPO_DIR = Path(__file__).resolve().parents[4]     # โฟลเดอร์รีโป
ORIG_PATH = REPO_DIR / "images" / "thai_text1.jpg"
SHAKEN_PATH = LAB_DIR / "challenge" / "text_shaken.png"
OUT_PATH = LAB_DIR / "results" / "17_look.png"


def log_spectrum(img_bgr):
    """ภาพเทา -> ลบค่าเฉลี่ย -> คูณ Hann window -> DFT 2 มิติ -> log(1 + |F|) โดยย้ายความถี่ 0 มาไว้กลางภาพ"""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    h, w = gray.shape
    window = np.hanning(h)[:, None] * np.hanning(w)[None, :]
    F = np.fft.fftshift(np.fft.fft2((gray - gray.mean()) * window))
    return np.log1p(np.abs(F))


def main():
    orig = cv2.imread(str(ORIG_PATH), cv2.IMREAD_COLOR)
    shaken = cv2.imread(str(SHAKEN_PATH), cv2.IMREAD_COLOR)
    if orig is None or shaken is None:
        raise ValueError("อ่านภาพไม่ได้")
    median = cv2.medianBlur(shaken, 3)

    items = [("thai_text1.jpg (original)", orig), ("text_shaken.png", shaken), ("text_shaken.png after median 3x3", median)]
    specs = [log_spectrum(img) for _, img in items]
    vmin = min(s.min() for s in specs)
    vmax = max(s.max() for s in specs)                # ใช้สเกลสีเดียวกันทั้ง 3 ภาพ จะได้เทียบกันได้

    h, w = specs[0].shape
    extent = [-0.5, 0.5, 0.5, -0.5]                   # แกนเป็นความถี่ รอบต่อพิกเซล
    fig, axes = plt.subplots(2, 3, figsize=(17, 10.5))
    for j, ((title, img), spec) in enumerate(zip(items, specs)):
        axes[0, j].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axes[0, j].set_title(title)
        axes[0, j].axis("off")
        im = axes[1, j].imshow(spec, cmap="magma", vmin=vmin, vmax=vmax, extent=extent, aspect="auto")
        axes[1, j].set_title("log(1 + |F|), Hann window")
        axes[1, j].set_xlabel("horizontal frequency (cycles/pixel)")
        axes[1, j].set_ylabel("vertical frequency (cycles/pixel)")
    fig.colorbar(im, ax=axes[1, :], fraction=0.015, pad=0.01)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=110, bbox_inches="tight")
    plt.close(fig)

    # ตัวเลขประกอบ: ค่าเฉลี่ยของ log สเปกตรัมตามแนวนอน (fy ~ 0) และแนวตั้ง (fx ~ 0) ในแถบความถี่ต่าง ๆ
    print(f"ขนาดภาพ: {orig.shape}  /  {shaken.shape}")
    cy, cx = h // 2, w // 2
    fx = (np.arange(w) - cx) / w
    fy = (np.arange(h) - cy) / h
    print(f"{'ภาพ':<36}{'แถบ f':>12}{'แนวนอน':>10}{'แนวตั้ง':>10}{'ทแยง +45':>10}{'ทแยง -45':>10}")
    FX, FY = np.meshgrid(fx, fy)
    R = np.sqrt(FX ** 2 + FY ** 2)
    ANG = np.degrees(np.arctan2(FY, FX)) % 180        # ทิศของความถี่ 0..180 องศา
    for (title, _), spec in zip(items, specs):
        for lo, hi in [(0.05, 0.15), (0.15, 0.30), (0.30, 0.50)]:
            band = (R >= lo) & (R < hi)
            vals = []
            for a in (0, 90, 45, 135):
                d = np.minimum(np.abs(ANG - a), 180 - np.abs(ANG - a))
                vals.append(spec[band & (d < 10)].mean())
            print(f"{title:<36}{f'{lo:.2f}-{hi:.2f}':>12}" + "".join(f"{v:>10.3f}" for v in vals))
    print(f"บันทึก: {OUT_PATH}")


if __name__ == "__main__":
    main()
