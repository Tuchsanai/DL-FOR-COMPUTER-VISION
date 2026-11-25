"""ขั้นที่ 11: ลด noise แบบ blind-spot ฝึกจากภาพที่มี noise ภาพเดียว ไม่ใช้ภาพสะอาดตอนฝึก

วิธีรัน (ใน container deep_vision_5090_vllm ที่โฟลเดอร์ week02/lab2_filter/02_lab):
    python code/blind_spot.py <ภาพที่มี noise> <ภาพต้นฉบับ>
ตัวอย่าง:
    python code/blind_spot.py data/taj_noisy_a.png ../../../images/Taj_Mahal.jpg
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import structural_similarity
from sklearn.linear_model import Ridge

LAB_DIR = Path(__file__).resolve().parents[1]      # .../week02/lab2_filter/02_lab
REPO_DIR = Path(__file__).resolve().parents[4]     # โฟลเดอร์รีโป
OUT_DIR = LAB_DIR / "results"
K = 7                   # ขนาดหน้าต่าง
N_SAMPLES = 200_000     # จำนวนตำแหน่งที่สุ่ม
SEED = 0
RIDGE_ALPHA = 1.0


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


def to_uint8(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def train_blind_spot(noisy, k=K, n=N_SAMPLES, seed=SEED):
    """ฝึก Ridge จากภาพที่มี noise ภาพเดียว: X = เพื่อนบ้าน k*k-1 ตัว (ไม่มีพิกเซลกลาง), y = พิกเซลกลาง
    คืน kernel k x k ที่ช่องกลางเป็น 0 และค่าคงที่ของโมเดล"""
    r = k // 2
    h, w, ch = noisy.shape
    rng = np.random.default_rng(seed)
    ys = rng.integers(r, h - r, n)
    xs = rng.integers(r, w - r, n)
    cs = rng.integers(0, ch, n)

    offsets = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if (dy, dx) != (0, 0)]
    X = np.empty((n, len(offsets)), dtype=np.float64)
    for col, (dy, dx) in enumerate(offsets):
        X[:, col] = noisy[ys + dy, xs + dx, cs]
    y = noisy[ys, xs, cs].astype(np.float64)          # เป้าหมายคือพิกเซลกลางของภาพ noise เอง

    model = Ridge(alpha=RIDGE_ALPHA).fit(X, y)

    kernel = np.zeros((k, k), dtype=np.float64)       # ช่องกลางคงเป็น 0 = จุดบอด
    for coef, (dy, dx) in zip(model.coef_, offsets):
        kernel[dy + r, dx + r] = coef
    return kernel, float(model.intercept_)


def horizontal_noise_corr(noisy, clean):
    """สหสัมพันธ์ของ noise จริง (noisy - clean) ระหว่างพิกเซลที่ติดกันในแนวนอน"""
    res = noisy.astype(np.float64) - clean.astype(np.float64)
    a = res[:, :-1, :].ravel()
    b = res[:, 1:, :].ravel()
    return float(np.corrcoef(a, b)[0, 1])


def main():
    parser = argparse.ArgumentParser(description="blind-spot denoising ด้วย Ridge จากภาพ noise ภาพเดียว")
    parser.add_argument("noisy", help="ไฟล์ภาพที่มี noise")
    parser.add_argument("original", help="ไฟล์ภาพต้นฉบับ (ใช้เฉพาะตอนวัดผล)")
    args = parser.parse_args()

    noisy_path = find_file(args.noisy)
    orig_path = find_file(args.original)
    noisy = read_color(noisy_path)

    # ---------- ฝึกและกรอง: ใช้ภาพที่มี noise เท่านั้น ----------
    kernel, bias = train_blind_spot(noisy)
    denoised = to_uint8(cv2.filter2D(noisy.astype(np.float64), -1, kernel, delta=bias,
                                     borderType=cv2.BORDER_REFLECT_101))
    outs = {
        "before": noisy,
        "gauss3": cv2.GaussianBlur(noisy, (3, 3), 0),
        "gauss5": cv2.GaussianBlur(noisy, (5, 5), 0),
        "blind_spot": denoised,
    }

    # ---------- วัดผล: เปิดภาพต้นฉบับตรงนี้เป็นครั้งแรก ----------
    orig = read_color(orig_path)
    if noisy.shape != orig.shape:
        raise ValueError(f"ขนาดภาพไม่เท่ากัน: {noisy.shape} / {orig.shape}")

    names_th = {"before": "ก่อนกรอง", "gauss3": "Gaussian 3x3", "gauss5": "Gaussian 5x5", "blind_spot": "blind-spot"}
    table = {}
    print(f"ภาพ noise: {noisy_path.name}   ภาพต้นฉบับ: {orig_path.name}   ขนาดภาพ {orig.shape}")
    print(f"ฝึก Ridge (alpha {RIDGE_ALPHA:g}) จาก {N_SAMPLES} ตำแหน่ง หน้าต่าง {K}x{K} ตัดพิกเซลกลาง ({K * K - 1} ค่า) seed {SEED}")
    print(f"{'วิธี':<16}{'PSNR (dB)':>12}{'SSIM':>10}")
    for name, img in outs.items():
        psnr, ssim = metrics(orig, img)
        table[name] = {"psnr": psnr, "ssim": ssim}
        print(f"{names_th[name]:<16}{psnr:>12.4f}{ssim:>10.4f}")

    r = K // 2
    corr = horizontal_noise_corr(noisy, orig)
    kernel_sum = float(kernel.sum())
    ring8 = float(kernel[r - 1:r + 2, r - 1:r + 2].sum())      # ช่องกลางเป็น 0 จึงเท่ากับผลรวมเพื่อนบ้าน 8 ตัว
    print(f"สหสัมพันธ์ของ noise จริงระหว่างพิกเซลติดกันแนวนอน = {corr:.4f}")
    print(f"ผลรวมของ kernel = {kernel_sum:.4f}   ค่าคงที่ = {bias:.3f}")
    print(f"ผลรวมน้ำหนักเพื่อนบ้าน 8 ตัวรอบช่องกลาง = {ring8:.4f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"11_{noisy_path.stem}"

    info = {
        "noisy": noisy_path.name,
        "original": orig_path.name,
        "k": K,
        "samples": N_SAMPLES,
        "seed": SEED,
        "ridge_alpha": RIDGE_ALPHA,
        "metrics": table,
        "noise_corr_horizontal": corr,
        "kernel_sum": kernel_sum,
        "neighbor8_sum": ring8,
        "bias": bias,
        "kernel": kernel.tolist(),
    }
    json_path = OUT_DIR / f"{tag}.json"
    json_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- ภาพ: heat-map ของ kernel คู่กับภาพซูมกลางภาพ 200x200 ----------
    h, w = orig.shape[:2]
    size = 200
    r0, c0 = (h - size) // 2, (w - size) // 2

    def crop_rgb(x):
        return cv2.cvtColor(x[r0:r0 + size, c0:c0 + size], cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(2, 3, figsize=(14, 9.5))
    ax = axes[0, 0]
    vmax = float(np.abs(kernel).max()) or 1.0
    im = ax.imshow(kernel, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    for i in range(K):
        for j in range(K):
            ax.text(j, i, f"{kernel[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title(f"blind-spot kernel (center = 0)\nsum {kernel_sum:.3f}  8 neighbours {ring8:.3f}", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    tiles = [("original", orig, None)] + [(n, outs[n], table[n]) for n in ["before", "gauss3", "gauss5", "blind_spot"]]
    for ax, (name, img, m) in zip(axes.ravel()[1:], tiles):
        ax.imshow(crop_rgb(img), interpolation="nearest")
        title = name if m is None else f"{name}\nPSNR {m['psnr']:.2f} dB  SSIM {m['ssim']:.4f}"
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle(f"{noisy_path.name}: noise corr (horizontal neighbours) = {corr:.3f}")
    fig.tight_layout()
    fig_path = OUT_DIR / f"{tag}.png"
    fig.savefig(fig_path, dpi=120)
    plt.close(fig)

    print(f"บันทึก: {json_path}")
    print(f"บันทึก: {fig_path}")


if __name__ == "__main__":
    main()
