"""ขั้นที่ 10: ให้ scikit-learn เรียน kernel ลด noise จากข้อมูล แทนการกำหนดตัวเลขใน kernel ด้วยมือ

วิธีรัน (ใน container deep_vision_5090_vllm ที่โฟลเดอร์ week02/lab2_filter/02_lab):
    python code/learn_kernel.py <ขนาด kernel k>
ตัวอย่าง:
    python code/learn_kernel.py 5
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
from sklearn.linear_model import Lasso, Ridge

LAB_DIR = Path(__file__).resolve().parents[1]      # .../week02/lab2_filter/02_lab
REPO_DIR = Path(__file__).resolve().parents[4]     # โฟลเดอร์รีโป
IMG_DIR = REPO_DIR / "images"
DATA_DIR = LAB_DIR / "data"
OUT_DIR = LAB_DIR / "results"

TRAIN_IMAGES = ["Karate01.jpg", "coffee_view.jpeg", "scan.jpeg", "house.jpg"]   # seed 0..3 ตามลำดับ
TEST_ORIGINAL = "Taj_Mahal.jpg"                                                 # ห้ามใช้ตอนฝึก
TEST_NOISY = [("taj_noisy_s10.png", 10), ("taj_noisy_a.png", 20), ("taj_noisy_s40.png", 40)]
N_SAMPLES = 50_000          # จำนวนตัวอย่างต่อภาพ
RIDGE_ALPHA = 1.0
LASSO_ALPHA = 5.0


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


def degrade(clean, noise_sigma, rng, blur_sigma=0.0):
    """ทำภาพสะอาดให้เสีย: เบลอ (ถ้าสั่ง) แล้วเติม Gaussian noise แล้วปัดเป็น uint8 เหมือนไฟล์ภาพจริง"""
    x = clean.astype(np.float64)
    if blur_sigma > 0:
        x = cv2.GaussianBlur(x, (0, 0), blur_sigma)
    x = x + rng.normal(0.0, noise_sigma, x.shape)
    return to_uint8(x)


def sample_patches(degraded, clean, k, n, rng):
    """สุ่ม n ตัวอย่าง: X = แพตช์ k x k ของภาพเสีย (คลี่เป็นแถวยาว k*k), y = พิกเซลกลางของภาพสะอาด
    สุ่มตำแหน่ง (แถว, คอลัมน์, ช่องสี) เฉพาะที่แพตช์อยู่ในภาพทั้งแผ่น"""
    r = k // 2
    h, w, ch = clean.shape
    ys = rng.integers(r, h - r, n)
    xs = rng.integers(r, w - r, n)
    cs = rng.integers(0, ch, n)
    X = np.empty((n, k * k), dtype=np.float64)
    col = 0
    for dy in range(-r, r + 1):          # เรียงแบบแถวก่อน ให้ reshape(k, k) กลับเป็น kernel ได้ตรงตำแหน่ง
        for dx in range(-r, r + 1):
            X[:, col] = degraded[ys + dy, xs + dx, cs]
            col += 1
    y = clean[ys, xs, cs].astype(np.float64)
    return X, y


def build_synthetic(train_clean, k, noise_sigma, blur_sigma=0.0):
    """ข้อมูลฝึกจากภาพฝึก 4 ภาพ: ภาพที่ i ใช้ seed i"""
    Xs, ys = [], []
    for seed, clean in enumerate(train_clean):
        rng = np.random.default_rng(seed)
        degraded = degrade(clean, noise_sigma, rng, blur_sigma)
        X, y = sample_patches(degraded, clean, k, N_SAMPLES, rng)
        Xs.append(X)
        ys.append(y)
    return np.vstack(Xs), np.concatenate(ys)


def fit_kernel(model, X, y, k):
    """ฝึกโมเดลเชิงเส้น แล้วจัดสัมประสิทธิ์เป็น kernel k x k และค่าคงที่"""
    model.fit(X, y)
    return model.coef_.reshape(k, k).astype(np.float64), float(model.intercept_)


def apply_kernel(img, kernel, bias):
    """กรองด้วย cv2.filter2D (correlation ตรงกับลำดับของแพตช์) แล้วบวกค่าคงที่ของโมเดล"""
    out = cv2.filter2D(img.astype(np.float64), -1, kernel, delta=bias, borderType=cv2.BORDER_REFLECT_101)
    return to_uint8(out)


def unsharp_mask(img, amount, sigma=2.0):
    img_f = img.astype(np.float32)
    blur_f = cv2.GaussianBlur(img_f, (0, 0), sigma)
    return to_uint8(img_f + amount * (img_f - blur_f))


def kernel_stats(kernel, bias):
    k = kernel.shape[0]
    return {
        "center": float(kernel[k // 2, k // 2]),
        "sum": float(kernel.sum()),
        "min": float(kernel.min()),
        "nonzero": int(np.count_nonzero(kernel)),
        "total": int(kernel.size),
        "bias": bias,
    }


def label(img, text):
    bar = np.zeros((30, img.shape[1], 3), dtype=np.uint8)
    cv2.putText(bar, text, (5, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    parser = argparse.ArgumentParser(description="เรียน kernel ลด noise ด้วย Ridge / Lasso")
    parser.add_argument("k", type=int, help="ขนาด kernel (เลขคี่ตั้งแต่ 3 ขึ้นไป)")
    args = parser.parse_args()
    k = args.k
    if k < 3 or k % 2 == 0:
        parser.error("ขนาด kernel ต้องเป็นเลขคี่ตั้งแต่ 3 ขึ้นไป")

    train_clean = [read_color(IMG_DIR / name) for name in TRAIN_IMAGES]
    test_clean = read_color(IMG_DIR / TEST_ORIGINAL)

    # ---------- ฝึก kernel ----------
    kernels = {}          # ชื่อ -> (kernel, bias)
    for s in (10, 20, 40):
        X, y = build_synthetic(train_clean, k, s)
        kernels[f"ridge_s{s}"] = fit_kernel(Ridge(alpha=RIDGE_ALPHA), X, y, k)
        if s == 20:
            kernels["lasso_s20"] = fit_kernel(Lasso(alpha=LASSO_ALPHA, max_iter=10000), X, y, k)
    print(f"ข้อมูลฝึกต่อโมเดล: {X.shape[0]} ตัวอย่าง x {X.shape[1]} ค่า (จากภาพฝึก {len(TRAIN_IMAGES)} ภาพ)")

    # Ridge ที่ฝึกจากภาพทดสอบเอง (ข้อมูลรั่ว)
    leak_noisy = read_color(DATA_DIR / "taj_noisy_a.png")
    X, y = sample_patches(leak_noisy, test_clean, k, N_SAMPLES, np.random.default_rng(0))
    kernels["ridge_leak"] = fit_kernel(Ridge(alpha=RIDGE_ALPHA), X, y, k)

    # Ridge ที่ฝึกจากภาพฝึกที่เบลอ sigma 1 + noise sigma 5
    X, y = build_synthetic(train_clean, k, 5, blur_sigma=1.0)
    kernels["ridge_deblur"] = fit_kernel(Ridge(alpha=RIDGE_ALPHA), X, y, k)

    # ---------- พิมพ์ลักษณะของ kernel ----------
    stats = {name: kernel_stats(kern, bias) for name, (kern, bias) in kernels.items()}
    print(f"\nkernel ขนาด {k}x{k}")
    print(f"{'kernel':<14}{'น้ำหนักกลาง':>12}{'ผลรวม':>10}{'ค่าต่ำสุด':>11}{'ไม่เป็น 0':>11}{'ค่าคงที่':>10}")
    for name, s in stats.items():
        print(f"{name:<14}{s['center']:>12.4f}{s['sum']:>10.4f}{s['min']:>11.4f}"
              f"{str(s['nonzero']) + '/' + str(s['total']):>11}{s['bias']:>10.3f}")

    # ---------- ทดสอบลด noise ----------
    denoise_names = ["ridge_s10", "ridge_s20", "ridge_s40", "lasso_s20", "ridge_leak"]
    denoise_results = {}
    keep = {}             # เก็บภาพของ sigma 20 ไว้ทำภาพซูม
    for fname, s in TEST_NOISY:
        noisy = read_color(DATA_DIR / fname)
        outs = {
            "noisy": noisy,
            "box3": cv2.blur(noisy, (3, 3)),
            "gauss3": cv2.GaussianBlur(noisy, (3, 3), 0),
            "gauss5": cv2.GaussianBlur(noisy, (5, 5), 0),
            "gauss9": cv2.GaussianBlur(noisy, (9, 9), 0),
        }
        for name in denoise_names:
            outs[name] = apply_kernel(noisy, *kernels[name])
        table = {}
        print(f"\nทดสอบกับ {fname} (noise sigma {s})")
        print(f"{'วิธี':<14}{'PSNR (dB)':>12}{'SSIM':>10}")
        for name, img in outs.items():
            psnr, ssim = metrics(test_clean, img)
            table[name] = {"psnr": psnr, "ssim": ssim}
            print(f"{name:<14}{psnr:>12.4f}{ssim:>10.4f}")
        denoise_results[fname] = {"noise_sigma": s, "metrics": table}
        if s == 20:
            keep = outs

    # ---------- ทดสอบกู้ภาพเบลอ + noise ----------
    bn = read_color(DATA_DIR / "taj_blur_noise.png")
    bn_outs = {
        "before": bn,
        "unsharp_a1": unsharp_mask(bn, 1.0),
        "ridge_deblur": apply_kernel(bn, *kernels["ridge_deblur"]),
    }
    bn_table = {}
    print("\nทดสอบกับ taj_blur_noise.png (เบลอ + noise)")
    print(f"{'วิธี':<14}{'PSNR (dB)':>12}{'SSIM':>10}")
    for name, img in bn_outs.items():
        psnr, ssim = metrics(test_clean, img)
        bn_table[name] = {"psnr": psnr, "ssim": ssim}
        print(f"{name:<14}{psnr:>12.4f}{ssim:>10.4f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---------- heat-map ของ kernel ทุกตัว ----------
    names = list(kernels)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.5))
    for ax, name in zip(axes.ravel(), names):
        kern = kernels[name][0]
        vmax = float(np.abs(kern).max()) or 1.0
        im = ax.imshow(kern, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        s = stats[name]
        ax.set_title(f"{name}\ncenter {s['center']:.3f}  sum {s['sum']:.3f}  min {s['min']:.3f}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        if k <= 7:
            for i in range(k):
                for j in range(k):
                    ax.text(j, i, f"{kern[i, j]:.2f}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    fig.suptitle(f"Learned {k}x{k} kernels (red = positive, blue = negative)")
    fig.tight_layout()
    heat_path = OUT_DIR / f"10_kernels_k{k}.png"
    fig.savefig(heat_path, dpi=130)
    plt.close(fig)

    # ---------- ภาพซูมกลางภาพ 200x200 ----------
    h, w = test_clean.shape[:2]
    size = 200
    r0, c0 = (h - size) // 2, (w - size) // 2

    def crop(x):
        return x[r0:r0 + size, c0:c0 + size]

    m20 = denoise_results["taj_noisy_a.png"]["metrics"]
    row1 = [label(crop(test_clean), "original")]
    for name in ["noisy", "gauss5", "ridge_s20", "lasso_s20", "ridge_leak"]:
        row1.append(label(crop(keep[name]), f"{name} {m20[name]['psnr']:.2f}dB"))
    row2 = [label(crop(test_clean), "original")]
    for name in ["before", "unsharp_a1", "ridge_deblur"]:
        row2.append(label(crop(bn_outs[name]), f"{name} {bn_table[name]['psnr']:.2f}dB"))
    while len(row2) < len(row1):
        row2.append(np.zeros_like(row1[0]))
    grid = np.vstack([np.hstack(row1), np.hstack(row2)])
    grid = cv2.resize(grid, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    zoom_path = OUT_DIR / f"10_zoom_k{k}.jpg"
    cv2.imwrite(str(zoom_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 95])

    # ---------- json ----------
    info = {
        "k": k,
        "train_images": TRAIN_IMAGES,
        "test_original": TEST_ORIGINAL,
        "samples_per_image": N_SAMPLES,
        "ridge_alpha": RIDGE_ALPHA,
        "lasso_alpha": LASSO_ALPHA,
        "kernels": {name: {"stats": stats[name], "weights": kernels[name][0].tolist()} for name in names},
        "denoise": denoise_results,
        "blur_noise": bn_table,
    }
    json_path = OUT_DIR / f"10_learn_kernel_k{k}.json"
    json_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nบันทึก: {heat_path}")
    print(f"บันทึก: {zoom_path}")
    print(f"บันทึก: {json_path}")


if __name__ == "__main__":
    main()
