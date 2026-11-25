"""ขั้นที่ 9: กู้ภาพเบลอด้วย deconvolution (Wiener และ Richardson-Lucy) เมื่อรู้ว่า blur เป็น Gaussian

วิธีรัน (ใน container deep_vision_5090_vllm ที่โฟลเดอร์ week02/lab2_filter/02_lab):
    python code/deblur.py <ภาพเบลอ> <ภาพต้นฉบับ> <sigma ของ PSF> <K> [sigma ของ noise ที่เติม]
ตัวอย่าง:
    python code/deblur.py data/taj_blur.png ../../../images/Taj_Mahal.jpg 2 0.001
    python code/deblur.py data/taj_blur.png ../../../images/Taj_Mahal.jpg 2 0.01 5
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity
from skimage.restoration import richardson_lucy

LAB_DIR = Path(__file__).resolve().parents[1]      # .../week02/lab2_filter/02_lab
REPO_DIR = Path(__file__).resolve().parents[4]     # โฟลเดอร์รีโป
OUT_DIR = LAB_DIR / "results"
PAD = 32               # เติมขอบแบบสะท้อนกี่พิกเซลก่อน deconvolution
RL_ITERS = 30          # จำนวนรอบของ Richardson-Lucy
UNSHARP_AMOUNT = 3.0   # unsharp mask ที่ใช้เป็นตัวเทียบ
UNSHARP_SIGMA = 2.0
SEED = 0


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


def add_gaussian_noise(img, sigma, seed=SEED):
    """เติม Gaussian noise (หน่วยระดับสี 0..255) แล้วปัดกลับเป็น uint8"""
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float64) + rng.normal(0.0, sigma, img.shape)
    return to_uint8(noisy)


def unsharp_mask(img, amount=UNSHARP_AMOUNT, sigma=UNSHARP_SIGMA):
    img_f = img.astype(np.float32)
    blur_f = cv2.GaussianBlur(img_f, (0, 0), sigma)
    return to_uint8(img_f + amount * (img_f - blur_f))


def gaussian_otf(shape, sigma):
    """H(f) = exp(-2 pi^2 sigma^2 f^2) บนตารางความถี่ของ DFT (f หน่วยรอบต่อพิกเซล)"""
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.fftfreq(shape[1])[None, :]
    return np.exp(-2.0 * np.pi ** 2 * sigma ** 2 * (fx ** 2 + fy ** 2))


def wiener_deconv(img, sigma, K, pad=PAD):
    """Wiener deconvolution ทีละช่องสี: คูณ DFT ของภาพด้วย H / (H^2 + K)
    คืนภาพ uint8 และอัตราขยายสูงสุดของตัวกรอง"""
    padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT).astype(np.float64)
    H = gaussian_otf(padded.shape[:2], sigma)
    G = H / (H ** 2 + K)                        # H เป็นจำนวนจริง จึงไม่ต้องใช้ conjugate
    out = np.empty_like(padded)
    for c in range(padded.shape[2]):
        F = np.fft.fft2(padded[:, :, c])
        out[:, :, c] = np.real(np.fft.ifft2(F * G))
    out = out[pad:-pad, pad:-pad]
    return to_uint8(out), float(G.max())


def gaussian_psf(sigma):
    """PSF แบบ Gaussian 2 มิติ ผลรวมเท่ากับ 1 ครอบคลุม +-4 sigma"""
    radius = int(np.ceil(4 * sigma))
    k1 = cv2.getGaussianKernel(2 * radius + 1, sigma)
    psf = k1 @ k1.T
    return psf / psf.sum()


def richardson_lucy_deconv(img, sigma, iters=RL_ITERS, pad=PAD):
    """Richardson-Lucy ทีละช่องสี บนภาพช่วง 0..1"""
    padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT).astype(np.float64) / 255.0
    psf = gaussian_psf(sigma)
    out = np.empty_like(padded)
    for c in range(padded.shape[2]):
        out[:, :, c] = richardson_lucy(padded[:, :, c], psf, num_iter=iters, clip=True)
    out = out[pad:-pad, pad:-pad]
    return to_uint8(out * 255.0)


def label(img, text):
    bar = np.zeros((30, img.shape[1], 3), dtype=np.uint8)
    cv2.putText(bar, text, (5, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    parser = argparse.ArgumentParser(description="กู้ภาพเบลอด้วย Wiener และ Richardson-Lucy")
    parser.add_argument("blurred", help="ไฟล์ภาพเบลอ")
    parser.add_argument("original", help="ไฟล์ภาพต้นฉบับที่ใช้วัดผล")
    parser.add_argument("psf_sigma", type=float, help="sigma ของ Gaussian PSF ที่สมมติ")
    parser.add_argument("K", type=float, help="ค่า K ของ Wiener")
    parser.add_argument("noise_sigma", type=float, nargs="?", default=0.0,
                        help="sigma ของ Gaussian noise ที่เติมก่อนกู้ (ไม่ใส่ = ไม่เติม)")
    args = parser.parse_args()
    if args.psf_sigma <= 0 or args.K <= 0 or args.noise_sigma < 0:
        parser.error("psf_sigma และ K ต้องมากกว่า 0 และ noise_sigma ต้องไม่ติดลบ")

    blur_path = find_file(args.blurred)
    orig_path = find_file(args.original)
    blurred = read_color(blur_path)
    orig = read_color(orig_path)
    if blurred.shape != orig.shape:
        raise ValueError(f"ขนาดภาพไม่เท่ากัน: {blurred.shape} / {orig.shape}")

    # ภาพที่จะกู้: ภาพเบลอ (+ noise ถ้าสั่ง)
    if args.noise_sigma > 0:
        degraded = add_gaussian_noise(blurred, args.noise_sigma)
    else:
        degraded = blurred

    unsharp = unsharp_mask(degraded)
    wiener, max_gain = wiener_deconv(degraded, args.psf_sigma, args.K)
    rl = richardson_lucy_deconv(degraded, args.psf_sigma)

    results = [
        ("before", "ก่อนกู้", degraded),
        ("unsharp", f"unsharp amount {UNSHARP_AMOUNT:g}", unsharp),
        ("wiener", "Wiener", wiener),
        ("richardson_lucy", f"Richardson-Lucy {RL_ITERS} รอบ", rl),
    ]

    print(f"ภาพเบลอ: {blur_path.name}   ภาพต้นฉบับ: {orig_path.name}   ขนาดภาพ {orig.shape}")
    print(f"PSF sigma = {args.psf_sigma:g}   K = {args.K:g}   noise sigma ที่เติม = {args.noise_sigma:g} (seed {SEED})")
    print(f"อัตราขยายสูงสุดของ Wiener  max H/(H^2+K) = {max_gain:.4f}")
    print(f"{'วิธี':<28}{'PSNR (dB)':>12}{'SSIM':>10}")
    table = {}
    for key, name, img in results:
        psnr, ssim = metrics(orig, img)
        table[key] = {"psnr": psnr, "ssim": ssim}
        print(f"{name:<28}{psnr:>12.4f}{ssim:>10.4f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"9_{blur_path.stem}_sigma{args.psf_sigma:g}_K{args.K:g}_noise{args.noise_sigma:g}"

    info = {
        "blurred": blur_path.name,
        "original": orig_path.name,
        "psf_sigma": args.psf_sigma,
        "K": args.K,
        "noise_sigma": args.noise_sigma,
        "seed": SEED,
        "pad": PAD,
        "rl_iters": RL_ITERS,
        "unsharp_amount": UNSHARP_AMOUNT,
        "unsharp_sigma": UNSHARP_SIGMA,
        "wiener_max_gain": max_gain,
        "metrics": table,
    }
    json_path = OUT_DIR / f"{tag}.json"
    json_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- ภาพซูมกลางภาพ 200x200 ----------
    h, w = orig.shape[:2]
    size = 200
    r0, c0 = (h - size) // 2, (w - size) // 2

    def crop(x):
        return x[r0:r0 + size, c0:c0 + size]

    tiles = [label(crop(orig), "original")]
    short = {"before": "before", "unsharp": "unsharp a3", "wiener": "Wiener", "richardson_lucy": "RL 30"}
    for key, _, img in results:
        tiles.append(label(crop(img), f"{short[key]} {table[key]['psnr']:.2f}dB"))
    grid = cv2.resize(np.hstack(tiles), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    zoom_path = OUT_DIR / f"{tag}_zoom.jpg"
    cv2.imwrite(str(zoom_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"บันทึก: {json_path}")
    print(f"บันทึก: {zoom_path}")


if __name__ == "__main__":
    main()
