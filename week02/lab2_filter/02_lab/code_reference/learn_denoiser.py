"""ขั้นที่ 12: ฝึกตัวลด noise แบบไม่เชิงเส้น 2 แนว (gradient boosting และ PCA) จากภาพอื่น แล้วทดสอบกับ Taj_Mahal.jpg

วิธีรัน (ใน container deep_vision_5090_vllm ที่โฟลเดอร์ week02/lab2_filter/02_lab):
    python code/learn_denoiser.py
"""
import json
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from skimage.metrics import structural_similarity
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor

LAB_DIR = Path(__file__).resolve().parents[1]      # .../week02/lab2_filter/02_lab
REPO_DIR = Path(__file__).resolve().parents[4]     # โฟลเดอร์รีโป
IMG_DIR = REPO_DIR / "images"
DATA_DIR = LAB_DIR / "data"
OUT_DIR = LAB_DIR / "results"

TRAIN_IMAGES = ["Karate01.jpg", "coffee_view.jpeg", "scan.jpeg", "house.jpg"]   # seed 0..3 ตามลำดับ
TEST_ORIGINAL = "Taj_Mahal.jpg"                                                 # ไม่ใช้ตอนฝึก
TEST_NOISY = [("taj_noisy_s10.png", 10), ("taj_noisy_a.png", 20), ("taj_noisy_s40.png", 40)]
K = 7                   # ขนาดแพตช์ของ gradient boosting
N_SAMPLES = 50_000      # ตัวอย่างต่อภาพฝึก
P = 8                   # ขนาดแพตช์ของ PCA
HGB_PARAMS = dict(max_iter=200, learning_rate=0.1, random_state=0)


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


def add_noise(clean, sigma, rng):
    return to_uint8(clean.astype(np.float64) + rng.normal(0.0, sigma, clean.shape))


# ---------------------------------------------------------------- gradient boosting
def build_training(train_clean, sigmas, k=K, n=N_SAMPLES):
    """ข้อมูลฝึก: แพตช์ k x k ของภาพฝึกที่เติม noise (X) และพิกเซลกลางของภาพสะอาด (y)
    ภาพที่ i ใช้ seed i สุ่มภาพละ n ตัวอย่าง (แถว, คอลัมน์, ช่องสี)
    ถ้า sigmas มีหลายค่า แต่ละตัวอย่างจะสุ่มเลือกระดับ noise หนึ่งค่า (ปนกันในภาพละ n ตัวอย่างเท่าเดิม)"""
    r = k // 2
    Xs, ys = [], []
    for seed, clean in enumerate(train_clean):
        rng = np.random.default_rng(seed)
        noisy_versions = [add_noise(clean, s, rng) for s in sigmas]
        h, w, ch = clean.shape
        rows = rng.integers(r, h - r, n)
        cols = rng.integers(r, w - r, n)
        chans = rng.integers(0, ch, n)
        which = rng.integers(0, len(sigmas), n)
        X = np.empty((n, k * k), dtype=np.float32)
        for vi, noisy in enumerate(noisy_versions):
            m = which == vi
            col = 0
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    X[m, col] = noisy[rows[m] + dy, cols[m] + dx, chans[m]]
                    col += 1
        Xs.append(X)
        ys.append(clean[rows, cols, chans].astype(np.float32))
    return np.vstack(Xs), np.concatenate(ys)


def fit_hgb(X, y, subtract_mean):
    """ฝึก HistGradientBoostingRegressor  ถ้า subtract_mean: ลบค่าเฉลี่ยของแพตช์ออกจากทั้ง X และ y"""
    if subtract_mean:
        mean = X.mean(axis=1, keepdims=True)
        X = X - mean
        y = y - mean[:, 0]
    model = HistGradientBoostingRegressor(**HGB_PARAMS)
    model.fit(X, y)
    return model


def hgb_denoise(model, img, subtract_mean, k=K, chunk_rows=128):
    """ทำนายพิกเซลกลางของทุกแพตช์ k x k ทั้งภาพ ทีละช่องสี ทีละกลุ่มแถว (ประหยัดหน่วยความจำ)"""
    r = k // 2
    h, w, ch = img.shape
    out = np.empty((h, w, ch), dtype=np.float32)
    for c in range(ch):
        padded = cv2.copyMakeBorder(img[:, :, c], r, r, r, r, cv2.BORDER_REFLECT_101)
        windows = sliding_window_view(padded, (k, k))            # (h, w, k, k) ไม่คัดลอกข้อมูล
        for r0 in range(0, h, chunk_rows):
            r1 = min(r0 + chunk_rows, h)
            X = windows[r0:r1].reshape(-1, k * k).astype(np.float32)
            if subtract_mean:
                mean = X.mean(axis=1, keepdims=True)
                pred = model.predict(X - mean) + mean[:, 0]
            else:
                pred = model.predict(X)
            out[r0:r1, :, c] = pred.reshape(r1 - r0, w)
    return to_uint8(out)


# ---------------------------------------------------------------- PCA
def fit_pca(train_clean, p=P, n=N_SAMPLES):
    """หา principal components ของแพตช์ p x p ที่ลบค่าเฉลี่ยแล้ว จากภาพฝึกสะอาดแบบภาพเทา"""
    patches = []
    for seed, clean in enumerate(train_clean):
        gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY).astype(np.float32)
        rng = np.random.default_rng(seed)
        h, w = gray.shape
        rows = rng.integers(0, h - p + 1, n)
        cols = rng.integers(0, w - p + 1, n)
        windows = sliding_window_view(gray, (p, p))
        patches.append(windows[rows, cols].reshape(n, p * p))
    X = np.vstack(patches)
    X = X - X.mean(axis=1, keepdims=True)           # ลบค่าเฉลี่ยของแต่ละแพตช์
    pca = PCA(n_components=p * p)
    pca.fit(X)
    return pca.components_.astype(np.float32), pca.explained_variance_.astype(np.float32)


def pca_denoise(img, components, variances, sigma, p=P):
    """ลด noise ด้วย PCA: คูณสัมประสิทธิ์แต่ละตัวด้วย var / (var + sigma^2) แล้วเฉลี่ยแพตช์ที่ซ้อนกัน ทีละช่องสี"""
    gain = variances / (variances + float(sigma) ** 2)            # (p*p,)
    h, w, ch = img.shape
    out = np.empty((h, w, ch), dtype=np.float32)
    nh, nw = h - p + 1, w - p + 1
    for c in range(ch):
        chan = img[:, :, c].astype(np.float32)
        patches = sliding_window_view(chan, (p, p)).reshape(-1, p * p)   # แพตช์ทุกตำแหน่ง (เลื่อนทีละ 1)
        mean = patches.mean(axis=1, keepdims=True)
        coef = (patches - mean) @ components.T                    # สัมประสิทธิ์บน principal components
        rec = (coef * gain) @ components + mean                   # หดสัมประสิทธิ์แล้วแปลงกลับ
        rec = rec.reshape(nh, nw, p, p)
        acc = np.zeros((h, w), dtype=np.float32)
        cnt = np.zeros((h, w), dtype=np.float32)
        for i in range(p):
            for j in range(p):
                acc[i:i + nh, j:j + nw] += rec[:, :, i, j]
                cnt[i:i + nh, j:j + nw] += 1.0
        out[:, :, c] = acc / cnt
    return to_uint8(out)


# ---------------------------------------------------------------- ตัวเทียบ
def bm3d_color(img, h):
    """BM3D ทีละช่องสี (cv2.xphoto.bm3dDenoising รับภาพช่องเดียว)"""
    return cv2.merge([cv2.xphoto.bm3dDenoising(ch, h=float(h)) for ch in cv2.split(img)])


def label(img, text):
    bar = np.zeros((30, img.shape[1], 3), dtype=np.uint8)
    cv2.putText(bar, text, (4, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    t_start = time.perf_counter()
    train_clean = [read_color(IMG_DIR / name) for name in TRAIN_IMAGES]

    # ---------- ฝึก ----------
    t0 = time.perf_counter()
    X20, y20 = build_training(train_clean, [20])
    Xmix, ymix = build_training(train_clean, [10, 20, 40])
    models = {
        "hgb_raw_s20": (fit_hgb(X20, y20, subtract_mean=False), False),
        "hgb_mean_s20": (fit_hgb(X20, y20, subtract_mean=True), True),
        "hgb_mean_mix": (fit_hgb(Xmix, ymix, subtract_mean=True), True),
    }
    print(f"ฝึก HistGradientBoostingRegressor 3 แบบ: ข้อมูลฝึกแบบละ {X20.shape[0]} ตัวอย่าง x {X20.shape[1]} ค่า "
          f"ใช้ {time.perf_counter() - t0:.1f} วินาที")

    t0 = time.perf_counter()
    components, variances = fit_pca(train_clean)
    print(f"PCA ของแพตช์ {P}x{P}: {len(variances)} components ใช้ {time.perf_counter() - t0:.1f} วินาที   "
          f"variance 4 ตัวแรก = {', '.join(f'{v:.1f}' for v in variances[:4])}   ตัวสุดท้าย = {variances[-1]:.3f}")

    # ---------- ทดสอบ ----------
    test_clean = read_color(IMG_DIR / TEST_ORIGINAL)
    results = {}
    seconds = {}
    keep = {}
    for fname, sigma in TEST_NOISY:
        noisy = read_color(DATA_DIR / fname)
        methods = {
            "noisy": lambda: noisy,
            "gauss3": lambda: cv2.GaussianBlur(noisy, (3, 3), 0),
            "bilateral": lambda: cv2.bilateralFilter(noisy, 9, 50, 50),
            "nlm_h8": lambda: cv2.fastNlMeansDenoisingColored(noisy, None, 8, 8, 7, 21),
            "bm3d": lambda: bm3d_color(noisy, sigma),
            "hgb_raw_s20": lambda: hgb_denoise(models["hgb_raw_s20"][0], noisy, False),
            "hgb_mean_s20": lambda: hgb_denoise(models["hgb_mean_s20"][0], noisy, True),
            "hgb_mean_mix": lambda: hgb_denoise(models["hgb_mean_mix"][0], noisy, True),
            "pca": lambda: pca_denoise(noisy, components, variances, sigma),
        }
        table = {}
        outs = {}
        print(f"\nทดสอบกับ {fname} (noise sigma {sigma})")
        print(f"{'วิธี':<16}{'PSNR (dB)':>12}{'SSIM':>10}{'วินาที':>10}")
        for name, fn in methods.items():
            t0 = time.perf_counter()
            img = fn()
            dt = time.perf_counter() - t0
            psnr, ssim = metrics(test_clean, img)
            table[name] = {"psnr": psnr, "ssim": ssim, "seconds": dt}
            outs[name] = img
            print(f"{name:<16}{psnr:>12.4f}{ssim:>10.4f}{dt:>10.2f}")
        results[fname] = {"noise_sigma": sigma, "metrics": table}
        if sigma == 20:
            keep = outs

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---------- json ----------
    info = {
        "train_images": TRAIN_IMAGES,
        "test_original": TEST_ORIGINAL,
        "hgb": {"patch": K, "samples_per_image": N_SAMPLES, **HGB_PARAMS},
        "pca": {"patch": P, "samples_per_image": N_SAMPLES, "variances": [float(v) for v in variances]},
        "results": results,
    }
    json_path = OUT_DIR / "12_learn_denoiser.json"
    json_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- ภาพซูมกลางภาพ 200x200 ที่ sigma 20 ----------
    h, w = test_clean.shape[:2]
    size = 200
    r0, c0 = (h - size) // 2, (w - size) // 2

    def crop(x):
        return x[r0:r0 + size, c0:c0 + size]

    m20 = results["taj_noisy_a.png"]["metrics"]
    tiles = [label(crop(test_clean), "original")]
    for name in ["noisy", "gauss3", "bilateral", "nlm_h8", "bm3d", "hgb_raw_s20", "hgb_mean_s20", "hgb_mean_mix", "pca"]:
        tiles.append(label(crop(keep[name]), f"{name} {m20[name]['psnr']:.2f}"))
    grid = np.vstack([np.hstack(tiles[:5]), np.hstack(tiles[5:])])
    grid = cv2.resize(grid, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    zoom_path = OUT_DIR / "12_zoom.jpg"
    cv2.imwrite(str(zoom_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 95])

    # ---------- principal components 16 ตัวแรก ----------
    fig, axes = plt.subplots(4, 4, figsize=(8, 8.6))
    for i, ax in enumerate(axes.ravel()):
        atom = components[i].reshape(P, P)
        v = float(np.abs(atom).max())
        ax.imshow(atom, cmap="gray", vmin=-v, vmax=v, interpolation="nearest")
        ax.set_title(f"#{i + 1}  var {variances[i]:.1f}", fontsize=9)
        ax.axis("off")
    fig.suptitle(f"First 16 principal components of {P}x{P} patches")
    fig.tight_layout()
    atoms_path = OUT_DIR / "12_pca_atoms.png"
    fig.savefig(atoms_path, dpi=130)
    plt.close(fig)

    print(f"\nบันทึก: {json_path}")
    print(f"บันทึก: {zoom_path}")
    print(f"บันทึก: {atoms_path}")
    print(f"เวลารวม {time.perf_counter() - t_start:.1f} วินาที")


if __name__ == "__main__":
    main()
