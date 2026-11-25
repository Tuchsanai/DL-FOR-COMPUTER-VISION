"""ขั้นที่ 13: ฝึก classifier ให้ทายว่าภาพเสียแบบไหน แรงแค่ไหน แล้วเลือกตัวกรองให้อัตโนมัติ

วิธีรัน (ใน container deep_vision_5090_vllm ที่โฟลเดอร์ week02/lab2_filter/02_lab):
    python code/noise_doctor.py
"""
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kurtosis
from skimage.metrics import structural_similarity
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, confusion_matrix, mean_absolute_error

from deblur import wiener_deconv                   # Wiener deconvolution ของขั้นที่ 9 (ไฟล์อยู่ใน code/ เดียวกัน)

LAB_DIR = Path(__file__).resolve().parents[1]      # .../week02/lab2_filter/02_lab
REPO_DIR = Path(__file__).resolve().parents[4]     # โฟลเดอร์รีโป
IMG_DIR = REPO_DIR / "images"
DATA_DIR = LAB_DIR / "data"
OUT_DIR = LAB_DIR / "results"

TRAIN_IMAGES = ["Karate01", "coffee_view", "scan", "house", "football_teamplay", "game0", "hand00", "balloon"]
TEST_IMAGES = ["Taj_Mahal", "lisa", "Karate00", "thai_text1"]
# ภาพเต็มที่จะวินิจฉัย -> ภาพต้นฉบับที่ใช้วัดผล
DIAGNOSE = [("taj_noisy_s10", "Taj_Mahal"), ("taj_noisy_a", "Taj_Mahal"), ("taj_noisy_s40", "Taj_Mahal"),
            ("taj_noisy_b", "Taj_Mahal"), ("taj_blur", "Taj_Mahal"), ("taj_blur_s3", "Taj_Mahal"),
            ("lisa_mixed", "lisa")]

CLASSES = ["clean", "gaussian", "salt_pepper", "blur", "mixed"]
PATCH = 96
MIN_STD = 20.0          # แพตช์ "มีลวดลาย" = std ของภาพเทามากกว่าค่านี้
N_TRAIN, N_TEST = 600, 200
MARGIN = 12             # ขอบเผื่อรอบแพตช์ตอนเบลอ เพื่อไม่ให้ขอบแพตช์เพี้ยน
NOISE_RANGE = (5.0, 40.0)
SP_RANGE = (0.01, 0.10)
BLUR_RANGE = (0.8, 4.0)
WIENER_K = 0.001
FEATURES = ["frac_0_255", "sigma_lap_mean", "sigma_lap_median", "med_res_std", "med_res_kurtosis",
            "med_res_frac_gt40", "sharp_keep_s1", "sharp_keep_s2.5", "lap_over_grad"]
LAP_NOISE = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)   # kernel ประมาณ sigma ของ noise
EPS = 1e-6


def read_image(stem, folder=IMG_DIR):
    """อ่านภาพสีจากชื่อไฟล์ที่ไม่มีนามสกุล"""
    matches = sorted(p for p in folder.glob(stem + ".*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not matches:
        raise FileNotFoundError(f"หาไฟล์ไม่เจอ: {folder / stem}.*")
    img = cv2.imread(str(matches[0]), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"อ่านภาพไม่ได้: {matches[0]}")
    return img


def metrics(reference, img):
    psnr = cv2.PSNR(reference, img)
    ssim = structural_similarity(reference, img, channel_axis=2, data_range=255)
    return float(psnr), float(ssim)


def to_uint8(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- การทำให้เสีย
def add_gaussian(img, sigma, rng):
    return to_uint8(img.astype(np.float64) + rng.normal(0.0, sigma, img.shape))


def add_salt_pepper(img, frac, rng):
    """พิกเซลสัดส่วน frac กลายเป็นขาวสนิทหรือดำสนิททั้ง 3 ช่องสี (อย่างละครึ่ง)"""
    out = img.copy()
    u = rng.random(img.shape[:2])
    out[u < frac / 2] = 0
    out[(u >= frac / 2) & (u < frac)] = 255
    return out


def degrade_patch(region, top, left, kind, rng):
    """ทำให้เสียบนภาพสี คืนแพตช์ PATCH x PATCH และความแรง (noise sigma, สัดส่วน s&p, blur sigma) ค่าที่ไม่มี = 0
    region คือแพตช์พร้อมขอบเผื่อ  (top, left) คือตำแหน่งของแพตช์ใน region"""
    noise_sigma = sp_frac = blur_sigma = 0.0
    out = region
    if kind == "blur":
        blur_sigma = float(rng.uniform(*BLUR_RANGE))
        out = cv2.GaussianBlur(region, (0, 0), blur_sigma)
    out = out[top:top + PATCH, left:left + PATCH]
    if kind in ("gaussian", "mixed"):
        noise_sigma = float(rng.uniform(*NOISE_RANGE))
        out = add_gaussian(out, noise_sigma, rng)
    if kind in ("salt_pepper", "mixed"):
        sp_frac = float(rng.uniform(*SP_RANGE))
        out = add_salt_pepper(out, sp_frac, rng)          # ชนิดปนกัน: Gaussian ก่อน แล้วตามด้วย salt-and-pepper
    return out, (noise_sigma, sp_frac, blur_sigma)


# ---------------------------------------------------------------- feature
def patch_features(patch_bgr):
    """feature 9 ตัวจากภาพเทาของแพตช์"""
    g8 = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
    g = g8.astype(np.float32)

    frac_extreme = float(np.mean((g8 == 0) | (g8 == 255)))

    # sigma ของ noise จาก Laplacian: แบบค่าเฉลี่ย (ไวต่อค่าผิดปกติ) และแบบ median (ทนต่อค่าผิดปกติ)
    lap_n = np.abs(cv2.filter2D(g, -1, LAP_NOISE, borderType=cv2.BORDER_REFLECT_101))
    sigma_mean = float(np.sqrt(np.pi / 2.0) * lap_n.mean() / 6.0)
    sigma_median = float(np.median(lap_n) / 0.6745 / 6.0)

    # ผลต่างจาก median 3x3
    res = g - cv2.medianBlur(g8, 3).astype(np.float32)
    res_std = float(res.std())
    res_kurt = float(np.nan_to_num(kurtosis(res.ravel().astype(np.float64))))
    res_big = float(np.mean(np.abs(res) > 40))

    # ความคมที่เหลือหลังเบลอซ้ำ: variance ของ Laplacian หลังเบลอ / ก่อนเบลอ
    lap = cv2.Laplacian(g, cv2.CV_32F)
    lap_var = float(lap.var())
    keep = []
    for s in (1.0, 2.5):
        lap_b = cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), s), cv2.CV_32F)
        keep.append(float(lap_b.var()) / (lap_var + EPS))

    # ขนาด Laplacian ต่อขนาด gradient
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    lap_over_grad = float(np.abs(lap).mean() / (np.sqrt(gx ** 2 + gy ** 2).mean() + EPS))

    return [frac_extreme, sigma_mean, sigma_median, res_std, res_kurt, res_big, keep[0], keep[1], lap_over_grad]


# ---------------------------------------------------------------- ชุดข้อมูลแพตช์
def make_dataset(images, n_per_class, seed):
    """สุ่มแพตช์ที่มีลวดลายจากภาพสะอาด แล้วทำให้เสียแบบละ n_per_class แพตช์"""
    rng = np.random.default_rng(seed)
    grays = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in images]
    X, y, strength = [], [], []
    for label, kind in enumerate(CLASSES):
        made = 0
        while made < n_per_class:
            i = int(rng.integers(0, len(images)))
            h, w = grays[i].shape
            r = int(rng.integers(0, h - PATCH + 1))
            c = int(rng.integers(0, w - PATCH + 1))
            if grays[i][r:r + PATCH, c:c + PATCH].std() <= MIN_STD:
                continue                                    # แพตช์เรียบเกินไป สุ่มใหม่
            r0, c0 = max(0, r - MARGIN), max(0, c - MARGIN)
            region = images[i][r0:min(h, r + PATCH + MARGIN), c0:min(w, c + PATCH + MARGIN)]
            patch, st = degrade_patch(region, r - r0, c - c0, kind, rng)
            X.append(patch_features(patch))
            y.append(label)
            strength.append(st)
            made += 1
    return np.array(X), np.array(y), np.array(strength)


# ---------------------------------------------------------------- วินิจฉัยภาพเต็ม
def diagnose(img, clf, regs):
    """แบ่งภาพเป็นแพตช์ 96x96 ไม่ซ้อนกัน ใช้เฉพาะแพตช์ที่มีลวดลาย ให้ลงคะแนนชนิด
    ความแรงใช้ค่ากลาง (median) ของแพตช์ที่ลงคะแนนให้ชนิดที่ชนะ"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    feats = []
    n_all = 0
    for r in range(0, h - PATCH + 1, PATCH):
        for c in range(0, w - PATCH + 1, PATCH):
            n_all += 1
            if gray[r:r + PATCH, c:c + PATCH].std() > MIN_STD:
                feats.append(patch_features(img[r:r + PATCH, c:c + PATCH]))
    if not feats:
        raise ValueError("ไม่มีแพตช์ที่มีลวดลายในภาพนี้")
    feats = np.array(feats)
    pred = clf.predict(feats)
    votes = np.bincount(pred, minlength=len(CLASSES))
    winner = int(votes.argmax())
    sel = feats[pred == winner]
    est = {name: float(np.median(reg.predict(sel))) for name, reg in regs.items()}
    return {
        "type": CLASSES[winner],
        "votes": {CLASSES[i]: int(v) for i, v in enumerate(votes)},
        "patches_used": int(len(feats)),
        "patches_total": n_all,
        "noise_sigma": est["noise_sigma"],
        "sp_fraction": est["sp_fraction"],
        "blur_sigma": est["blur_sigma"],
    }


def bm3d_color(img, h):
    return cv2.merge([cv2.xphoto.bm3dDenoising(ch, h=float(h)) for ch in cv2.split(img)])


def choose_filter(img, d):
    """เลือกตัวกรองตามคำวินิจฉัย คืน (คำอธิบายตัวกรอง, ภาพผล)"""
    kind = d["type"]
    if kind == "gaussian":
        s = d["noise_sigma"]
        return f"BM3D h={s:.1f}", bm3d_color(img, s)
    if kind == "salt_pepper":
        return "median 3", cv2.medianBlur(img, 3)
    if kind == "blur":
        s = d["blur_sigma"]
        return f"Wiener sigma={s:.2f} K={WIENER_K:g}", wiener_deconv(img, s, WIENER_K)[0]
    if kind == "mixed":
        return "median 3 + bilateral (9, 40, 5)", cv2.bilateralFilter(cv2.medianBlur(img, 3), 9, 40, 5)
    return "ไม่กรอง", img.copy()


def main():
    train_imgs = [read_image(s) for s in TRAIN_IMAGES]
    test_imgs = [read_image(s) for s in TEST_IMAGES]

    Xtr, ytr, str_tr = make_dataset(train_imgs, N_TRAIN, seed=0)
    Xte, yte, str_te = make_dataset(test_imgs, N_TEST, seed=1)
    print(f"ชุดฝึก {Xtr.shape[0]} แพตช์ จากภาพฝึก {len(train_imgs)} ภาพ   ชุดทดสอบ {Xte.shape[0]} แพตช์ จากภาพทดสอบ {len(test_imgs)} ภาพ"
          f"   feature {Xtr.shape[1]} ตัว")

    # ---------- ฝึก ----------
    clf = RandomForestClassifier(n_estimators=200, random_state=0).fit(Xtr, ytr)

    # regressor แต่ละตัวฝึกเฉพาะกับแพตช์ที่มีความเสียชนิดนั้นจริง
    reg_spec = {
        "noise_sigma": (0, ["gaussian", "mixed"]),
        "sp_fraction": (1, ["salt_pepper", "mixed"]),
        "blur_sigma": (2, ["blur"]),
    }
    regs, mae = {}, {}
    for name, (col, kinds) in reg_spec.items():
        ids = [CLASSES.index(k) for k in kinds]
        mtr, mte = np.isin(ytr, ids), np.isin(yte, ids)
        reg = RandomForestRegressor(n_estimators=200, random_state=0).fit(Xtr[mtr], str_tr[mtr, col])
        regs[name] = reg
        mae[name] = float(mean_absolute_error(str_te[mte, col], reg.predict(Xte[mte])))

    # ---------- รายงานบนแพตช์ทดสอบ ----------
    pred = clf.predict(Xte)
    acc = float(accuracy_score(yte, pred))
    cm = confusion_matrix(yte, pred, labels=list(range(len(CLASSES))))
    print(f"\naccuracy บนแพตช์ทดสอบ = {acc:.4f}")
    print("confusion matrix (แถว = ชนิดจริง, คอลัมน์ = ชนิดที่ทาย)")
    print(f"{'':<14}" + "".join(f"{c:>13}" for c in CLASSES))
    for name, row in zip(CLASSES, cm):
        print(f"{name:<14}" + "".join(f"{v:>13d}" for v in row))
    print("\nค่าคลาดเคลื่อนเฉลี่ย (MAE) ของความแรง บนแพตช์ทดสอบที่มีความเสียชนิดนั้น")
    print(f"  sigma ของ noise        = {mae['noise_sigma']:.3f}  (ช่วง {NOISE_RANGE[0]:g}-{NOISE_RANGE[1]:g})")
    print(f"  สัดส่วน salt-and-pepper = {mae['sp_fraction'] * 100:.3f}%  (ช่วง {SP_RANGE[0] * 100:g}-{SP_RANGE[1] * 100:g}%)")
    print(f"  sigma ของ blur         = {mae['blur_sigma']:.3f}  (ช่วง {BLUR_RANGE[0]:g}-{BLUR_RANGE[1]:g})")
    importance = {f: float(v) for f, v in zip(FEATURES, clf.feature_importances_)}
    print("\nความสำคัญของ feature (classifier)")
    for f, v in sorted(importance.items(), key=lambda kv: -kv[1]):
        print(f"  {f:<20}{v:.4f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title(f"Noise doctor: test patches, accuracy {acc:.3f}")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    cm_path = OUT_DIR / "13_confusion.png"
    fig.savefig(cm_path, dpi=130)
    plt.close(fig)

    # ---------- วินิจฉัยภาพเต็ม แล้วเลือกตัวกรอง ----------
    print("\nวินิจฉัยภาพเต็มใน data/")
    print(f"{'ภาพ':<16}{'ชนิดที่ทาย':<13}{'คะแนน':>9}{'noise σ':>9}{'s&p %':>8}{'blur σ':>8}  "
          f"{'ตัวกรอง':<34}{'ก่อน PSNR/SSIM':>18}{'หลัง PSNR/SSIM':>18}")
    full = {}
    for stem, ref_stem in DIAGNOSE:
        img = read_image(stem, DATA_DIR)
        ref = read_image(ref_stem)
        d = diagnose(img, clf, regs)
        filter_name, out = choose_filter(img, d)
        p0, s0 = metrics(ref, img)
        p1, s1 = metrics(ref, out)
        win = d["votes"][d["type"]]
        print(f"{stem:<16}{d['type']:<13}{str(win) + '/' + str(d['patches_used']):>9}{d['noise_sigma']:>9.2f}"
              f"{d['sp_fraction'] * 100:>8.2f}{d['blur_sigma']:>8.2f}  {filter_name:<34}"
              f"{p0:>10.2f}/{s0:.4f}{p1:>10.2f}/{s1:.4f}")
        full[stem] = {"reference": ref_stem, "diagnosis": d, "filter": filter_name,
                      "before": {"psnr": p0, "ssim": s0}, "after": {"psnr": p1, "ssim": s1}}

    info = {
        "train_images": TRAIN_IMAGES,
        "test_images": TEST_IMAGES,
        "classes": CLASSES,
        "features": FEATURES,
        "patches": {"size": PATCH, "min_std": MIN_STD, "train_per_class": N_TRAIN, "test_per_class": N_TEST},
        "accuracy": acc,
        "confusion_matrix": cm.tolist(),
        "mae": mae,
        "feature_importance": importance,
        "full_images": full,
    }
    json_path = OUT_DIR / "13_noise_doctor.json"
    json_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nบันทึก: {cm_path}")
    print(f"บันทึก: {json_path}")


if __name__ == "__main__":
    main()
