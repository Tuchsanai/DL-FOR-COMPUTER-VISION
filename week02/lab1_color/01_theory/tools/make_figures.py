#!/usr/bin/env python3
"""สร้างภาพประกอบทฤษฎีข้อ 1-27 ของ LAB 1 จากภาพและข้อมูลจริง (ทุกค่าบนภาพคำนวณจริง หรืออ่านจาก ../02_lab/results/*.json)

  python tools/make_figures.py            # รันใน container ที่โฟลเดอร์ week02/lab1_color/01_theory → ได้ไฟล์ image/t*.png
  python tools/make_figures.py t5 t9      # สร้างเฉพาะบางภาพ

บรรทัดที่ขึ้นต้นด้วย [tN] คือตัวเลขที่ README.md อ้างในหัวข้อ "ตัวเลขจาก LAB นี้"
บรรทัด check ... OK / MISMATCH คือการเทียบค่าที่คำนวณซ้ำที่นี่กับค่าในไฟล์ผลของ LAB

ไฟล์ผลใน ../02_lab/results/ และสคริปต์ใน ../02_lab/code_reference/ มาจากการรันพรอมต์ของ LAB ตามตัวอักษร 1 รอบโดยผู้ช่วย AI
ฟังก์ชัน step*() ด้านล่างแปลงโครงสร้าง JSON ของรอบนั้นให้เป็นรูปที่โค้ดวาดภาพใช้
"""
import json
import os
import sys
import warnings
from functools import lru_cache

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle
from scipy.spatial import Delaunay, cKDTree
from scipy.special import i0e
from skimage.color import deltaE_ciede2000, rgb2lab
from sklearn.cluster import KMeans, kmeans_plusplus
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import LinearRegression
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
TH = os.path.join(HERE, "..")                                  # 01_theory
LABDIR = os.path.join(TH, "..", "02_lab")
DATA = os.path.join(LABDIR, "data")
RES = os.path.join(LABDIR, "results")
IMG = os.path.join(TH, "..", "..", "..", "images")
OUT = os.path.join(TH, "image")
sys.dont_write_bytecode = True                               # ไม่ทิ้ง __pycache__ ไว้ในโฟลเดอร์ของ LAB
sys.path.insert(0, os.path.join(LABDIR, "code_reference"))    # สคริปต์ที่ผู้ช่วย AI เขียนในรอบที่รันพรอมต์ของ LAB ตามตัวอักษร: ภาพข้อ 9, 15, 17, 26, 27 เรียกฟังก์ชันจากที่นี่
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "figure.dpi": 130})

BAL = cv2.imread(os.path.join(IMG, "balloon.jpg"))
GAME = cv2.imread(os.path.join(IMG, "game0.jpg"))
PANEL = GAME[:800]                                             # แผงลูกบอล = 800 แถวบน
REF = cv2.imread(os.path.join(DATA, "balloon_ref.png"), cv2.IMREAD_GRAYSCALE)
RANGES = {"red": [(0, 7), (172, 179)], "yellow": [(18, 33)], "green": [(45, 75)], "cyan": [(85, 100)], "blue": [(103, 118)], "purple": [(140, 165)]}
ANSWER = {"red": 33, "yellow": 40, "green": 18, "cyan": 14, "blue": 26, "purple": 19}
BALL_PTS = {"red": (50, 790), "yellow": (50, 100), "green": (115, 62), "cyan": (50, 330), "blue": (50, 177), "purple": (115, 138)}   # (แถว, คอลัมน์) บนลูกบอลของแต่ละสี
_bar = np.zeros((1, 180, 3), np.uint8); _bar[0, :, 0] = np.arange(180); _bar[0, :, 1:] = 255
HUE_RGB = cv2.cvtColor(_bar, cv2.COLOR_HSV2RGB)[0] / 255      # สีของ Hue แต่ละค่า ใช้ระบายแท่ง histogram
THETA = np.arange(180) * 2 * np.pi / 180                     # มุมของ Hue แต่ละค่า (H = 0 อยู่ที่มุม 0) แบบเดียวกับขั้นที่ 9 ของ LAB


def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def res(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return json.load(f)


def res_images(name):
    """ไฟล์ของขั้นที่ 9 เก็บผลเป็นรายการของภาพ → dict ที่ใช้ชื่อภาพเป็น key"""
    return {e["image"]: e for e in res(name)["images"]}


STEP6_NAMES = {"nearest_mean": "nearest-mean (Euclidean)", "qda": "QDA (Mahalanobis)", "knn": "kNN (k=5)",
               "svm_rbf": "SVM (RBF, C=10)", "random_forest": "random forest (200)"}


def step6():
    """ผลของขั้นที่ 6: คืน (json ทั้งไฟล์, ผลรอบแรกของตัวจำแนก 5 ตัว, ผลของ GP)"""
    js = res("6_classifier.json")
    round0 = {STEP6_NAMES[k]: {**v, "cv_pixel": js["cross_validation"][k]["cv_pixel"], "cv_stroke": js["cross_validation"][k]["cv_line"]}
              for k, v in js["full_image_before"].items()}
    return js, round0, js["gaussian_process"]


STEP8_NAMES = {"GP (RBF + white)": "gp", "polynomial degree 1": "poly1", "polynomial degree 2": "poly2", "local max + blur": "max_filter"}


def step8(name):
    """ผลของขั้นที่ 8 ของภาพ 1 ภาพ: before_total และ methods[ชื่อ] = rmse (None ถ้าภาพนั้นไม่มีสนามแสงจริง), total, correct, counts"""
    js = res(name)
    methods = {n: {"rmse": js["rmse_normalized"].get(k), "total": js["counting"][k]["total"], "counts": js["counting"][k]["counts"],
                   "correct": js["counting"][k]["counts"] == js["truth_counts"]} for n, k in STEP8_NAMES.items()}
    return {"image": js["image"], "before_total": js["counting"]["before"]["total"], "methods": methods, "gp_kernel": js["gp"]["kernel"]}


STEP10_NAMES = {"no correction": "before", "linear 3x3": "linear3x3", "polynomial degree 2": "poly2", "polynomial degree 3": "poly3", "GP": "gp"}


def step10():
    r = res("10_calibration.json")["results"]
    return {n: {"de_train": r[k]["delta_e"]["train_mean"], "de_test": r[k]["delta_e"]["test_mean"], "de_test_max": r[k]["delta_e"]["test_max"],
                "total": r[k]["counting"]["total"], "counts": r[k]["counting"]["counts"], "correct": r[k]["counting"]["all_correct"]} for n, k in STEP10_NAMES.items()}


MODEL_NAMES = {"logistic": "logistic regression", "tree": "single tree", "random_forest": "random forest", "extra_trees": "ExtraTrees",
               "hist_gb": "HistGradientBoosting", "svm_rbf": "SVM (RBF)"}


def step12_rows():
    """ผล ablation ของขั้นที่ 12 เรียงเป็นแถว: ชุดฝึก + โมเดล"""
    j = res("12_synth_ablation.json")
    rows = {}
    for variant, models in j["ablation"].items():
        for m, v in models.items():
            rows[f"{variant} + {MODEL_NAMES[m]}"] = {
                "val_accuracy_same_light": v["val_accuracy_same"], "val_accuracy_full_light": v["val_accuracy_full"],
                "real": [{"total": v["real"]["totals"][n], "correct": v["real"]["counts"][n] == j["truth_counts"]} for n in j["real_images"]],
                "real_images_correct": v["real"]["images_all_correct"]}
    return rows


def step13():
    """ผลของขั้นที่ 13 รายปริภูมิ พร้อมจำนวนภาพ (จาก 6) ที่นับถูกทุกสี"""
    j = res("13_invariant_space.json")
    return {k: {**v, "images_correct": sum(c["abs_error"] == 0 for c in v["counts_per_image"].values())} for k, v in j["spaces"].items()}


def data_img(name):
    return cv2.imread(os.path.join(DATA, name))


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), bbox_inches="tight", facecolor="white")
    plt.close()
    print("saved", name)


def num(tag, text):
    print(f"[{tag}] {text}")


def check(what, mine, theirs, tol=1e-3):
    if isinstance(mine, (float, list)) and not isinstance(theirs, dict):
        same = bool(np.allclose(mine, theirs, atol=tol))
    else:
        same = mine == theirs
    print(f"    check {what}: here {mine} · lab json {theirs} → {'OK' if same else 'MISMATCH'}")


def off(axes):
    for a in np.atleast_1d(axes).ravel():
        a.axis("off")


def patch_median_hsv(bgr, y, x, r=8):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return tuple(int(v) for v in np.median(hsv[y - r:y + r, x - r:x + r].reshape(-1, 3), axis=0))


def hue_masks(bgr, s_min=90, v_min=90):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    out = {}
    for name, h_ranges in RANGES.items():
        m = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in h_ranges:
            m |= cv2.inRange(hsv, (lo, s_min, v_min), (hi, 255, 255))
        out[name] = m
    return out


def dt_peaks(mask, window=61, min_dist=8):
    """ยอดของ distance transform แบบขั้นที่ 4 ของ LAB: คืน (จำนวนยอด, distance transform, จุดกลางของยอด)"""
    dist = cv2.GaussianBlur(cv2.distanceTransform(mask, cv2.DIST_L2, 5), (0, 0), 2)
    peak = (cv2.dilate(dist, np.ones((window, window), np.uint8)) == dist) & (dist > min_dist)
    n, _, _, cent = cv2.connectedComponentsWithStats(peak.astype(np.uint8))
    return n - 1, dist, cent[1:]


def count_fixed(bgr, window=61):
    return {name: dt_peaks(m, window)[0] for name, m in hue_masks(bgr).items()}


def light_samples(panel):
    """ตัวอย่างของแสงแบบขั้นที่ 8 (ฟังก์ชัน sample_light ของ LAB): เปอร์เซ็นไทล์ที่ 99 ของ V ในช่อง 80×80 → (จุดกลางช่อง x, y · ค่า 0-1 · V)"""
    import illumination_gp as ig
    V = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)[..., 2]
    xy, y = ig.sample_light(V)
    return xy, y, V


def gp_field(panel):
    """สนามแสงจาก GP (RBF + white) ด้วยฟังก์ชัน fit_gp ของขั้นที่ 8 คืน (สนามแสง, ส่วนเบี่ยงเบนมาตรฐาน, kernel หลังฝึก)"""
    import illumination_gp as ig
    xy, y, V = light_samples(panel)
    return ig.fit_gp(xy, y, V.shape)


def flat(panel, field):
    import illumination_gp as ig
    return ig.divide_light(panel, field)


@lru_cache(None)
def ball_data():
    """พิกเซลลูกบอลของ game0.jpg แบบขั้นที่ 5: เบลอ 5×5 · S, V ≥ 90 · ตัวอย่าง 20,000 พิกเซล"""
    panel = cv2.GaussianBlur(PANEL, (5, 5), 0)
    hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(panel.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    ball = (hsv[..., 1] >= 90) & (hsv[..., 2] >= 90)
    pick = np.random.default_rng(0).choice(int(ball.sum()), 20000, replace=False)
    return panel, ball, pick, {"BGR": panel[ball].astype(np.float32), "Lab": lab[ball], "ab": lab[ball][:, 1:]}


def count_groups(labels, ball, k):
    full = np.full(ball.shape, -1); full[ball] = labels
    return sorted(dt_peaks((full == g).astype(np.uint8))[0] for g in range(k))


def paint_groups(labels, ball, panel, k):
    out = np.full(panel.shape, 255, np.uint8)
    full = np.full(ball.shape, -1); full[ball] = labels
    for g in range(k):
        if (full == g).any():
            out[full == g] = panel[full == g].mean(0)
    return out


# ---------------------------------------------------------------- 1
def t1_array():
    y0, x0, n = 300, 560, 6
    patch = BAL[y0:y0 + n, x0:x0 + n]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.5, 1, 1.6]})
    ax[0].imshow(rgb(BAL)); ax[0].set_title(f"balloon.jpg  shape = {BAL.shape}  dtype = {BAL.dtype}")
    ax[0].add_patch(Rectangle((x0 - 14, y0 - 14), 28, 28, fill=False, ec="white", lw=2)); ax[0].axis("off")
    ax[1].imshow(rgb(cv2.resize(patch, None, fx=40, fy=40, interpolation=cv2.INTER_NEAREST)))
    ax[1].set_title(f"6 x 6 pixels at row {y0}, col {x0}"); ax[1].axis("off")
    ax[2].axis("off"); ax[2].set_title("img[y, x] = [B, G, R]")
    tb = ax[2].table(cellText=[[",".join(map(str, patch[i, j])) for j in range(n)] for i in range(n)], loc="center", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(7.5); tb.scale(1, 1.7)
    save("t1_array.png")
    num("t1", f"shape {BAL.shape} dtype {BAL.dtype} · img[300, 560] = {BAL[300, 560].tolist()} (B, G, R) · R ในแพตช์ {patch[..., 2].min()}-{patch[..., 2].max()}")


# ---------------------------------------------------------------- 2
def t2_uint8():
    x = np.arange(256)
    wrap = (x.astype(np.uint8) + np.uint8(100)).astype(int)
    sat = cv2.add(x.astype(np.uint8).reshape(-1, 1), np.full((256, 1), 100, np.uint8)).ravel().astype(int)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1.1, 1, 1]})
    ax[0].plot(x, wrap, label="NumPy: img + 100  (wrap, mod 256)", color="#d62728")
    ax[0].plot(x, sat, label="cv2.add(img, 100)  (saturate at 255)", color="#1f77b4")
    ax[0].axvline(155, ls=":", color="gray"); ax[0].set_xlabel("pixel value before"); ax[0].set_ylabel("value after +100")
    ax[0].legend(fontsize=8.5, loc="upper left"); ax[0].set_ylim(0, 330)
    ax[1].imshow(rgb(BAL + np.uint8(100))); ax[1].set_title("img + 100  (NumPy uint8)")
    ax[2].imshow(rgb(cv2.add(BAL, np.full_like(BAL, 100)))); ax[2].set_title("cv2.add(img, 100)")
    off(ax[1:])
    save("t2_uint8.png")
    over = int((BAL.astype(np.int32) + 100 > 255).sum())
    num("t2", f"บวก 100: ค่าที่เกิน 255 = {over:,} จาก {BAL.size:,} ({over / BAL.size:.2%}) · พิกเซล [300,560] NumPy {(BAL + np.uint8(100))[300, 560].tolist()} cv2.add {cv2.add(BAL, np.full_like(BAL, 100))[300, 560].tolist()}")


# ---------------------------------------------------------------- 3
def t3_color():
    n = 300
    yy, xx = np.mgrid[0:n, 0:n]
    mix = np.zeros((n, n, 3), np.uint8)                              # ลำดับ R, G, B (สำหรับ matplotlib)
    for ch, (cx, cy) in enumerate([(150, 108), (104, 188), (196, 188)]):
        mix[..., ch][(xx - cx) ** 2 + (yy - cy) ** 2 < 82 ** 2] = 255
    warm = data_img("game0_warm.jpg")
    y, x = BALL_PTS["cyan"]
    sl = (slice(y - 8, y + 8), slice(x - 8, x + 8))
    surface = np.median(GAME[sl].reshape(-1, 3), axis=0)
    light = np.array([0.55, 0.85, 1.0])
    seen = np.median(warm[sl].reshape(-1, 3), axis=0)
    crop = GAME[0:150, 50:520]
    gray_w = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray_m = crop.mean(2)

    fig, ax = plt.subplots(1, 5, figsize=(16, 3.5), gridspec_kw={"width_ratios": [0.9, 1.25, 1.3, 1.3, 1.3]})
    ax[0].imshow(mix); ax[0].set_title("additive mixing")
    for t, (tx, ty), c in [("R", (150, 62), "w"), ("G", (62, 222), "k"), ("B", (238, 222), "w"), ("R+G", (112, 140), "k"), ("R+B", (188, 140), "k"), ("G+B", (150, 216), "k"), ("R+G+B", (150, 166), "k")]:
        ax[0].text(tx, ty, t, ha="center", va="center", color=c, fontsize=8.5, fontweight="bold")
    w = 0.26
    for i, (vals, lab_, col) in enumerate([(surface, "surface colour (game0.jpg)", "#7f7f7f"), (surface * light, "surface x light (predicted)", "#ff7f0e"), (seen, "measured in game0_warm.jpg", "#1f77b4")]):
        ax[1].bar(np.arange(3) + (i - 1) * w, vals, w, label=lab_, color=col)
    ax[1].set_xticks(range(3)); ax[1].set_xticklabels(["B  (x0.55)", "G  (x0.85)", "R  (x1.00)"]); ax[1].set_ylim(0, 330)
    ax[1].legend(fontsize=7.5, loc="upper right"); ax[1].set_title("cyan ball under orange light")
    ax[2].imshow(rgb(crop)); ax[2].set_title("game0.jpg (crop)")
    ax[3].imshow(gray_w, cmap="gray", vmin=0, vmax=255); ax[3].set_title("Y = 0.299R + 0.587G + 0.114B")
    ax[4].imshow(gray_m, cmap="gray", vmin=0, vmax=255); ax[4].set_title("plain mean (R + G + B) / 3")
    off([ax[0], ax[2], ax[3], ax[4]])
    save("t3_color.png")
    num("t3", f"ลูกบอลสีฟ้า (แถว {y} คอลัมน์ {x}): สีในภาพเดิม BGR {surface.astype(int).tolist()} × แสง {light.tolist()} = {np.round(surface * light).astype(int).tolist()} · วัดจริงใน game0_warm.jpg {seen.astype(int).tolist()}")
    for name in ("yellow", "blue"):
        yy_, xx_ = BALL_PTS[name]
        b, g, r = np.median(GAME[yy_ - 8:yy_ + 8, xx_ - 8:xx_ + 8].reshape(-1, 3), axis=0)
        num("t3", f"ลูกบอล {name}: BGR ({b:.0f}, {g:.0f}, {r:.0f}) → Y ถ่วงน้ำหนัก {0.299 * r + 0.587 * g + 0.114 * b:.0f} · ค่าเฉลี่ยตรง ๆ {(b + g + r) / 3:.0f}")
    num("t3", "สีล้วน: เขียว (0,255,0) → Y 150 · น้ำเงิน (255,0,0) → Y 29 · ค่าเฉลี่ยตรง ๆ ได้ 85 ทั้งคู่")


# ---------------------------------------------------------------- 4
def t4_hsv():
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6), gridspec_kw={"width_ratios": [1.6, 1, 1, 1.25]})
    hue = np.zeros((40, 180, 3), np.uint8); hue[..., 0] = np.arange(180)[None, :]; hue[..., 1:] = 255
    ax[0].imshow(cv2.cvtColor(hue, cv2.COLOR_HSV2RGB), extent=[0, 180, 0, 40], aspect="auto")
    ax[0].set_yticks([]); ax[0].set_xticks(range(0, 181, 20)); ax[0].set_xlabel("H in OpenCV (0-179)  =  angle / 2")
    ax[0].set_title("Hue axis: red sits at BOTH ends (0 and 179)")
    for a, b in [(0, 10), (170, 180)]:
        ax[0].add_patch(Rectangle((a, 0), b - a, 40, fill=False, ec="black", lw=2.5))
    for k, (h, name) in enumerate([(0, "H = 0 (red)"), (110, "H = 110 (blue)")]):
        sv = np.zeros((256, 256, 3), np.uint8); sv[..., 0] = h
        sv[..., 1] = np.arange(256)[None, :]; sv[..., 2] = np.arange(255, -1, -1)[:, None]
        ax[k + 1].imshow(cv2.cvtColor(sv, cv2.COLOR_HSV2RGB), extent=[0, 255, 0, 255])
        ax[k + 1].set_xlabel("S (0 = gray, 255 = vivid)"); ax[k + 1].set_ylabel("V (0 = black, 255 = bright)"); ax[k + 1].set_title(name)
    px = BAL[300, 560].astype(np.float32)
    fs = np.linspace(1.0, 0.1, 19)
    hs = np.array([cv2.cvtColor(np.uint8(np.round(px * f)).reshape(1, 1, 3), cv2.COLOR_BGR2HSV)[0, 0] for f in fs])
    for i, (lab_, col) in enumerate([("H", "#d62728"), ("S", "#2ca02c"), ("V", "#1f77b4")]):
        ax[3].plot(fs, hs[:, i], "o-", ms=3, color=col, label=lab_)
    ax[3].invert_xaxis(); ax[3].set_xlabel("brightness factor (B, G, R x factor)"); ax[3].set_ylabel("value"); ax[3].legend(fontsize=9)
    ax[3].set_title("dimming pixel [300, 560]: only V falls")
    save("t4_hsv.png")
    hsv = cv2.cvtColor(BAL, cv2.COLOR_BGR2HSV)
    dim = cv2.cvtColor(np.uint8(np.round(px * 0.4)).reshape(1, 1, 3), cv2.COLOR_BGR2HSV)[0, 0]
    num("t4", f"balloon.jpg [300, 560]: BGR {BAL[300, 560].tolist()} → HSV {hsv[300, 560].tolist()} · คูณ 0.4 → BGR {np.uint8(np.round(px * 0.4)).tolist()} → HSV {dim.tolist()}")
    b, g, r = px / 255
    M, m = max(b, g, r), min(b, g, r)
    num("t4", f"คำนวณมือ: V = {M:.3f} (×255 = {M * 255:.0f}) · S = {(M - m) / M:.3f} (×255 = {(M - m) / M * 255:.0f}) · H = 60×(((G−B)/(M−m)) mod 6) = {60 * (((g - b) / (M - m)) % 6):.1f}° → หาร 2 = {30 * (((g - b) / (M - m)) % 6):.1f}")
    gray = cv2.cvtColor(np.uint8([[[200, 200, 201]], [[201, 200, 200]], [[200, 201, 200]]]), cv2.COLOR_BGR2HSV)[:, 0]
    num("t4", f"สีเทาที่ต่างกัน 1 ระดับ: BGR (200,200,201) → HSV {gray[0].tolist()} · (201,200,200) → {gray[1].tolist()} · (200,201,200) → {gray[2].tolist()}")


# ---------------------------------------------------------------- 5
def t5_lab():
    js = res("2_colors.json")
    lab = cv2.cvtColor(BAL.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    lab8 = cv2.cvtColor(BAL, cv2.COLOR_BGR2Lab)
    pts = {k: (v["row"], v["col"]) for k, v in js["patches"].items()}
    mean_lab, mean_bgr = {}, {}
    for name, (y, x) in pts.items():
        sl = (slice(y - 3, y + 4), slice(x - 3, x + 4))
        mean_bgr[name] = BAL[sl].reshape(-1, 3).mean(0)
        # แบบขั้นที่ 2 ของ LAB: เฉลี่ย B, G, R ของแพตช์ 7×7 ก่อน แล้วจึงแปลงค่าเฉลี่ยนั้นเป็น Lab
        mean_lab[name] = cv2.cvtColor((mean_bgr[name] / 255).reshape(1, 1, 3).astype(np.float32), cv2.COLOR_BGR2Lab)[0, 0].round(1)
        check(f"Lab ของ {name}", [round(float(v), 1) for v in mean_lab[name]], js["patches"][name]["lab"])

    a, b = np.meshgrid(np.linspace(-100, 100, 401), np.linspace(-100, 100, 401))
    L0 = 75
    sl_lab = np.dstack([np.full_like(a, L0), a, b]).astype(np.float32)
    sl_bgr = np.clip(cv2.cvtColor(sl_lab, cv2.COLOR_Lab2BGR), 0, 1)
    back = cv2.cvtColor(sl_bgr.astype(np.float32), cv2.COLOR_BGR2Lab)
    show = sl_bgr[..., ::-1].copy()
    show[np.linalg.norm(back - sl_lab, axis=2) > 2] = 0.93             # นอกขอบเขตของจอ sRGB → ระบายสีเทาอ่อน

    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1, 1.35]})
    ax[0].imshow(show, origin="lower", extent=[-100, 100, -100, 100])
    for name, v in mean_lab.items():
        ax[0].plot(v[1], v[2], "o", ms=9, mfc=mean_bgr[name][::-1] / 255, mec="black", mew=1.3)
        ax[0].annotate(name, (v[1], v[2]), xytext=(6, 5), textcoords="offset points", fontsize=8.5)
    ax[0].axhline(0, color="gray", lw=0.6); ax[0].axvline(0, color="gray", lw=0.6)
    ax[0].set_xlabel("a*   (green  <->  red)"); ax[0].set_ylabel("b*   (blue  <->  yellow)")
    ax[0].set_title(f"a*-b* plane at L* = {L0} (gray = outside sRGB)\ndots = 9 points of balloon.jpg")
    ax[1].set_xlim(0, 10); ax[1].set_ylim(0, len(js["pairs"]) + 0.6); ax[1].axis("off")
    ax[1].set_title("pairs of colours: hue difference (0-90) vs Delta E in Lab")
    for i, p in enumerate(js["pairs"]):
        y = len(js["pairs"]) - 1 - i + 0.25
        la, lb = mean_lab[p["a"]], mean_lab[p["b"]]
        de76 = float(np.linalg.norm(la - lb))
        de00 = float(deltaE_ciede2000(la, lb))
        ax[1].add_patch(Rectangle((0.1, y), 1.0, 0.7, fc=mean_bgr[p["a"]][::-1] / 255, ec="k"))
        ax[1].add_patch(Rectangle((1.1, y), 1.0, 0.7, fc=mean_bgr[p["b"]][::-1] / 255, ec="k"))
        ax[1].text(2.3, y + 0.5, f"{p['a']}  vs  {p['b']}", fontsize=10, va="center")
        ax[1].text(2.3, y + 0.15, f"hue diff {p['hue_diff']}    dE*ab (CIE76) {de76:.1f}    CIEDE2000 {de00:.1f}", fontsize=10, va="center", color="#333333")
        check(f"ΔE {p['a']}-{p['b']}", round(de76, 1), p["delta_e"])
        num("t5", f"{p['a']} กับ {p['b']}: ผลต่าง Hue {p['hue_diff']} · ΔE*ab {de76:.1f} · CIEDE2000 {de00:.1f} · ระยะใน BGR {np.linalg.norm(mean_bgr[p['a']] - mean_bgr[p['b']]):.1f}")
    save("t5_lab.png")
    y, x = pts["cyan"]
    num("t5", f"cyan (แถว {y} คอลัมน์ {x}): Lab ทศนิยม {lab[y, x].round(1).tolist()} · Lab 8 บิตของ OpenCV {lab8[y, x].tolist()} (L×255/100, a+128, b+128)")
    ycc = cv2.cvtColor(BAL, cv2.COLOR_BGR2YCrCb)
    num("t5", f"YCrCb: red_heart [300, 620] BGR {BAL[300, 620].tolist()} → Y, Cr, Cb {ycc[300, 620].tolist()} · wall [60, 100] BGR {BAL[60, 100].tolist()} → {ycc[60, 100].tolist()}")


# ---------------------------------------------------------------- 6
def t6_hist():
    js = res("2_colors.json")
    hsv = cv2.cvtColor(BAL, cv2.COLOR_BGR2HSV)
    vivid = (hsv[..., 1] >= 40).astype(np.uint8)
    h1 = cv2.calcHist([hsv], [0], vivid, [180], [0, 180]).ravel()
    h2 = cv2.calcHist([hsv], [0, 1], None, [180, 64], [0, 180, 0, 256])
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3), gridspec_kw={"width_ratios": [1, 1.5, 1.5]})
    ax[0].imshow(rgb(BAL)); ax[0].axis("off"); ax[0].set_title("balloon.jpg")
    ax[1].bar(np.arange(180), h1, width=1, color=HUE_RGB); ax[1].set_xlim(0, 180)
    ax[1].set_xlabel("Hue (OpenCV 0-179)"); ax[1].set_ylabel("pixels"); ax[1].set_title("1-D Hue histogram (pixels with S >= 40)")
    ax[2].imshow(np.log1p(h2.T), origin="lower", aspect="auto", extent=[0, 180, 0, 256], cmap="magma")
    for name in ["wall", "purple", "orange_left", "yellow_green", "cyan", "red_round", "red_heart"]:
        h, s, _ = js["patches"][name]["hsv"]
        ax[2].plot(h + 0.5, s, "o", mfc="none", mec="white", ms=9); ax[2].text(h + 3, s + 5, name, color="white", fontsize=8.5)
    ax[2].set_xlabel("Hue"); ax[2].set_ylabel("Saturation"); ax[2].set_title("2-D H-S histogram (log scale)")
    save("t6_hist.png")
    sm = np.convolve(np.r_[h1[-3:], h1, h1[:3]], np.ones(5) / 5, "same")[3:-3]
    peaks = [i for i in range(180) if sm[i] == max(sm[(i + d) % 180] for d in range(-6, 7)) and sm[i] > 0.02 * sm.max()]
    num("t6", f"ยอดของ histogram ของ Hue (S ≥ 40, เกลี่ย 5 ช่อง): H = {peaks} · จำนวนพิกเซลที่ยอด {[int(h1[p]) for p in peaks]}")
    band = (hsv[..., 0] >= 80) & (hsv[..., 0] <= 95)
    s_wall, s_cyan = hsv[..., 1][band & (REF == 0)], hsv[..., 1][band & (REF == 7)]
    num("t6", f"พิกเซลที่ H 80-95: ผนัง {s_wall.size:,} พิกเซล S ค่ากลาง {np.median(s_wall):.0f} (S < 90: {np.mean(s_wall < 90):.1%}) · ลูกโป่งสีฟ้า {s_cyan.size:,} พิกเซล S ค่ากลาง {np.median(s_cyan):.0f} (S ≥ 90: {np.mean(s_cyan >= 90):.1%})")
    num("t6", f"จุดกลาง: wall HSV {js['patches']['wall']['hsv']} · cyan HSV {js['patches']['cyan']['hsv']}")


# ---------------------------------------------------------------- 7
def t7_mask():
    js = res("2_colors.json")["masks"]
    hsv = cv2.cvtColor(BAL, cv2.COLOR_BGR2HSV)
    specs = [("red (H 0-10 only)", [(0, 10)], 100, 100, [3, 5]), ("red", [(0, 10), (170, 179)], 100, 100, [3, 5]),
             ("cyan", [(85, 95)], 90, 100, [7]), ("purple", [(110, 140)], 30, 100, [6])]
    key = {"red (H 0-10 only)": "red_single", "red": "red_double", "cyan": "cyan", "purple": "purple"}     # ชื่อ mask ในไฟล์ผลของ LAB
    gray = cv2.cvtColor(BAL, cv2.COLOR_BGR2GRAY)
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.4))
    for a, (name, hr, smin, vmin, ids) in zip(ax, specs):
        m = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in hr:
            m = cv2.bitwise_or(m, cv2.inRange(hsv, (lo, smin, vmin), (hi, 255, 255)))
        truth = np.isin(REF, ids).astype(np.uint8) * 255
        inter = cv2.countNonZero(cv2.bitwise_and(m, truth)); union = cv2.countNonZero(cv2.bitwise_or(m, truth))
        iou = inter / union
        vis = np.dstack([gray // 3 + 150] * 3)
        vis[(m > 0) & (truth > 0)] = (40, 160, 40); vis[(m > 0) & (truth == 0)] = (214, 39, 40); vis[(m == 0) & (truth > 0)] = (31, 119, 180)
        a.imshow(vis); a.axis("off")
        hr_txt = " + ".join(f"{lo}-{hi}" for lo, hi in hr)
        a.set_title(f"{name.split(' (')[0]}: H {hr_txt}, S>={smin}, V>={vmin}\nIoU = {inter:,} / {union:,} = {iou:.3f}", fontsize=10)
        check(f"IoU {name}", round(iou, 4), js[key[name]]["iou"])
        num("t7", f"{name}: mask {cv2.countNonZero(m):,} พิกเซล · เฉลย {cv2.countNonZero(truth):,} · ส่วนร่วม {inter:,} · ส่วนรวม {union:,} · IoU {iou:.3f}")
    fig.legend(handles=[Patch(color=np.array(c) / 255, label=t) for c, t in [((40, 160, 40), "mask and reference (intersection)"), ((214, 39, 40), "mask only (false positive)"), ((31, 119, 180), "reference only (missed)")]],
               loc="lower center", ncol=3, fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.07))
    save("t7_mask.png")


# ---------------------------------------------------------------- 8
def synthetic_mask():
    rng = np.random.default_rng(1)
    m = np.zeros((160, 260), np.uint8)
    cv2.circle(m, (66, 80), 42, 255, -1); cv2.circle(m, (148, 80), 42, 255, -1); cv2.rectangle(m, (205, 50), (245, 110), 255, -1)
    ys, xs = rng.integers(0, 160, 60), rng.integers(0, 260, 60); m[ys, xs] = 255                   # จุดขาวเล็ก ๆ
    ys, xs = rng.integers(45, 115, 40), rng.integers(40, 180, 40)
    for y, x in zip(ys, xs):
        cv2.circle(m, (int(x), int(y)), 1, 0, -1)                                                    # รูดำเล็ก ๆ ในวัตถุ
    cv2.circle(m, (225, 80), 9, 0, -1)                                                               # รูใหญ่ 1 รู (เช่น จุดแสงสะท้อน)
    return m


def t8_morph():
    m = synthetic_mask()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    opened = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k)
    cs, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m); cv2.drawContours(filled, cs, -1, 255, -1)
    row1 = [("mask from inRange (synthetic)", m), ("erode 7x7", cv2.erode(m, k)), ("dilate 7x7", cv2.dilate(m, k)), ("open = erode, then dilate", opened),
            ("open, then close", closed), ("open, then fill external contours", filled)]
    fig, ax = plt.subplots(2, 6, figsize=(17, 5.4), gridspec_kw={"height_ratios": [1, 1.05]})
    for a, (t, im) in zip(ax[0], row1):
        n = cv2.connectedComponents(im)[0] - 1
        holes = cv2.connectedComponents(cv2.bitwise_not(im))[0] - 2
        a.imshow(im, cmap="gray"); a.set_title(f"{t}\ncomponents {n}, holes {holes}", fontsize=9.5); a.axis("off")
        num("t8", f"mask ทดลอง · {t}: {n} ชิ้น · รู {holes} รู")
    gs = ax[1, 0].get_gridspec()
    for a in ax[1]:
        a.remove()
    masks = hue_masks(PANEL)
    crop = (slice(560, 800), slice(0, 400))
    axes2 = [fig.add_subplot(gs[1, 0:2]), fig.add_subplot(gs[1, 2:4]), fig.add_subplot(gs[1, 4:6])]
    js = {kk: res(f"3_game0_k{kk}_counts.json") for kk in (5, 25, 45)}
    for a, kk in zip(axes2, (5, 25, 45)):
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk))
        counts = {name: cv2.connectedComponents(cv2.erode(mk, kern), connectivity=8)[0] - 1 for name, mk in masks.items()}
        check(f"erosion kernel {kk}", counts, js[kk]["counts"])
        vis = np.zeros((240, 400, 3), np.uint8)
        vis[masks["yellow"][crop] > 0] = (90, 90, 90)
        vis[cv2.erode(masks["yellow"], kern)[crop] > 0] = (255, 255, 255)
        a.imshow(vis); a.axis("off")
        a.set_title(f"game0.jpg yellow mask (gray) eroded {kk}x{kk} (white)\nyellow {counts['yellow']} (truth 40), all colours {sum(counts.values())} (truth 150)", fontsize=10)
        num("t8", f"game0.jpg erosion kernel {kk}: {counts} รวม {sum(counts.values())}")
    save("t8_morph.png")


# ---------------------------------------------------------------- 9
def t9_watershed():
    masks = hue_masks(PANEL)
    crop = (slice(560, 800), slice(0, 400))
    fig, ax = plt.subplots(2, 4, figsize=(16, 7.4))
    ax[0, 0].imshow(masks["yellow"][crop], cmap="gray"); ax[0, 0].set_title("yellow mask of game0.jpg (crop)\ntouching balls = one component")
    for a, w in zip(ax[0, 1:3], (21, 61)):
        n, dist, cent = dt_peaks(masks["yellow"], w)
        a.imshow(dist[crop], cmap="magma")
        inside = cent[(cent[:, 1] >= 560) & (cent[:, 0] < 400)]
        a.plot(inside[:, 0], inside[:, 1] - 560, "o", mfc="cyan", mec="k", ms=6)
        a.set_title(f"distance transform + peaks, window {w}\nyellow count {n} (truth 40)")
    ws = list(range(11, 92, 10))
    totals = [sum(count_fixed(PANEL, w).values()) for w in ws]
    for w in (21, 41, 61):
        check(f"หน้าต่าง {w}", count_fixed(PANEL, w), res(f"4_game0_w{w}_counts.json")["counts"])
    ax[0, 3].plot(ws, totals, "o-"); ax[0, 3].axhline(150, color="gray", ls="--", label="truth 150")
    for w, t in zip(ws, totals):
        ax[0, 3].annotate(str(t), (w, t), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=9)
    ax[0, 3].set_xlabel("window size (pixels)"); ax[0, 3].set_ylabel("total count, 6 colours"); ax[0, 3].legend(fontsize=9)
    ax[0, 3].set_title("count vs window\n(ball diameter ~55, centre spacing ~72)"); ax[0, 3].set_ylim(min(totals) - 8, max(totals) + 10)
    num("t9", f"จำนวนรวมตามขนาดหน้าต่าง: {dict(zip(ws, totals))}")
    radii = []
    for name, mk in masks.items():
        _, dist, cent = dt_peaks(mk, 61)
        radii += [float(dist[int(round(cy)), int(round(cx))]) for cx, cy in cent]
    cents = np.concatenate([dt_peaks(mk, 61)[2] for mk in masks.values()])
    nn = cKDTree(cents).query(cents, 2)[0][:, 1]
    num("t9", f"รัศมีจากค่าที่ยอด: ค่ากลาง {np.median(radii):.1f} พิกเซล · ระยะระหว่างจุดกลางของลูกที่ใกล้กันที่สุด: ค่ากลาง {np.median(nn):.1f} ต่ำสุด {nn.min():.1f}")

    # ---- ลูกโป่งสีแดง 2 ลูก (ขั้นที่ 7 ของ LAB) ----
    H, W = BAL.shape[:2]
    classmap = cv2.imread(os.path.join(RES, "6_classmap.png"), cv2.IMREAD_GRAYSCALE)
    js = res("7_instances.json")["red_split"]
    import balloon_instances as bi                                   # สคริปต์ของขั้นที่ 7: ใช้ฟังก์ชันชุดเดียวกับที่ให้ผลใน 7_instances.json
    red = max((mk for cls, mk in bi.color_pieces(classmap) if cls == bi.RED_CLASS), key=lambda mk: mk.sum())
    R_round, R_heart = REF == 3, REF == 5
    iou = lambda a, b: float((a & b).sum() / (a | b).sum())
    view = (slice(170, 515), slice(385, 792))

    def draw(a, regions, title):
        vis = (rgb(BAL) * 0.45 + 140).astype(np.uint8)
        for r, col in zip(regions, [(255, 200, 0), (0, 120, 255), (60, 200, 60), (200, 60, 200)]):
            vis[r] = (0.4 * vis[r] + 0.6 * np.array(col)).astype(np.uint8)
        a.imshow(vis[view]); a.set_title(title, fontsize=10)

    dist = cv2.distanceTransform(red.astype(np.uint8) * 255, cv2.DIST_L2, 5)
    peaks = (cv2.dilate(dist, np.ones((bi.DT_WINDOW, bi.DT_WINDOW), np.uint8)) == dist) & (dist > bi.DT_MIN)
    labels_dt, n_peaks = bi.split_watershed_dt(red)
    py, px = np.nonzero(peaks)
    ax[1, 0].imshow(dist[view], cmap="magma"); ax[1, 0].plot(px - 385, py - 170, "o", mfc="cyan", mec="k", ms=7)
    ax[1, 0].set_title(f"red piece of balloon.jpg (2 balloons)\ndistance transform, {n_peaks} peak{'s' if n_peaks != 1 else ''}")
    regions = bi.labels_to_masks(labels_dt)
    sc = bi.score_split(labels_dt, REF)
    s_dt = (sc["iou_red_round"], sc["iou_red_heart"])
    draw(ax[1, 1], regions, f"watershed from distance-transform peaks: {len(regions)} part{'s' if len(regions) != 1 else ''}\nIoU round {s_dt[0]:.3f}, heart {s_dt[1]:.3f}")
    check("watershed ของ distance transform", [round(s_dt[0], 4), round(s_dt[1], 4)], [js["watershed_distance"]["iou_red_round"], js["watershed_distance"]["iou_red_heart"]])

    lab_f = cv2.cvtColor(BAL.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    labels_mk, n_markers, grad = bi.split_watershed_edges(red, lab_f)                        # gradient ของ L สเกล 8 บิต (0-255) · Sobel 3×3
    core = cv2.erode((red & (grad < bi.GRAD_MAX)).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bi.MARKER_ERODE, bi.MARKER_ERODE)))
    n, core_labels, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    big = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= bi.MARKER_MIN_AREA]
    assert len(big) == n_markers
    g = np.where(red, grad, np.nan)
    ax[1, 2].imshow(g[view], cmap="viridis", vmin=0, vmax=30)
    for i in big:
        cc, _ = cv2.findContours((core_labels == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for q in cc:
            ax[1, 2].plot(q[:, 0, 0] - 385, q[:, 0, 1] - 170, "w-", lw=1.5)
    ax[1, 2].set_title(f"gradient of L (8-bit scale) inside the red piece\nwhite outline = {len(big)} markers (gradient < {bi.GRAD_MAX})")
    parts = bi.labels_to_masks(labels_mk)
    sc = bi.score_split(labels_mk, REF)
    s_mk = (sc["iou_red_round"], sc["iou_red_heart"])
    draw(ax[1, 3], parts, f"watershed from low-gradient markers\nIoU round {s_mk[0]:.3f}, heart {s_mk[1]:.3f}")
    check("watershed + marker จากขอบ", [round(s_mk[0], 4), round(s_mk[1], 4)], [js["watershed_edge_markers"]["iou_red_round"], js["watershed_edge_markers"]["iou_red_heart"]])
    num("t9", f"แยกลูกโป่งสีแดง: {js}")
    j7 = res("7_instances.json")
    num("t9", f"ขั้นที่ 7 ทั้ง 7 ลูก: IoU { {i['name']: i['iou'] for i in j7['instances']} } · ต่ำสุด {j7['min_iou']} · เฉลี่ย {j7['mean_iou']}")
    off(ax[0, :3]); off(ax[1])
    save("t9_watershed.png")


# ---------------------------------------------------------------- 10
def t10_alpha():
    bg = cv2.resize(cv2.imread(os.path.join(IMG, "Taj_Mahal.jpg")), (BAL.shape[1], BAL.shape[0]))
    mask = (REF == 5).astype(np.uint8) * 255                          # ลูกโป่งหัวใจจากเฉลย

    def blend(alpha):
        a = (alpha.astype(np.float32) / 255.0)[..., None]
        return (a * BAL + (1 - a) * bg).astype(np.uint8)

    hard, soft5, soft21 = blend(mask), blend(cv2.GaussianBlur(mask, (5, 5), 0)), blend(cv2.GaussianBlur(mask, (21, 21), 0))
    y0, y1, x0, x1 = 172, 212, 585, 645
    fig, ax = plt.subplots(1, 5, figsize=(16, 3.3), gridspec_kw={"width_ratios": [1.1, 1.1, 1, 1, 1]})
    ax[0].imshow(mask, cmap="gray"); ax[0].set_title("alpha = mask of the heart balloon")
    ax[1].imshow(rgb(soft5)); ax[1].set_title("out = a*F + (1-a)*B")
    ax[1].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="white", lw=1.5))
    for a, im, t in zip(ax[2:], (hard, soft5, soft21), ("zoom: alpha 0 or 255", "zoom: alpha blurred 5x5", "zoom: alpha blurred 21x21")):
        a.imshow(rgb(im[y0:y1, x0:x1]), interpolation="nearest"); a.set_title(t)
    off(ax)
    save("t10_alpha.png")
    al = cv2.GaussianBlur(mask, (5, 5), 0)
    col = 620
    rows = [r for r in range(150, 230) if 0 < al[r, col] < 255]
    r = rows[len(rows) // 2]
    a = al[r, col] / 255
    num("t10", f"พิกเซลขอบ (แถว {r} คอลัมน์ {col}) หลังเบลอ mask 5×5: alpha = {al[r, col]}/255 = {a:.3f} · F (ลูกโป่ง) BGR {BAL[r, col].tolist()} · B (ทัชมาฮาล) BGR {bg[r, col].tolist()} → out {soft5[r, col].tolist()}")
    num("t10", f"จำนวนพิกเซลที่ alpha อยู่ระหว่าง 0 กับ 255: ไม่เบลอ {int(((mask > 0) & (mask < 255)).sum())} · เบลอ 5×5 {int(((al > 0) & (al < 255)).sum()):,} · เบลอ 21×21 {int(((cv2.GaussianBlur(mask, (21, 21), 0) > 0) & (cv2.GaussianBlur(mask, (21, 21), 0) < 255)).sum()):,}")


# ---------------------------------------------------------------- ข้อมูลของขั้นที่ 6 (เส้นที่ลากกำกับ)
CLASSES = ["wall", "orange", "red", "yellow_green", "purple", "cyan"]
CLASS_RGB = np.array([(200, 200, 200), (255, 165, 0), (255, 0, 0), (200, 255, 0), (150, 100, 200), (0, 255, 255)]) / 255
REF_TO_CLASS = np.array([0, 1, 1, 2, 3, 2, 4, 5])
STROKES = {
    0: [((30, 30), (30, 760)), ((60, 60), (280, 60)), ((150, 520), (150, 770)), ((512, 20), (512, 770)), ((200, 150), (120, 250))],
    1: [((190, 180), (350, 250)), ((230, 700), (330, 760)), ((380, 780), (460, 785))],
    2: [((200, 610), (490, 610)), ((380, 490), (430, 770)), ((210, 500), (330, 470))],
    3: [((80, 370), (290, 370)), ((180, 280), (180, 470))],
    4: [((300, 100), (480, 160)), ((390, 20), (390, 240))],
    5: [((320, 370), (490, 370)), ((400, 275), (400, 465))],
}


def stroke_pixels():
    H, W = BAL.shape[:2]
    ys, xs, ls, gs, g = [], [], [], [], 0
    taken = np.zeros((H, W), bool)
    for cls, segs in STROKES.items():
        for p, q in segs:
            m = np.zeros((H, W), np.uint8)
            cv2.line(m, p[::-1], q[::-1], 1, 1)
            m[taken] = 0; taken |= m > 0                               # พิกเซลตรงจุดตัดของ 2 เส้น นับให้เส้นแรกเส้นเดียว (แบบขั้นที่ 6 ของ LAB)
            a, b = np.nonzero(m)
            ys.append(a); xs.append(b); ls.append(np.full(a.size, cls)); gs.append(np.full(a.size, g)); g += 1
    return [np.concatenate(v) for v in (ys, xs, ls, gs)]


class NearestMean:
    def fit(self, X, y):
        self.mu = np.stack([X[y == k].mean(0) for k in range(len(CLASSES))]); return self

    def predict(self, X):
        return ((X[:, None] - self.mu[None]) ** 2).sum(2).argmin(1)


# ---------------------------------------------------------------- 11
def t11_ml():
    js, round0, _ = step6()
    ys, xs, ls, gs = stroke_pixels()
    check("จำนวนพิกเซลที่กำกับ", int(len(ls)), js["scribbles"]["n_pixels"])
    lab8 = cv2.cvtColor(cv2.GaussianBlur(BAL, (5, 5), 0), cv2.COLOR_BGR2Lab).astype(np.float32)
    X = lab8[ys, xs]
    truth = REF_TO_CLASS[REF]
    d_same = cKDTree(X).query(X, 2)[0][:, 1]                          # ระยะในปริภูมิ Lab ไปยังพิกเซลกำกับที่ใกล้ที่สุด (ไม่นับตัวเอง)
    d_other = np.empty(len(X))
    for g in np.unique(gs):
        me = gs == g
        other = (~me) & (ls == ls[me][0])
        d_other[me] = cKDTree(X[other]).query(X[me])[0]
    num("t11", f"พิกเซลกำกับ {len(ls):,} พิกเซล = {len(ls) / truth.size:.1%} ของภาพ จาก {len(np.unique(gs))} เส้น")
    num("t11", f"ระยะใน Lab (8 บิต) ไปยังเพื่อนบ้านที่ใกล้ที่สุด: ในชุดทั้งหมด ค่ากลาง {np.median(d_same):.2f} · เมื่อตัดเส้นของตัวเองออก (เหลือเส้นอื่นของคลาสเดียวกัน) ค่ากลาง {np.median(d_other):.2f}")
    share = np.bincount(truth.ravel(), minlength=6) / truth.size
    num("t11", f"สัดส่วนพิกเซลของแต่ละคลาสในเฉลย: {dict(zip(CLASSES, share.round(3).tolist()))} · ทายว่าเป็น wall ทุกพิกเซล: accuracy {share[0]:.3f} · mIoU {share[0] / 6:.3f}")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3), gridspec_kw={"width_ratios": [1.15, 1.3, 1.1]})
    vis = (rgb(BAL) * 0.6 + 100).astype(np.uint8)
    ax[0].imshow(vis)
    for g in np.unique(gs):
        me = gs == g
        ax[0].plot(xs[me], ys[me], ".", ms=2.5, color=CLASS_RGB[ls[me][0]] * 0.75)
    ax[0].axis("off"); ax[0].set_title(f"labels = {len(np.unique(gs))} scribbled strokes, {len(ls):,} pixels ({len(ls) / truth.size:.1%} of image)")
    names = [n for n in round0 if not n.startswith("nearest-mean")]         # nearest-mean อยู่ในกราฟขวา
    w = 0.27
    for i, (key, lab_, col) in enumerate([("cv_pixel", "5-fold CV, split by pixel", "#d62728"), ("cv_stroke", "5-fold CV, split by stroke (GroupKFold)", "#ff7f0e"), ("accuracy", "accuracy on the whole image (reference)", "#1f77b4")]):
        vals = [round0[n][key] for n in names]
        ax[1].bar(np.arange(len(names)) + (i - 1) * w, vals, w, label=lab_, color=col)
        for j, v in enumerate(vals):
            ax[1].text(j + (i - 1) * w, v + 0.01, f"{v:.2f}", ha="center", fontsize=7.5)
    ax[1].set_xticks(range(len(names))); ax[1].set_xticklabels([n.split(" (")[0] for n in names]); ax[1].set_ylim(0, 1.32)
    ax[1].legend(fontsize=8.5, loc="upper left"); ax[1].set_title("same models, three ways to score them")
    nm = round0["nearest-mean (Euclidean)"]
    ax[2].bar(range(6), nm["iou"], color=CLASS_RGB, edgecolor="k")
    for j, v in enumerate(nm["iou"]):
        ax[2].text(j, v + 0.015, f"{v:.2f}", ha="center", fontsize=9)
    ax[2].axhline(nm["accuracy"], color="k", ls="--"); ax[2].text(5.45, nm["accuracy"] + 0.015, f"pixel accuracy {nm['accuracy']:.3f}", ha="right", fontsize=9)
    ax[2].axhline(nm["miou"], color="gray", ls=":"); ax[2].text(5.45, nm["miou"] - 0.05, f"mIoU {nm['miou']:.3f}", ha="right", fontsize=9, color="gray")
    ax[2].set_xticks(range(6)); ax[2].set_xticklabels([c.replace("_", "\n") for c in CLASSES], fontsize=8.5); ax[2].set_ylim(0, 1.05)
    ax[2].set_title("nearest-mean: IoU per class")
    save("t11_ml.png")
    for n, r in round0.items():
        num("t11", f"ขั้นที่ 6 {n}: CV ระดับพิกเซล {r['cv_pixel']} · CV ระดับเส้น {r['cv_stroke']} · accuracy ทั้งภาพ {r['accuracy']} · mIoU {r['miou']}")


# ---------------------------------------------------------------- 12
def t12_kmeans():
    js = res("5_game0_clusters.json")
    panel, ball, pick, sp = ball_data()
    S = sp["ab"][pick]
    show = np.random.default_rng(1).choice(len(S), 6000, replace=False)
    col = rgb(panel)[ball][pick][show] / 255
    # Lloyd 2 ขั้นเขียนเอง เพื่อดูค่า objective ต่อรอบ
    centers, _ = kmeans_plusplus(S, 6, random_state=0)
    start = centers.copy()
    J = []
    for it in range(100):
        d = ((S[:, None] - centers[None]) ** 2).sum(2)
        lab_ = d.argmin(1); J.append(float(d.min(1).sum()))
        new = np.stack([S[lab_ == g].mean(0) for g in range(6)])
        if np.abs(new - centers).max() < 1e-3:
            break
        centers = new
    num("t12", f"Lloyd บนตัวอย่าง 20,000 พิกเซล (a*, b*) K = 6: objective รอบแรก {J[0]:,.0f} → รอบที่ {len(J)} {J[-1]:,.0f} (ลดลง {1 - J[-1] / J[0]:.1%}) · หยุดเมื่อจุดกลางขยับน้อยกว่า 0.001")

    fig, ax = plt.subplots(2, 3, figsize=(15, 9), gridspec_kw={"height_ratios": [1, 1.05]})
    ax[0, 0].scatter(S[show, 0], S[show, 1], c=col, s=3)
    ax[0, 0].scatter(start[:, 0], start[:, 1], marker="o", fc="none", ec="k", s=90, label="k-means++ start")
    ax[0, 0].scatter(centers[:, 0], centers[:, 1], marker="x", c="k", s=110, lw=2.5, label="centres after convergence")
    for s_, c_ in zip(start, centers[((start[:, None] - centers[None]) ** 2).sum(2).argmin(1)]):
        ax[0, 0].plot([s_[0], c_[0]], [s_[1], c_[1]], "k-", lw=0.8)
    ax[0, 0].set_xlabel("a*"); ax[0, 0].set_ylabel("b*"); ax[0, 0].legend(fontsize=8.5); ax[0, 0].set_title("ball pixels of game0.jpg in the a*-b* plane, K = 6")
    ax[0, 1].plot(range(1, len(J) + 1), J, "o-"); ax[0, 1].set_xlabel("iteration"); ax[0, 1].set_ylabel("objective (sum of squared distances)")
    ax[0, 1].set_title("each iteration lowers the objective")
    ks = [e["k"] for e in js["k_selection"]]
    sil = [e["silhouette"] for e in js["k_selection"]]
    ax[0, 2].plot(ks, sil, "o-", color="#1f77b4"); ax[0, 2].axvline(6, color="gray", ls=":")
    for k, v in zip(ks, sil):
        ax[0, 2].annotate(f"{v:.3f}", (k, v), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8)
    ax[0, 2].set_xlabel("K"); ax[0, 2].set_ylabel("silhouette score"); ax[0, 2].set_title("choosing K: silhouette peaks at K = 6"); ax[0, 2].set_ylim(0.5, 0.7)
    ax[1, 0].imshow(rgb(panel)); ax[1, 0].set_title("game0.jpg ball panel (150 balls)")
    for a, space in zip(ax[1, 1:], ("BGR", "ab")):
        km = KMeans(6, n_init=5, random_state=0).fit(sp[space][pick])
        labels = km.predict(sp[space])
        c = count_groups(labels, ball, 6)
        check(f"{space} k-means", c, next(e for e in js["comparison"] if e["space"] == space and e["method"] == "kmeans")["counts_sorted"])
        a.imshow(rgb(paint_groups(labels, ball, panel, 6)))
        a.set_title(f"k-means K = 6 in {'B, G, R' if space == 'BGR' else 'a*, b*'}: balls per cluster\n{c}  total {sum(c)}  (truth 150)", fontsize=10)
        num("t12", f"k-means K = 6 ใน {space}: จำนวนลูกของแต่ละกลุ่ม {c} รวม {sum(c)}")
    off(ax[1])
    save("t12_kmeans.png")
    num("t12", f"silhouette: {dict(zip(ks, sil))}")


# ---------------------------------------------------------------- 13
def t13_gmm():
    js = res("5_game0_clusters.json")
    panel, ball, pick, sp = ball_data()
    X = sp["ab"]; S = X[pick]
    gmm = GaussianMixture(6, covariance_type="full", n_init=3, random_state=0).fit(S)
    post = gmm.predict_proba(X)
    labels = post.argmax(1); conf = post.max(1)
    check("สัดส่วนพิกเซลที่ไม่แน่ใจ", round(float((conf < 0.9).mean()), 4), js["gmm_ab"]["uncertain_fraction"])
    eu = ((X[:, None] - gmm.means_[None]) ** 2).sum(2).argmin(1)       # จุดกลางเดียวกัน แต่วัดด้วยระยะ Euclidean
    differ = eu != labels
    num("t13", f"พิกเซลลูกบอล {len(X):,} พิกเซล: กลุ่มที่ใกล้ที่สุดแบบ Euclidean (ใช้จุดกลางของ GMM) ต่างจากกลุ่มที่ GMM เลือก {differ.mean():.2%}")
    for g in range(6):
        ev = np.sqrt(np.linalg.eigvalsh(gmm.covariances_[g]))[::-1]
        num("t13", f"component {g}: จุดกลาง (a*, b*) {gmm.means_[g].round(1).tolist()} · ส่วนเบี่ยงเบนมาตรฐาน แกนยาว {ev[0]:.1f} แกนสั้น {ev[1]:.1f} · น้ำหนัก {gmm.weights_[g]:.3f}")
    show = np.random.default_rng(1).choice(len(pick), 6000, replace=False)
    idx = pick[show]
    col = rgb(panel)[ball][idx] / 255
    t = np.linspace(0, 2 * np.pi, 100)
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.3), gridspec_kw={"width_ratios": [1, 1, 1.05, 1.1]})
    ax[0].scatter(X[idx, 0], X[idx, 1], c=col, s=3)
    for g in range(6):
        vals, vecs = np.linalg.eigh(gmm.covariances_[g])
        ell = gmm.means_[g] + 2 * (np.stack([np.cos(t), np.sin(t)], 1) * np.sqrt(vals)) @ vecs.T
        ax[0].plot(ell[:, 0], ell[:, 1], "k-", lw=1.2)
        r = np.sqrt(vals.mean())
        ax[0].plot(gmm.means_[g, 0] + 2 * r * np.cos(t), gmm.means_[g, 1] + 2 * r * np.sin(t), "k:", lw=0.9)
    ax[0].set_xlabel("a*"); ax[0].set_ylabel("b*"); ax[0].set_title("GMM: 2-sigma ellipses (solid)\nvs circles of equal variance (dotted)")
    ax[1].scatter(X[idx, 0], X[idx, 1], c=np.where(differ[idx], "#d62728", "#cccccc"), s=np.where(differ[idx], 8, 2))
    ax[1].scatter(gmm.means_[:, 0], gmm.means_[:, 1], marker="x", c="k", s=70)
    ax[1].set_xlabel("a*"); ax[1].set_title(f"red = Euclidean and Mahalanobis\ndisagree ({differ.mean():.1%} of ball pixels)")
    ks = [e["k"] for e in js["k_selection"]]
    bic = [e["bic"] for e in js["k_selection"]]
    drops = {k: round(bic[i] - bic[i + 1]) for i, k in enumerate(ks[:-1])}                      # BIC ที่ลดลงเมื่อเพิ่ม K จาก k เป็น k + 1
    ax[2].plot(ks, bic, "s-", color="#d62728"); ax[2].set_xlabel("K"); ax[2].set_ylabel("BIC (lower is better)")
    for k in ks[:-1]:
        ax[2].annotate(f"-{drops[k]:,}", ((k + k + 1) / 2, (bic[k - 2] + bic[k - 1]) / 2), xytext=(4, 4), textcoords="offset points", fontsize=7.5)
    ax[2].axvline(6, color="gray", ls=":"); ax[2].set_title("BIC keeps falling to K = 10,\nbut the drop collapses after K = 6-7")
    conf_map = np.full(ball.shape, np.nan, np.float32); conf_map[ball] = conf
    im = ax[3].imshow(conf_map[0:330, 0:420], cmap="viridis", vmin=0.3, vmax=1); ax[3].axis("off")
    ax[3].set_title("max posterior probability per pixel (crop)\nlow values sit on ball edges")
    fig.colorbar(im, ax=ax[3], fraction=0.04)
    save("t13_gmm.png")
    num("t13", f"BIC: {dict(zip(ks, bic))} · ลดลงต่อการเพิ่ม K ทีละ 1: {drops} · soft: { {k: v for k, v in js['gmm_ab'].items() if k != 'clusters'} }")


# ---------------------------------------------------------------- 14
def t14_classifiers():
    _, round0, gpc = step6()
    ys, xs, ls, gs = stroke_pixels()
    lab8 = cv2.cvtColor(cv2.GaussianBlur(BAL, (5, 5), 0), cv2.COLOR_BGR2Lab).astype(np.float32)
    X = lab8[ys, xs][:, 1:] - 128                                    # ใช้ 2 มิติ (a*, b*) เพื่อวาดเขตตัดสินใจ · LAB ใช้ L, a, b ครบ 3 มิติ
    models = {"nearest-mean (Euclidean)": NearestMean(), "QDA (Mahalanobis)": QuadraticDiscriminantAnalysis(reg_param=0.01), "kNN (k=5)": KNeighborsClassifier(5),
              "SVM (RBF, C=10)": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")), "random forest (200)": RandomForestClassifier(200, random_state=0)}
    lo, hi = X.min(0) - 10, X.max(0) + 10
    ga, gb = np.meshgrid(np.linspace(lo[0], hi[0], 260), np.linspace(lo[1], hi[1], 260))
    G = np.c_[ga.ravel(), gb.ravel()].astype(np.float32)
    sub = np.random.default_rng(0).choice(len(X), 900, replace=False)
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.6))
    for a, (name, model) in zip(ax.ravel(), models.items()):
        pred = model.fit(X, ls).predict(G).reshape(ga.shape)
        a.imshow(CLASS_RGB[pred] * 0.55 + 0.45, origin="lower", extent=[lo[0], hi[0], lo[1], hi[1]], aspect="auto")
        a.scatter(X[sub, 0], X[sub, 1], c=CLASS_RGB[ls[sub]], s=7, edgecolors="k", linewidths=0.3)
        r = round0[name]
        a.set_title(f"{name}\nLAB step 6 (L, a, b): mIoU {r['miou']:.3f}, accuracy {r['accuracy']:.3f}", fontsize=10)
        a.set_xlabel("a*"); a.set_ylabel("b*")
    a = ax[1, 2]
    names = list(round0) + [f"GP classifier ({gpc['n_train']} samples)"]
    vals = [round0[n]["miou"] for n in round0] + [gpc["miou"]]
    secs = [round0[n]["seconds"] for n in round0] + [gpc["seconds"]]
    a.barh(range(len(names)), vals, color="#1f77b4"); a.set_yticks(range(len(names))); a.set_yticklabels([n.split(" (")[0] for n in names], fontsize=9); a.invert_yaxis()
    for i, (v, s) in enumerate(zip(vals, secs)):
        a.text(v - 0.01, i, f"{v:.3f}  ({s:g} s)", va="center", ha="right", color="white", fontsize=9)
    a.set_xlim(0, 1); a.set_xlabel("mIoU on the whole image (round 0)"); a.set_title("LAB step 6: same strokes, six classifiers")
    fig.legend(handles=[Patch(fc=CLASS_RGB[k], ec="k", label=CLASSES[k]) for k in range(6)], loc="lower center", ncol=6, fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.035))
    save("t14_classifiers.png")
    for n in round0:
        r = round0[n]
        num("t14", f"{n}: accuracy {r['accuracy']:.3f} · mIoU {r['miou']:.3f} · IoU {dict(zip(CLASSES, np.round(r['iou'], 3).tolist()))} · {r['seconds']} วินาที")
    num("t14", f"GP classifier ({gpc['n_train']} ตัวอย่าง): accuracy {gpc['accuracy']:.3f} · mIoU {gpc['miou']:.3f} · {gpc['seconds']} วินาที")


# ---------------------------------------------------------------- 15
def vm_logpdf(theta, mu, kappa):
    return kappa * np.cos(theta - mu) - np.log(2 * np.pi) - (np.log(i0e(kappa)) + kappa)


def fit_von_mises_mixture(hist, k, iters=200):
    """EM ของ von Mises mixture บน histogram ของ Hue (แบบเดียวกับขั้นที่ 9 ของ LAB)"""
    h, mu = hist.copy(), []
    for _ in range(k):
        j = int(np.argmax(h)); mu.append(THETA[j])
        h[np.abs(np.angle(np.exp(1j * (THETA - THETA[j])))) < 0.35] = 0
    mu, kappa, pi = np.array(mu), np.full(k, 20.0), np.full(k, 1 / k)
    for _ in range(iters):
        logp = np.log(pi)[None] + vm_logpdf(THETA[:, None], mu[None], kappa[None])
        logp -= logp.max(1, keepdims=True)
        r = np.exp(logp); r /= r.sum(1, keepdims=True)
        r *= hist[:, None]
        nk = r.sum(0) + 1e-9
        C, S = (r * np.cos(THETA)[:, None]).sum(0), (r * np.sin(THETA)[:, None]).sum(0)
        mu = np.arctan2(S, C)
        rbar = np.clip(np.hypot(C, S) / nk, 1e-6, 0.9999)
        kappa = np.clip(rbar * (2 - rbar ** 2) / (1 - rbar ** 2), 0.5, 500)
        pi = nk / nk.sum()
    return mu % (2 * np.pi), kappa, pi


def t15_circular():
    js = res_images("9_hue_mixture_all.json")["game0.jpg"]
    red, vm, km = js["red_statistics"], js["von_mises"], js["kmeans"]
    panel = cv2.GaussianBlur(PANEL, (5, 5), 0)
    panel = flat(panel, gp_field(panel)[0])
    hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
    hue = hsv[..., 0]
    ball = (hsv[..., 1] >= 90) & (hsv[..., 2] >= 90)
    hist = np.bincount(hue[ball], minlength=180).astype(float)
    near_red = np.minimum(np.arange(180), 180 - np.arange(180)) <= 15
    w = hist * near_red
    lin = float((np.arange(180) * w).sum() / w.sum())
    c, s = (w * np.cos(THETA)).sum() / w.sum(), (w * np.sin(THETA)).sum() / w.sum()
    circ = float((np.arctan2(s, c) % (2 * np.pi)) * 180 / (2 * np.pi)); R = float(np.hypot(c, s))
    check("ค่าเฉลี่ยของสีแดงแบบเส้นตรง", round(lin, 2), red["linear_mean"], tol=0.006); check("ค่าเฉลี่ยบนวงกลม", round(circ, 2), red["circular_mean"], tol=0.006); check("R", round(R, 4), red["R"])
    lo, hi = w[:90].sum(), w[90:].sum()
    num("t15", f"พิกเซลสีแดง (Hue ห่างจาก 0 ไม่เกิน 15 บนวงกลม) {int(w.sum()):,} พิกเซล: ฝั่ง H 0-15 {lo / w.sum():.1%} · ฝั่ง H 165-179 {hi / w.sum():.1%} · ค่าเฉลี่ยตรง ๆ {lin:.1f} · ค่าเฉลี่ยบนวงกลม {circ:.1f} · R {R:.4f}")
    mu, kappa, pi = fit_von_mises_mixture(hist, 6)
    order = np.argsort((mu * 180 / (2 * np.pi) + 20) % 180)
    num("t15", f"von Mises mixture: Hue ของจุดกลาง {np.round(mu[order] * 180 / (2 * np.pi), 1).tolist()} · kappa {np.round(kappa[order], 1).tolist()} · น้ำหนัก {np.round(pi[order], 3).tolist()}  (json: Hue { {c: v['mu_h'] for c, v in vm['components'].items()} } · kappa { {c: v['kappa'] for c, v in vm['components'].items()} })")
    num("t15", f"k-means บน H ตรง ๆ: จุดกลาง {km['centers_h']} นับได้ {km['counts']} รวม {km['total']}")

    fig = plt.figure(figsize=(16, 4.6))
    a0 = fig.add_subplot(1, 3, 1, projection="polar")
    a0.bar(THETA, hist / hist.max(), width=2 * np.pi / 180, color=HUE_RGB, bottom=0.25)
    for ang, col, lab_ in [(lin, "k", f"arithmetic mean {lin:.1f}"), (circ, "#d62728", f"circular mean {circ:.1f}")]:
        a0.annotate("", xy=(ang * np.pi / 90, 1.2), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=col, lw=2.2))
        a0.plot([], [], color=col, lw=2.2, label=lab_)
    a0.set_xticks(np.arange(0, 2 * np.pi, np.pi / 6)); a0.set_xticklabels([str(int(v)) for v in np.arange(0, 180, 15)], fontsize=8); a0.set_yticks([])
    a0.legend(fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, -0.27)); a0.set_title("hue of ball pixels (game0.jpg) on the circle\nred = one cluster across H 0 / 179", fontsize=10)
    a1 = fig.add_subplot(1, 3, 2)
    th = np.linspace(-np.pi, np.pi, 721)
    for kap in (0.5, 2, 8, 40):
        a1.plot(th * 90 / np.pi, np.exp(vm_logpdf(th, 0, kap)), label=f"kappa = {kap:g}")
    a1.set_xlabel("hue distance from mu (OpenCV units, -90 to 90)"); a1.set_ylabel("density"); a1.legend(fontsize=9); a1.set_title("von Mises density: larger kappa = narrower")
    a2 = fig.add_subplot(1, 3, 3)
    a2.bar(np.arange(180), hist / hist.sum(), width=1, color=HUE_RGB)
    dens = (pi[None] * np.exp(vm_logpdf(THETA[:, None], mu[None], kappa[None]))) * (2 * np.pi / 180)
    a2.plot(np.arange(180), dens.sum(1), "k-", lw=1.3, label="von Mises mixture (K = 6, EM)")
    for i, cc in enumerate(km["centers_h"].values()):
        a2.axvline(cc, color="gray", ls="--", lw=1, label="centres of k-means on raw H" if i == 0 else None)
    a2.set_xlim(0, 180); a2.set_xlabel("Hue (OpenCV 0-179)"); a2.set_ylabel("fraction of ball pixels"); a2.legend(fontsize=8.5, loc="upper center")
    a2.set_title(f"counts: k-means on raw H {km['total']}, von Mises mixture {vm['total']} (truth 150)", fontsize=10)
    save("t15_circular.png")


# ---------------------------------------------------------------- 16
def white_patch(bgr, pct=99.9):
    """สีของแสง = เปอร์เซ็นไทล์สูงของแต่ละช่องสี (จุดแสงสะท้อนสีขาว) → หารออกให้จุดนั้นกลับเป็นขาว"""
    light = np.percentile(bgr.reshape(-1, 3), pct, axis=0)
    return np.clip(bgr / light * 255, 0, 255).astype(np.uint8), light


def gray_world(bgr):
    mean = bgr.reshape(-1, 3).mean(0)
    return np.clip(bgr * (mean.mean() / mean), 0, 255).astype(np.uint8), mean


def t16_light():
    imgs = {"game0.jpg": PANEL, "game0_dim.jpg": data_img("game0_dim.jpg")[:800], "game0_warm.jpg": data_img("game0_warm.jpg")[:800],
            "game0_shadow.jpg": data_img("game0_shadow.jpg")[:800], "game0_spot.jpg": data_img("game0_spot.jpg")[:800]}
    how = {"game0.jpg": "original", "game0_dim.jpg": "B, G, R x 0.35", "game0_warm.jpg": "B x 0.55, G x 0.85", "game0_shadow.jpg": "x 1.0 (left) to 0.30 (right)", "game0_spot.jpg": "spot light at (x 350, y 300)"}
    fig = plt.figure(figsize=(17, 8.4))
    gs = fig.add_gridspec(2, 10, height_ratios=[1, 1.02])
    totals = {}
    for i, (name, im) in enumerate(imgs.items()):
        a = fig.add_subplot(gs[0, 2 * i:2 * i + 2])
        c = count_fixed(im); totals[name] = sum(c.values())
        jn = "4_game0_w61_counts.json" if name == "game0.jpg" else f"4_{name[:-4]}_w61_counts.json"
        if os.path.exists(os.path.join(RES, jn)):                      # ขั้นที่ 4 ของ LAB ไม่ได้รันกับทุกภาพ
            check(f"นับด้วยช่วงตายตัว {name}", c, res(jn)["counts"])
        a.imshow(rgb(im)); a.axis("off"); a.set_title(f"{name}\n{how[name]}\nfixed HSV ranges count {totals[name]} / 150", fontsize=9.5)
    num("t16", f"นับด้วยช่วง HSV ตายตัว + ยอดของ distance transform (คำนวณที่นี่): {totals}")
    rows = []
    for cname, (y, x) in BALL_PTS.items():
        row = [cname] + [str(patch_median_hsv(imgs[n], y, x)) for n in ("game0.jpg", "game0_dim.jpg", "game0_warm.jpg")]
        rows.append(row)
        num("t16", f"ลูกบอล {cname} (แถว {y} คอลัมน์ {x}) ค่ากลางของ (H, S, V): เดิม {row[1]} · แสงน้อย {row[2]} · แสงสีส้ม {row[3]}")
    a = fig.add_subplot(gs[1, 0:4]); a.axis("off"); a.set_title("median (H, S, V) of one ball per colour", fontsize=10.5)
    tb = a.table(cellText=rows, colLabels=["ball", "original", "dim", "orange light"], cellLoc="center", bbox=[0.02, 0.08, 0.96, 0.84])
    tb.auto_set_font_size(False); tb.set_fontsize(9.5)
    ypts = [(765, 60), (765, 520), (765, 978)]                         # ลูกบอลสีเหลืองแถวล่าง: ซ้าย กลาง ขวา
    rows2 = []
    for (y, x), pos in zip(ypts, ("left", "middle", "right")):
        o, s_ = patch_median_hsv(PANEL, y, x), patch_median_hsv(imgs["game0_shadow.jpg"], y, x)
        rows2.append([f"{pos} (x {x})", str(o), str(s_)])
        num("t16", f"ลูกบอลสีเหลืองแถวล่าง {pos} (แถว {y} คอลัมน์ {x}): เดิม {o} · ภาพเงา {s_} · ค่าของสนามแสงจริง {np.load(os.path.join(DATA, 'illum_shadow.npy'))[y, x]:.2f}")
    a = fig.add_subplot(gs[1, 4:6]); a.axis("off"); a.set_title("yellow balls, bottom row:\noriginal vs shadow", fontsize=10.5)
    tb = a.table(cellText=rows2, colLabels=["ball", "original", "shadow"], cellLoc="center", bbox=[0.0, 0.3, 1.0, 0.55])
    tb.auto_set_font_size(False); tb.set_fontsize(8.5)

    warm = imgs["game0_warm.jpg"]
    wp, light = white_patch(warm); gw, mean = gray_world(warm)
    c_wp, c_gw = count_fixed(wp), count_fixed(gw)
    num("t16", f"game0_warm.jpg white-patch: เปอร์เซ็นไทล์ 99.9 ของ B, G, R = {light.round(0).astype(int).tolist()} (หาร 255 = {(light / 255).round(2).tolist()}) → นับได้ {sum(c_wp.values())} {'ตรงทุกสี' if c_wp == ANSWER else c_wp}")
    num("t16", f"game0_warm.jpg gray-world: ค่าเฉลี่ยของ B, G, R = {mean.round(1).tolist()} → ตัวคูณ {(mean.mean() / mean).round(2).tolist()} → นับได้ {sum(c_gw.values())} {'ตรงทุกสี' if c_gw == ANSWER else c_gw}")
    exact = np.percentile(PANEL.reshape(-1, 3) * np.array([0.55, 0.85, 1.0]), 99.9, axis=0)
    num("t16", f"เปอร์เซ็นไทล์ 99.9 ของภาพเดิม {np.percentile(PANEL.reshape(-1, 3), 99.9, axis=0).astype(int).tolist()} · ของ (ภาพเดิม × แสงสีส้ม) ก่อนบันทึกเป็น JPEG {exact.round(0).astype(int).tolist()} · ของไฟล์ game0_warm.jpg {light.round(0).astype(int).tolist()}")
    num("t16", f"game0.jpg (ภาพเดิม) ค่าเฉลี่ยของ B, G, R = {PANEL.reshape(-1, 3).mean(0).round(1).tolist()}")
    for cname, (y, x) in BALL_PTS.items():
        num("t16", f"  Hue ของลูกบอล {cname}: เดิม {patch_median_hsv(PANEL, y, x)[0]} · แสงสีส้ม {patch_median_hsv(warm, y, x)[0]} · หลัง white-patch {patch_median_hsv(wp, y, x)[0]} · หลัง gray-world {patch_median_hsv(gw, y, x)[0]}")
    dim_wp, light_d = white_patch(imgs["game0_dim.jpg"])
    c_d = count_fixed(dim_wp)
    num("t16", f"game0_dim.jpg white-patch: เปอร์เซ็นไทล์ 99.9 = {light_d.round(0).astype(int).tolist()} → นับได้ {sum(c_d.values())} {'ตรงทุกสี' if c_d == ANSWER else c_d}")
    a = fig.add_subplot(gs[1, 6:8]); a.imshow(rgb(wp)); a.axis("off")
    a.set_title(f"orange light, after white-patch\n(divide by 99.9th percentile per channel)\ncount {sum(c_wp.values())} / 150", fontsize=9.5)
    shadow = imgs["game0_shadow.jpg"]
    field = np.load(os.path.join(DATA, "illum_shadow.npy"))[:800]
    ff = flat(shadow, field); c_ff = count_fixed(ff)
    spot_ff = flat(imgs["game0_spot.jpg"], np.load(os.path.join(DATA, "illum_spot.npy"))[:800]); c_sp = count_fixed(spot_ff)
    num("t16", f"flat-field ด้วยสนามแสงจริง: game0_shadow.jpg นับได้ {sum(c_ff.values())} {'ตรงทุกสี' if c_ff == ANSWER else c_ff} · game0_spot.jpg นับได้ {sum(c_sp.values())} {'ตรงทุกสี' if c_sp == ANSWER else c_sp}")
    a = fig.add_subplot(gs[1, 8:10]); a.imshow(rgb(ff)); a.axis("off")
    a.set_title(f"shadow, after flat-field\n(divide by the true illumination field)\ncount {sum(c_ff.values())} / 150", fontsize=9.5)
    save("t16_light.png")


# ---------------------------------------------------------------- 17
def t17_gp():
    spot = cv2.GaussianBlur(data_img("game0_spot.jpg")[:800], (5, 5), 0)
    truth = np.load(os.path.join(DATA, "illum_spot.npy"))[:800]
    xy, y, V = light_samples(spot)
    H, W = V.shape
    row = xy[:, 1] == 280                                            # ตัวอย่างของแถวช่องที่ 4 (y = 240-320) → ปัญหา 1 มิติ
    x1, y1 = xy[row, 0] / 1000, y[row]
    keep = (x1 < 0.42) | (x1 > 0.78)                                   # ตัดตัวอย่างช่วงกลางออก ให้เกิดช่องว่าง
    xs_ = np.linspace(0, 1.012, 300)
    kern = ConstantKernel(1.0) * RBF(0.3, (0.05, 5.0)) + WhiteKernel(0.01)
    gp = GaussianProcessRegressor(kern, normalize_y=True, random_state=0).fit(x1[keep, None], y1[keep])
    m, s = gp.predict(xs_[:, None], return_std=True)
    num("t17", f"GP 1 มิติ (แถว 280 ของ game0_spot.jpg, ใช้ {int(keep.sum())} จาก {len(x1)} ตัวอย่าง): kernel หลังฝึก {gp.kernel_}")
    i_gap, i_dat = int(np.argmin(np.abs(xs_ - 0.60))), int(np.argmin(np.abs(xs_ - x1[keep][2])))
    num("t17", f"  ส่วนเบี่ยงเบนมาตรฐานของคำทำนาย: ที่ตำแหน่งที่มีตัวอย่าง (x = {xs_[i_dat] * 1000:.0f}) {s[i_dat]:.3f} · กลางช่องว่าง (x = {xs_[i_gap] * 1000:.0f}) {s[i_gap]:.3f} · ค่าเฉลี่ยของคำทำนายกลางช่องว่าง {m[i_gap]:.3f} · ตัวอย่างที่ถูกตัดออกตรงนั้น {y1[np.argmin(np.abs(x1 - 0.60))]:.3f}")
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.2), gridspec_kw={"width_ratios": [1.15, 1.15, 1.15, 1]})
    for a, (mm, ss, title) in zip(ax[:2], [(m, s, f"GP fitted: RBF length scale {gp.kernel_.k1.k2.length_scale * 1000:.0f} px"), (None, None, None)]):
        if title is None:
            g2 = GaussianProcessRegressor(ConstantKernel(gp.kernel_.k1.k1.constant_value) * RBF(0.04) + WhiteKernel(gp.kernel_.k2.noise_level), optimizer=None, normalize_y=True).fit(x1[keep, None], y1[keep])
            mm, ss = g2.predict(xs_[:, None], return_std=True); title = "same data, length scale fixed at 40 px"
            num("t17", f"  length scale 40 พิกเซล: ค่าเฉลี่ยของคำทำนายกลางช่องว่าง {mm[i_gap]:.3f} · ส่วนเบี่ยงเบนมาตรฐาน {ss[i_gap]:.3f}")
        a.fill_between(xs_ * 1000, mm - 2 * ss, mm + 2 * ss, color="#1f77b4", alpha=0.22, label="mean +/- 2 std")
        a.plot(xs_ * 1000, mm, color="#1f77b4", lw=2, label="GP posterior mean")
        a.plot(x1[keep] * 1000, y1[keep], "ko", ms=5, label="samples used")
        a.plot(x1[~keep] * 1000, y1[~keep], "o", mfc="none", mec="#d62728", ms=6, label="samples held out")
        a.set_xlabel("column (pixels)"); a.set_ylim(0.1, 1.25); a.set_title(title); a.legend(fontsize=8, loc="upper right")
    ax[0].set_ylabel("light sample = 99th percentile of V / 255")

    # สนามแสง 2 มิติของ game0_spot.jpg แบบขั้นที่ 8
    import illumination_gp as ig                                      # สคริปต์ของขั้นที่ 8: สนามแสงทั้ง 4 แบบมาจากฟังก์ชันชุดเดียวกับที่ให้ผลใน 8_*_field.json
    f_gp, std, kern2 = gp_field(spot)
    fields = {"GP (RBF + white)": f_gp, "polynomial degree 1": ig.fit_poly(xy, y, V.shape, 1), "polynomial degree 2": ig.fit_poly(xy, y, V.shape, 2),
              "local max + blur": ig.fit_max_filter(V)}
    js = step8("8_game0_spot_field.json"); js2 = step8("8_game0_shadow_field.json")
    r_i = 400
    ax[2].plot(truth[r_i] / truth.mean(), "k-", lw=3, label="true field")
    for name, f in fields.items():
        rmse = ig.normalized_rmse(f, truth)
        check(f"RMSE {name}", round(rmse, 4), js["methods"][name]["rmse"], tol=2e-4)
        ax[2].plot(f[r_i] / f.mean(), label=name)
    ax[2].set_xlabel("column (pixels)"); ax[2].set_ylabel("field / its mean"); ax[2].legend(fontsize=8); ax[2].set_title(f"game0_spot.jpg: field along row {r_i}")
    names = list(js["methods"])
    w = 0.38
    for i, (j_, lab_, col) in enumerate([(js, "game0_spot.jpg", "#1f77b4"), (js2, "game0_shadow.jpg", "#ff7f0e")]):
        vals = [j_["methods"][n]["rmse"] for n in names]
        ax[3].bar(np.arange(4) + (i - 0.5) * w, vals, w, label=lab_, color=col)
        for k, v in enumerate(vals):
            ax[3].text(k + (i - 0.5) * w, v + 0.004, f"{v:.3f}", ha="center", fontsize=7.5, rotation=90)
    ax[3].set_xticks(range(4)); ax[3].set_xticklabels(["GP", "poly 1", "poly 2", "local max\n+ blur"], fontsize=9); ax[3].set_ylim(0, 0.33)
    ax[3].set_ylabel("RMSE of the field shape"); ax[3].legend(fontsize=8.5); ax[3].set_title("LAB step 8: error of 4 estimators")
    save("t17_gp.png")
    num("t17", f"สนามแสง 2 มิติของ game0_spot.jpg: kernel หลังฝึก {kern2} · ส่วนเบี่ยงเบนมาตรฐาน {std.min():.4f}-{std.max():.4f}")
    for other in ("8_game0_dim_field.json", "8_game0_warm_field.json"):
        o = step8(other)
        num("t17", f"{o['image']}: ก่อนปรับแสง {o['before_total']} · " + " · ".join(f"{n}: นับได้ {v['total']}" for n, v in o["methods"].items()) + f" · kernel ของ GP {o['gp_kernel']}")
    j6 = res("6_classifier.json"); g = j6["gaussian_process"]
    num("t17", f"ขั้นที่ 6 GP classifier: ฝึก {g['n_train']} พิกเซล {g['seconds']} วินาที · mIoU {g['miou']} · ความไม่แน่ใจเฉลี่ย ทายถูก {g['mean_uncertainty_correct']} ทายผิด {g['mean_uncertainty_wrong']} · AUROC {g['auroc']} · CV ระดับพิกเซล {g['cv_pixel']} ระดับเส้น {g['cv_line']}")
    al = j6["active_learning"]
    num("t17", f"ขั้นที่ 6 active learning: ป้ายของ {len(al['points'])} กรอบ ({al['box']}×{al['box']}) = {[p['label'] for p in al['points']]}")
    for k, v in al["summary"].items():
        num("t17", f"  {STEP6_NAMES[k]}: mIoU ก่อน {v['miou_before']} · เพิ่มจุดที่ไม่แน่ใจ {v['miou_active']} · เพิ่มจุดสุ่ม เฉลี่ย {v['miou_random_mean']} (ช่วง {v['miou_random_min']}-{v['miou_random_max']})")
    for j_ in (js, js2):
        num("t17", f"{j_['image']}: ก่อนปรับแสง {j_['before_total']} · " + " · ".join(f"{n}: RMSE {v['rmse']} นับได้ {v['total']}" for n, v in j_["methods"].items()))


# ---------------------------------------------------------------- 18
def t18_calibration():
    js = {"methods": step10()}
    img = data_img("game0_chart.png")
    with open(os.path.join(DATA, "chart.json")) as f:
        patches = json.load(f)["patches"]
    seen = np.array([img[p["row"] + 8:p["row"] + p["size"] - 8, p["col"] + 8:p["col"] + p["size"] - 8].reshape(-1, 3).mean(0) for p in patches]) / 255
    true = np.array([p["bgr"] for p in patches]) / 255.0
    test = np.arange(24) % 4 == 3
    train = ~test
    de = lambda a, b: deltaE_ciede2000(rgb2lab(np.clip(a, 0, 1)[:, ::-1]), rgb2lab(np.clip(b, 0, 1)[:, ::-1]))
    lin = LinearRegression(fit_intercept=False).fit(seen[train], true[train])
    p3 = make_pipeline(PolynomialFeatures(3, include_bias=False), LinearRegression()).fit(seen[train], true[train])
    check("ΔE ชุดทดสอบ linear 3x3", round(float(de(lin.predict(seen[test]), true[test]).mean()), 3), round(js["methods"]["linear 3x3"]["de_test"], 3))
    check("ΔE ชุดทดสอบ polynomial 3", round(float(de(p3.predict(seen[test]), true[test]).mean()), 3), round(js["methods"]["polynomial degree 3"]["de_test"], 3))
    num("t18", f"เมทริกซ์ 3×3 (แถว = B, G, R ขาออก · คอลัมน์ = B, G, R ที่กล้องเห็น):\n{np.round(lin.coef_, 3)}")
    num("t18", f"จำนวนเทอมของ polynomial ดีกรี 3 ต่อช่องสี: {p3[0].fit(seen[:2]).n_output_features_} + ค่าคงที่ 1 = 20 → 3 ช่องสี 60 พารามิเตอร์ · ช่องฝึก {int(train.sum())} ช่อง = {int(train.sum()) * 3} ค่า")
    p3.fit(seen[train], true[train])
    p4 = make_pipeline(PolynomialFeatures(4, include_bias=False), LinearRegression()).fit(seen[train], true[train])
    num("t18", f"polynomial ดีกรี 4 (ไม่อยู่ใน LAB): ΔE ชุดฝึก {de(p4.predict(seen[train]), true[train]).mean():.2f} · ชุดทดสอบ {de(p4.predict(seen[test]), true[test]).mean():.2f}")

    fig, ax = plt.subplots(1, 4, figsize=(17, 4.4), gridspec_kw={"width_ratios": [1.1, 1.25, 1, 1.25]})
    cell = np.zeros((4 * 60, 6 * 90, 3))
    fix = np.clip(lin.predict(seen), 0, 1)
    for i in range(24):
        r, c = divmod(i, 6)
        for k, v in enumerate((seen[i], fix[i], true[i])):
            cell[r * 60 + 3:r * 60 + 57, c * 90 + 3 + k * 28:c * 90 + 3 + (k + 1) * 28] = v[::-1]
    ax[0].imshow(cell); ax[0].axis("off")
    for i in np.nonzero(test)[0]:
        r, c = divmod(i, 6)
        ax[0].add_patch(Rectangle((c * 90 + 1, r * 60 + 1), 88, 58, fill=False, ec="white", lw=2))
    ax[0].set_title("24 chart patches: seen | linear 3x3 | true\nwhite frame = 6 held-out patches", fontsize=10)
    names = list(js["methods"])
    w = 0.4
    for i, (key, lab_, col) in enumerate([("de_train", "18 training patches", "#7f7f7f"), ("de_test", "6 held-out patches", "#d62728")]):
        vals = [js["methods"][n][key] for n in names]
        ax[1].bar(np.arange(len(names)) + (i - 0.5) * w, vals, w, label=lab_, color=col)
        for k, v in enumerate(vals):
            ax[1].text(k + (i - 0.5) * w, v + 0.4, f"{v:.2f}", ha="center", fontsize=8)
    ax[1].set_xticks(range(len(names))); ax[1].set_xticklabels(["no\ncorrection", "linear\n3x3", "poly\ndeg 2", "poly\ndeg 3", "GP"], fontsize=9)
    ax[1].set_ylabel("mean Delta E (CIEDE2000)"); ax[1].legend(fontsize=9); ax[1].set_title("error on training vs held-out patches")
    lab_chart = rgb2lab(true[:, ::-1])
    balls = np.array([np.median(GAME[y - 8:y + 8, x - 8:x + 8].reshape(-1, 3), axis=0) for y, x in BALL_PTS.values()]) / 255
    lab_ball = rgb2lab(balls[:, ::-1])
    ax[2].scatter(lab_chart[train, 1], lab_chart[train, 2], c=true[train][:, ::-1], marker="s", s=70, edgecolors="k", label="chart, training")
    ax[2].scatter(lab_chart[test, 1], lab_chart[test, 2], c=true[test][:, ::-1], marker="D", s=70, edgecolors="k", linewidths=2, label="chart, held-out")
    ax[2].scatter(lab_ball[:, 1], lab_ball[:, 2], c=balls[:, ::-1], marker="o", s=260, edgecolors="k", label="the 6 ball colours")
    ax[2].axhline(0, color="gray", lw=0.6); ax[2].axvline(0, color="gray", lw=0.6)
    ax[2].set_xlabel("a*"); ax[2].set_ylabel("b*"); ax[2].legend(fontsize=8, loc="lower left"); ax[2].set_title("true colours in the a*-b* plane:\nchart patches vs the 6 ball colours", fontsize=10)
    hull = Delaunay(seen[train])                                       # เปลือกนูนของสี 18 ช่องฝึกในปริภูมิ B, G, R ที่กล้องเห็น
    seen_ball = np.array([np.median(img[y - 8:y + 8, x - 8:x + 8].reshape(-1, 3), axis=0) for y, x in BALL_PTS.values()]) / 255
    hsv0 = cv2.cvtColor(PANEL, cv2.COLOR_BGR2HSV)
    ballpx = img[:800][(hsv0[..., 1] >= 90) & (hsv0[..., 2] >= 90)][::50] / 255.0
    num("t18", f"สีที่กล้องเห็นของลูกบอล 6 สีอยู่นอกเปลือกนูนของ 18 ช่องฝึก: {dict(zip(BALL_PTS, (hull.find_simplex(seen_ball) < 0).tolist()))} · พิกเซลลูกบอล (ทุก 50 พิกเซล รวม {len(ballpx):,} พิกเซล) อยู่นอกเปลือกนูน {np.mean(hull.find_simplex(ballpx) < 0):.1%}")
    sat = lambda bgr01: cv2.cvtColor(np.uint8(np.round(bgr01 * 255)).reshape(-1, 1, 3), cv2.COLOR_BGR2HSV)[:, 0, 1]
    num("t18", f"S ของ HSV (สีจริง): แผ่นสี สูงสุด {sat(true).max()} ค่ากลาง {np.median(sat(true)):.0f} · ลูกบอล {dict(zip(BALL_PTS, sat(balls).tolist()))}")
    chroma = lambda L: np.hypot(L[:, 1], L[:, 2])
    num("t18", f"chroma (ระยะจากแกนสีเทาในระนาบ a*-b*): แผ่นสี สูงสุด {chroma(lab_chart).max():.1f} ค่ากลาง {np.median(chroma(lab_chart)):.1f} · ลูกบอล {dict(zip(BALL_PTS, chroma(lab_ball).round(1).tolist()))}")
    fixed = np.clip(p3.predict(img[:240, :480].reshape(-1, 3) / 255.0) * 255, 0, 255).astype(np.uint8).reshape(240, 480, 3)
    ax[3].imshow(np.vstack([rgb(img[:240, :480]), rgb(fixed)])); ax[3].axis("off")
    ax[3].set_title(f"top: game0_chart.png (count {js['methods']['no correction']['total']})\nbottom: after polynomial degree 3 (count {js['methods']['polynomial degree 3']['total']})", fontsize=10)
    save("t18_calibration.png")
    for n, r in js["methods"].items():
        num("t18", f"{n}: ΔE ชุดฝึก {r['de_train']:.2f} · ชุดทดสอบ {r['de_test']:.2f} (สูงสุด {r['de_test_max']:.2f}) · นับได้ {r['total']} {'ตรงทุกสี' if r['correct'] else r['counts']}")


# ---------------------------------------------------------------- 19
def t19_limits():
    cols = ["game0.jpg", "game0_dim.jpg", "game0_warm.jpg", "game0_shadow.jpg", "game0_spot.jpg", "game0_chart.png", "game0_twolights.jpg"]
    stem = lambda n: n.rsplit(".", 1)[0]
    table, ok = [], []

    def add(label, cells):
        table.append([label] + [("-" if c is None else str(c[0])) for c in cells]); ok.append([None] + [None if c is None else c[1] for c in cells])

    add("step 3: fixed HSV + erosion 45", [(res("3_game0_k45_counts.json")["total"], res("3_game0_k45_counts.json")["counts"] == ANSWER)] + [None] * 6)
    row = []
    for n in cols:
        p = os.path.join(RES, f"4_{stem(n)}_w61_counts.json")
        row.append((res(os.path.basename(p))["total"], res(os.path.basename(p))["counts"] == ANSWER) if os.path.exists(p) else None)
    row[cols.index("game0_chart.png")] = (step10()["no correction"]["total"], step10()["no correction"]["correct"])   # ขั้นที่ 10 นับภาพที่มีแผ่นสีด้วยวิธีของขั้นที่ 4 ก่อนแก้สี
    add("step 4: fixed HSV + distance transform", row)
    row = []
    for n in cols:
        p = f"8_{stem(n)}_field.json"
        if os.path.exists(os.path.join(RES, p)) :
            m = step8(p)["methods"]["GP (RBF + white)"]; row.append((m["total"], m["correct"]))
        else:
            row.append((150, True) if n == "game0.jpg" and False else None)
    add("step 8: + flat-field (GP)", row)
    j9 = res_images("9_hue_mixture_all.json") | res_images("9_hue_mixture_game0_twolights.json")
    row = [(j9[n]["von_mises"]["total"], j9[n]["von_mises"]["counts"] == ANSWER) if n in j9 else None for n in cols]
    add("step 9: + von Mises mixture of hue", row)
    j10 = step10()["polynomial degree 3"]
    add("step 10: colour calibration (poly 3) + fixed HSV", [None] * 5 + [(j10["total"], j10["correct"]), None])
    fig, ax = plt.subplots(figsize=(15, 3.3)); ax.axis("off")
    tb = ax.table(cellText=table, colLabels=["method  \\  image"] + [c.replace("game0_", "").replace("game0.jpg", "original").rsplit(".", 1)[0] for c in cols], loc="center", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(10.5); tb.scale(1, 2.0)
    for (r, c), cellobj in tb.get_celld().items():
        if r == 0:
            cellobj.set_facecolor("#dddddd"); continue
        if c == 0:
            cellobj.set_width(0.34); cellobj.get_text().set_ha("left"); continue
        state = ok[r - 1][c]
        cellobj.set_facecolor("#f4f4f4" if state is None else ("#c7e9c0" if state else "#fcbba1"))
    for (r, c), cellobj in tb.get_celld().items():
        if c == 0:
            cellobj.set_width(0.34)
    ax.set_title("ball count per method and image (truth 150)   green = every colour correct, red = wrong, '-' = not run in the lab", fontsize=11)
    save("t19_limits.png")
    for r in table:
        num("t19", " | ".join(r))
    num("t19", f"แยกลูกโป่งสีแดง 2 ลูก (ขั้นที่ 7): {res('7_instances.json')['red_split']}")


# ------------------------------------------------------------------ ข้อ 20-27 (ส่วน C และ D ของ LAB)
SIX = ["game0.jpg", "game0_dim.jpg", "game0_warm.jpg", "game0_shadow.jpg", "game0_spot.jpg", "game0_twolights.jpg"]
BALL_RGB = {"red": "red", "yellow": "gold", "green": "green", "cyan": "c", "blue": "blue", "purple": "purple"}


def six_panel(name):
    folder = IMG if name == "game0.jpg" else (os.path.join(LABDIR, "challenge") if "twolights" in name else DATA)
    return cv2.imread(os.path.join(folder, name))[:800]


def ball_truth():
    """สีจริงของพิกเซลลูกบอล (1-6) จากภาพเดิมด้วยช่วง Hue ของขั้นที่ 4"""
    truth = np.zeros(PANEL.shape[:2], np.uint8)
    for k, m in enumerate(hue_masks(PANEL).values(), 1):
        truth[m > 0] = k
    return truth


def log_chroma(bgr, white=None):
    img = (cv2.GaussianBlur(bgr, (5, 5), 0).astype(np.float32) + 1) / 256
    if white is not None:
        img = np.clip(img / white, 1 / 255, 1)
    log = np.log(img)
    return np.dstack([log[..., 0] - log[..., 1], log[..., 2] - log[..., 1]])


def local_white_field(bgr, window=121):
    img = (cv2.GaussianBlur(bgr, (5, 5), 0).astype(np.float32) + 1) / 256
    return np.dstack([cv2.GaussianBlur(cv2.dilate(img[..., c], np.ones((window, window), np.uint8)), (0, 0), 30) for c in range(3)])


def t20_logchroma():
    truth = ball_truth()
    names = ["game0.jpg", "game0_dim.jpg", "game0_warm.jpg"]
    panels = {n: six_panel(n) for n in names}
    y, x = BALL_PTS["blue"]
    for n in names:
        b, g, r = cv2.GaussianBlur(panels[n], (5, 5), 0)[y, x].astype(float)
        num("t20", f"ลูกบอลสีน้ำเงิน [{y}, {x}] ใน {n}: BGR ({b:.0f}, {g:.0f}, {r:.0f}) → log(B/G) {np.log((b + 1) / (g + 1)):.3f} · log(R/G) {np.log((r + 1) / (g + 1)):.3f}")
    num("t20", f"แสงสีส้ม (B×0.55, G×0.85, R×1): ค่าที่ควรเลื่อนตามทฤษฎี log(0.55/0.85) = {np.log(0.55 / 0.85):.3f} · log(1/0.85) = {np.log(1 / 0.85):.3f}")
    rng = np.random.default_rng(0)
    idx = rng.choice(int((truth > 0).sum()), 4000, replace=False)
    cols = [BALL_RGB[k] for k in RANGES]
    colour = [cols[k - 1] for k in truth[truth > 0][idx]]
    fig, ax = plt.subplots(1, 4, figsize=(21, 5))
    med = {}
    for a, (title, use_white) in zip(ax[1:3], [("log-chromaticity", False), ("log-chromaticity after dividing by local white", True)]):
        for n, marker, alpha in zip(names, ["o", "s", "^"], [0.25, 0.25, 0.25]):
            lc = log_chroma(panels[n], local_white_field(panels[n]) if use_white else None)
            pts = lc[truth > 0][idx]
            a.scatter(pts[:, 0], pts[:, 1], c=colour, s=4, alpha=alpha, marker=marker)
            med[(n, use_white)] = np.array([np.median(lc[truth == k], axis=0) for k in range(1, 7)])
            a.scatter(med[(n, use_white)][:, 0], med[(n, use_white)][:, 1], c="k", s=70, marker={"game0.jpg": "o", "game0_dim.jpg": "s", "game0_warm.jpg": "^"}[n],
                      facecolors="none", label=n.replace("game0_", "").replace(".jpg", "").replace("game0", "original") + " (class medians)")
        a.set_xlabel("log(B / G)"); a.set_ylabel("log(R / G)"); a.set_title(title); a.legend(fontsize=8); a.grid(alpha=0.3)
    for use_white in (False, True):
        for n in names[1:]:
            shift = np.median(med[(n, use_white)] - med[("game0.jpg", use_white)], axis=0)
            num("t20", f"{'หลังหารค่าขาวเฉพาะบริเวณ' if use_white else 'log-chromaticity ตรง ๆ'} · {n}: ค่ากลางของ 6 สีเลื่อนจากภาพเดิม ({shift[0]:+.3f}, {shift[1]:+.3f})")
    strip = np.hstack([cv2.resize(panels[n][0:300, 0:400], None, fx=0.5, fy=0.5) for n in names])
    ax[0].imshow(rgb(strip)); ax[0].axis("off"); ax[0].set_title("same balls: original | dim (x0.35) | warm (B x0.55, G x0.85)")
    # ช่องสีที่มืดทำให้ log-ratio แกว่ง: ส่วนเบี่ยงเบนมาตรฐานของ log(R/G) ของลูกบอลสีน้ำเงิน (R ต่ำ) เทียบกับ a* ของ Lab
    lc = log_chroma(PANEL); lab = cv2.cvtColor(cv2.GaussianBlur(PANEL, (5, 5), 0).astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    spread_lc = [float(np.sqrt(np.linalg.eigvalsh(np.cov(lc[truth == k].T)).max() / np.linalg.eigvalsh(np.cov(lc[truth == k].T)).min())) for k in range(1, 7)]
    spread_ab = [float(np.sqrt(np.linalg.eigvalsh(np.cov(lab[truth == k][:, 1:].T)).max() / np.linalg.eigvalsh(np.cov(lab[truth == k][:, 1:].T)).min())) for k in range(1, 7)]
    pos = np.arange(6)
    ax[3].bar(pos - 0.2, spread_lc, 0.4, label="log-chromaticity"); ax[3].bar(pos + 0.2, spread_ab, 0.4, label="Lab a*, b*")
    ax[3].set_xticks(pos); ax[3].set_xticklabels(list(RANGES)); ax[3].set_ylabel("long axis / short axis of the cluster"); ax[3].legend(); ax[3].set_title("cluster elongation in game0.jpg")
    num("t20", f"ความยาวแกนยาวต่อแกนสั้นของกลุ่มสี (แดง เหลือง เขียว ฟ้า น้ำเงิน ม่วง) · log-chromaticity {np.round(spread_lc, 1).tolist()} · a*b* {np.round(spread_ab, 1).tolist()}")
    num("t20", f"ขั้นที่ 13 macro-F1 / ภาพที่นับถูก: " + " · ".join(f"{k} {v['macro_f1_mean']} / {v['images_correct']}" for k, v in step13().items()))
    save("t20_logchroma.png")


def t21_trees():
    from sklearn.tree import DecisionTreeClassifier, plot_tree
    ys, xs, labels, groups = stroke_pixels()
    lab8 = cv2.cvtColor(cv2.GaussianBlur(BAL, (5, 5), 0), cv2.COLOR_BGR2Lab).astype(np.float32)
    X = lab8[ys, xs]
    j = res("14_boosting_regions.json")
    fig = plt.figure(figsize=(22, 10))
    ax = fig.add_subplot(2, 2, 1)
    tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, labels)
    plot_tree(tree, feature_names=["L", "a", "b"], class_names=CLASSES, filled=True, impurity=True, fontsize=7, ax=ax)
    ax.set_title(f"a real depth-3 tree fitted to the {len(labels):,} stroke pixels (accuracy on strokes {tree.score(X, labels):.3f})")
    root = tree.tree_
    num("t21", f"ต้นไม้ลึก 3: คำถามแรก {['L', 'a', 'b'][root.feature[0]]} <= {root.threshold[0]:.1f} · Gini ที่ราก {root.impurity[0]:.3f} · ใบ {tree.get_n_leaves()} ใบ · accuracy บนเส้น {tree.score(X, labels):.3f}")
    ax = fig.add_subplot(2, 4, 3)
    d = j["tree_depth_curve"]
    ax.plot([v["actual_depth"] for v in d], [v["train_accuracy"] for v in d], "o--", label="accuracy on strokes (train)")
    ax.plot([v["actual_depth"] for v in d], [v["full_miou"] for v in d], "o-", label="mIoU on whole image")
    ax.set_xlabel("depth of one tree"); ax.legend(fontsize=8); ax.grid(alpha=0.3); ax.set_title("one tree, deeper")
    ax = fig.add_subplot(2, 4, 4)
    d = j["boosting_curve"]
    ax.semilogx([v["max_iter"] for v in d], [v["train_accuracy"] for v in d], "o--", label="accuracy on strokes (train)")
    ax.semilogx([v["max_iter"] for v in d], [v["full_miou"] for v in d], "o-", label="mIoU on whole image")
    ax.set_xlabel("boosting rounds"); ax.legend(fontsize=8); ax.grid(alpha=0.3); ax.set_title("gradient boosting, more rounds")
    ax = fig.add_subplot(2, 2, 3)
    models = j["models_lab3"]                                       # ลำดับ: logistic, tree, random_forest, extra_trees, hist_gb, svm_rbf
    names = list(models)
    ax.barh(range(len(names)), [models[n]["full_miou"] for n in names], color=["C7", "C1", "C2", "C2", "C3", "C0"])
    for i, n in enumerate(names):
        ax.text(models[n]["full_miou"] + 0.003, i, f"{models[n]['full_miou']:.3f}", va="center")
    ax.set_yticks(range(len(names))); ax.set_yticklabels([MODEL_NAMES[n] for n in names]); ax.invert_yaxis(); ax.set_xlim(0.8, 0.97); ax.set_title("step 14: mIoU on balloon.jpg, trained on the same strokes")
    ax = fig.add_subplot(2, 2, 4)
    imp = res("12_synth_ablation.json")["importance"]
    feats = imp["feature_names"]; pos = np.arange(len(feats))
    ax.barh(pos - 0.27, imp["impurity_plain"], 0.27, label="impurity, trained on plain")
    ax.barh(pos, imp["impurity_full"], 0.27, label="impurity, trained on full")
    ax.barh(pos + 0.27, imp["permutation_full_mean"], 0.27, label="permutation, trained on full")
    ax.set_yticks(pos); ax.set_yticklabels(feats); ax.invert_yaxis(); ax.legend(fontsize=8); ax.set_title("step 12: feature importance of ExtraTrees")
    for n in names:
        num("t21", f"ขั้นที่ 14 {MODEL_NAMES[n]}: accuracy บนเส้น {models[n]['train_accuracy']} · mIoU {models[n]['full_miou']} · เวลาฝึก {models[n]['fit_seconds']} + ทำนาย {models[n]['predict_seconds']} วินาที")
    num("t21", "ขั้นที่ 14 ต้นไม้ 1 ต้น (ความลึก: accuracy บนเส้น / mIoU): " + " · ".join(f"{v['actual_depth']}: {v['train_accuracy']} / {v['full_miou']}" for v in j["tree_depth_curve"]))
    num("t21", "ขั้นที่ 14 boosting (จำนวนรอบ: accuracy บนเส้น / mIoU): " + " · ".join(f"{v['max_iter']}: {v['train_accuracy']} / {v['full_miou']}" for v in j["boosting_curve"]))
    num("t21", f"ขั้นที่ 14 ทายว่าเป็น wall ทุกพิกเซล: {j['all_wall_baseline']}")
    num("t21", f"ขั้นที่ 12 importance รายกลุ่ม · impurity plain {imp['impurity_plain_groups']} · impurity full {imp['impurity_full_groups']} · permutation full {imp['permutation_full_groups']}")
    save("t21_trees.png")


def t22_synth():
    j = step12_rows()
    synth = os.path.join(DATA, "synth")
    fig = plt.figure(figsize=(22, 9))
    tiles = [("real: game0.jpg", PANEL[430:670, 0:320])] + [(f"synthetic scene 01: {k}", cv2.imread(os.path.join(synth, f"scene_01_{k}.jpg"))[60:300, 0:320]) for k in ("plain", "bright", "full")]
    lab = cv2.imread(os.path.join(synth, "scene_01_label.png"), cv2.IMREAD_GRAYSCALE)[60:300, 0:320]
    pal = np.array([(40, 30, 30), (255, 0, 0), (255, 220, 0), (0, 200, 0), (0, 220, 255), (0, 60, 255), (200, 0, 220)] + [(0, 0, 0)] * 248 + [(255, 255, 255)], np.uint8)
    for i, (title, im) in enumerate(tiles + [("label of scene 01 (white = edge, not used)", None)]):
        ax = fig.add_subplot(2, 5, i + 1)
        ax.imshow(rgb(im) if im is not None else pal[lab]); ax.axis("off"); ax.set_title(title, fontsize=10)
    ax = fig.add_subplot(2, 1, 2)
    rows = list(j)
    totals = np.array([[r["total"] for r in j[k]["real"]] for k in rows]); right = np.array([[r["correct"] for r in j[k]["real"]] for k in rows])
    ax.imshow(np.where(right, 1.0, 0.0), cmap="RdYlGn", vmin=-0.4, vmax=1.4, aspect="auto")
    for (a, b), v in np.ndenumerate(totals):
        ax.text(b, a, str(v), ha="center", va="center", fontsize=12)
    ax.set_xticks(range(6)); ax.set_xticklabels([s.replace("game0_", "").replace(".jpg", "").replace("game0", "original") for s in SIX])
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"trained on {k.replace('HistGradientBoosting', 'HGB').replace('ExtraTrees', 'ET')}\nval. acc. {j[k]['val_accuracy_same_light']:.3f} / {j[k]['val_accuracy_full_light']:.3f}" for k in rows])
    ax.set_title("step 12: ball count on the 6 real images (truth 150) by training set; green = every colour correct | val. acc. = held-out scenes, same light as training / full random light")
    for k in rows:
        num("t22", f"ฝึกด้วย {k}: accuracy ฉากที่กันไว้ (แสงแบบเดียวกับที่ฝึก) {j[k]['val_accuracy_same_light']} · (แสงสุ่มครบ) {j[k]['val_accuracy_full_light']} · ผลรวม {[r['total'] for r in j[k]['real']]} · ถูก {j[k]['real_images_correct']}/6")
    j11 = res("11_synth_real.json")
    for k, v in j11["models"].items():
        num("t22", f"ขั้นที่ 11 {MODEL_NAMES[k]}: ฝึก {v['fit_seconds']} วินาที · accuracy ฉากที่กันไว้ {v['val_accuracy']} · macro-F1 {v['val_macro_f1']} · ภาพจริงถูก {v['real_images_all_correct']}/6 · ผลรวม {[r['total'] for r in v['real'].values()]}")
    save("t22_synth.png")


def t23_curves():
    j = res("12_synth_ablation.json")
    cp = [{**c, "pixels": c["n_train"], "real_images_correct": c["real_images_all_correct"]} for c in j["pixel_curve"]]
    cs = [{**c, "scenes": c["n_scenes"], "real_images_correct": c["real_images_all_correct"]} for c in j["scene_curve"]]
    fig, ax = plt.subplots(1, 3, figsize=(20, 5))
    ax[0].semilogx([c["pixels"] for c in cp], [1 - c["train_accuracy"] for c in cp], "o--", label="error on training pixels")
    ax[0].semilogx([c["pixels"] for c in cp], [1 - c["val_accuracy"] for c in cp], "o-", label="error on held-out scenes")
    for c in cp:
        ax[0].annotate(f"{c['real_images_correct']}/6", (c["pixels"], 1 - c["val_accuracy"]), textcoords="offset points", xytext=(0, 8), ha="center")
    ax[0].set_xlabel("training pixels (32 scenes)"); ax[0].set_ylabel("error = 1 - accuracy"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[0].set_title("more pixels: the gap closes slowly\n(label = real images counted correctly)")
    ax[1].plot([c["scenes"] for c in cs], [1 - c["train_accuracy"] for c in cs], "o--", label="error on training pixels")
    ax[1].plot([c["scenes"] for c in cs], [1 - c["val_accuracy"] for c in cs], "o-", label="error on held-out scenes")
    for c in cs:
        ax[1].annotate(f"{c['real_images_correct']}/6", (c["scenes"], 1 - c["val_accuracy"]), textcoords="offset points", xytext=(0, 8), ha="center")
    ax[1].set_xscale("log", base=2); ax[1].set_xlabel("training scenes (always 32,000 pixels)"); ax[1].legend(); ax[1].grid(alpha=0.3)
    ax[1].set_title("more scenes, same number of pixels:\nvariety of lighting matters more than pixel count")
    b = res("14_boosting_regions.json")["models_lab3"]
    names = list(b); pos = np.arange(len(names))
    ax[2].bar(pos - 0.27, [b[n]["train_accuracy"] for n in names], 0.27, label="accuracy on strokes (train)")
    ax[2].bar(pos, [b[n]["cv_line"] for n in names], 0.27, label="CV, whole strokes held out")
    ax[2].bar(pos + 0.27, [b[n]["full_accuracy"] for n in names], 0.27, label="true accuracy on whole image")
    ax[2].set_xticks(pos); ax[2].set_xticklabels([MODEL_NAMES[n].split(" (")[0] for n in names], rotation=20); ax[2].set_ylim(0.0, 1.02); ax[2].legend(fontsize=8, loc="lower left")
    ax[2].set_title("step 14: three ways to score the same six models")
    for n in names:
        num("t23", f"ขั้นที่ 14 {MODEL_NAMES[n]}: accuracy บนเส้น {b[n]['train_accuracy']} · CV แบบกันทั้งเส้น {b[n]['cv_line']} · accuracy ทั้งภาพ {b[n]['full_accuracy']}")
    for c in cp:
        num("t23", f"32 ฉาก · {c['pixels']:,} พิกเซล: accuracy ชุดฝึก {c['train_accuracy']} · ฉากที่กันไว้ {c['val_accuracy']} · ภาพจริงถูก {c['real_images_correct']}/6")
    for c in cs:
        num("t23", f"{c['scenes']} ฉาก · 32,000 พิกเซล: accuracy ชุดฝึก {c['train_accuracy']} · ฉากที่กันไว้ {c['val_accuracy']} · ภาพจริงถูก {c['real_images_correct']}/6")
    save("t23_curves.png")


def plate_dots():
    img = cv2.imread(os.path.join(DATA, "plate.png")).astype(np.float32) / 255
    ids = cv2.imread(os.path.join(DATA, "plate_dots.png"), cv2.IMREAD_UNCHANGED).ravel()
    with open(os.path.join(DATA, "plate.json")) as f:
        y = np.array([d["figure"] for d in json.load(f)["dots"]])
    area = np.bincount(ids, minlength=len(y) + 1)[1:]
    bgr = np.stack([np.bincount(ids, weights=img[..., c].ravel(), minlength=len(y) + 1)[1:] / area for c in range(3)], axis=1)
    return img, bgr, y


def t24_pca_lda():
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    img, X, y = plate_dots()
    pca = PCA(3).fit(X)
    Z = pca.transform(X)
    lda = LinearDiscriminantAnalysis().fit(X, y)
    w = lda.scalings_[:, 0] / np.linalg.norm(lda.scalings_[:, 0])
    fig, ax = plt.subplots(1, 4, figsize=(22, 5.2))
    ax[0].scatter(X[y == 0, 1], X[y == 0, 2], s=8, c="olive", label="ground dots"); ax[0].scatter(X[y == 1, 1], X[y == 1, 2], s=8, c="tomato", label="digit dots")
    m = X.mean(0)
    for comp, ratio, c, name in [(pca.components_[0], pca.explained_variance_ratio_[0], "k", "PCA 1"), (pca.components_[1], pca.explained_variance_ratio_[1], "C0", "PCA 2")]:
        ax[0].plot([m[1] - 0.35 * comp[1], m[1] + 0.35 * comp[1]], [m[2] - 0.35 * comp[2], m[2] + 0.35 * comp[2]], color=c, lw=2.5, label=f"{name} ({ratio:.0%} of variance)")
    ax[0].plot([m[1] - 0.35 * w[1], m[1] + 0.35 * w[1]], [m[2] - 0.35 * w[2], m[2] + 0.35 * w[2]], "m--", lw=2.5, label="LDA axis")
    ax[0].set_xlabel("G (mean of dot)"); ax[0].set_ylabel("R (mean of dot)"); ax[0].legend(fontsize=8); ax[0].set_title("plate.png: 1,116 dots in the G-R plane (axes projected)"); ax[0].set_aspect("equal")
    jp = res("16_plate_channels.json")["axes"]
    for a, vals, name, key in [(ax[1], Z[:, 0], "PCA 1", "PCA1"), (ax[2], Z[:, 1], "PCA 2", "PCA2")]:
        a.hist(vals[y == 0], 40, color="olive", alpha=0.7, label="ground dots"); a.hist(vals[y == 1], 40, color="tomato", alpha=0.7, label="digit dots")
        a.set_title(f"{name}: AUC {jp[key]['auc']:.3f}"); a.legend(fontsize=8); a.set_xlabel("value of the dot on this axis")
    j13 = step13()
    keys = list(j13)
    ax[3].barh(range(len(keys)), [j13[k]["macro_f1_mean"] for k in keys], color=["C7", "C7", "C7", "C2", "C1", "C2"])
    for i, k in enumerate(keys):
        ax[3].text(j13[k]["macro_f1_mean"] + 0.01, i, f"{j13[k]['macro_f1_mean']:.3f}  ({j13[k]['images_correct']}/6 images)", va="center")
    ax[3].set_yticks(range(len(keys))); ax[3].set_yticklabels(keys); ax[3].invert_yaxis(); ax[3].set_xlim(0, 1.35); ax[3].set_title("step 13: macro-F1 of k-means (K = 6) on 6 lightings pooled")
    num("t24", f"แผ่นจุด: สัดส่วนความแปรปรวนของ PCA {pca.explained_variance_ratio_.round(3).tolist()} · ทิศ (B, G, R) ของแกน 1 {pca.components_[0].round(2).tolist()} แกน 2 {pca.components_[1].round(2).tolist()}")
    num("t24", f"แผ่นจุด: AUC ของ PCA 1 {jp['PCA1']['auc']} · PCA 2 {jp['PCA2']['auc']} · LDA {jp['LDA']['auc']} · ทิศ (B, G, R) ของ LDA {w.round(2).tolist()}")
    check("PCA variance ratio", pca.explained_variance_ratio_.round(4).tolist(), [p["explained_variance_ratio"] for p in res("16_plate_channels.json")["pca"]])
    num("t24", "ขั้นที่ 13: " + " · ".join(f"{k}: F1 {j13[k]['macro_f1_mean']} Fisher {j13[k]['fisher_ratio']} ถูก {j13[k]['images_correct']}/6" for k in keys))
    save("t24_pca_lda.png")


def t25_conformal():
    j = res("15_conformal.json")
    alphas = j["alphas"]; target = [1 - a for a in alphas]
    names = j["real_images"]
    title = {"raw": "raw only", "all": "all features"}
    part = lambda r: {"coverage": r["coverage"], "mean_size": r["mean_set_size"], "empty": r["empty_fraction"], "ambiguous": r["multi_fraction"]}
    models = {title[m]: {"synthetic_test_accuracy": e["accuracy"]["test"], "real_accuracy": e["accuracy"]["real_per_image"],
                         "by_alpha": {str(a): {"q": e["alphas"][f"{a:.2f}"]["q"], "synthetic_test": part(e["alphas"][f"{a:.2f}"]["test"]),
                                               "real": {n: part(e["alphas"][f"{a:.2f}"]["real_per_image"][n]) for n in names}} for a in alphas}}
              for m, e in j["models"].items()}
    balls = j["balls"]
    amb = {c: (v["multi_color"], v["balls"]) for c, v in balls["summary"].items()}
    sets = {k: n for v in balls["summary"].values() for k, n in v["multi_sets"].items()}
    fig, ax = plt.subplots(1, 4, figsize=(23, 5.2))
    ax[0].plot(target, target, "k:", label="target 1 - alpha")
    for (m, e), c in zip(models.items(), ["C1", "C0"]):
        ax[0].plot(target, [e["by_alpha"][str(a)]["synthetic_test"]["coverage"] for a in alphas], "o-", color=c, label=f"{m}: held-out synthetic scenes")
        ax[0].plot(target, [np.mean([e["by_alpha"][str(a)]["real"][n]["coverage"] for n in names]) for a in alphas], "s--", color=c, label=f"{m}: 6 real images (mean)")
        ax[1].plot(target, [e["by_alpha"][str(a)]["synthetic_test"]["mean_size"] for a in alphas], "o-", color=c, label=f"{m}: synthetic")
        ax[1].plot(target, [np.mean([e["by_alpha"][str(a)]["real"][n]["mean_size"] for n in names]) for a in alphas], "s--", color=c, label=f"{m}: real (mean)")
        ax[2].plot(target, [e["by_alpha"][str(a)]["synthetic_test"]["empty"] for a in alphas], "o-", color=c, label=f"{m}: empty sets")
        ax[2].plot(target, [e["by_alpha"][str(a)]["synthetic_test"]["ambiguous"] for a in alphas], "^--", color=c, label=f"{m}: sets with 2+ classes")
    ax[0].set_xlabel("target coverage 1 - alpha"); ax[0].set_ylabel("measured coverage"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3); ax[0].set_title("coverage: promised vs measured")
    ax[1].axhline(1, color="k", lw=0.8); ax[1].set_xlabel("target coverage 1 - alpha"); ax[1].set_ylabel("mean set size"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3); ax[1].set_title("set size")
    ax[2].set_xlabel("target coverage 1 - alpha"); ax[2].set_ylabel("fraction of pixels (synthetic test scenes)"); ax[2].legend(fontsize=8); ax[2].grid(alpha=0.3); ax[2].set_title("empty and ambiguous sets")
    ax[3].bar(range(6), [v[1] for v in amb.values()], color="0.85", label="balls of this colour")
    ax[3].bar(range(6), [v[0] for v in amb.values()], color=[BALL_RGB[k] for k in amb], label="coloured = balls whose set has 2 colours")
    ax[3].set_xticks(range(6)); ax[3].set_xticklabels(list(amb)); ax[3].legend(fontsize=8)
    ax[3].set_title(f"raw-only model on {balls['image']}, alpha = {balls['alpha']}\nsets found: {sets}", fontsize=10)
    for m, e in models.items():
        num("t25", f"{m}: accuracy คำตอบเดี่ยว ฉากทดสอบ {e['synthetic_test_accuracy']} · ภาพจริง {list(e['real_accuracy'].values())}")
        for a in alphas:
            r = e["by_alpha"][str(a)]
            num("t25", f"  α {a}: q {r['q']} · ฉากทดสอบ coverage {r['synthetic_test']['coverage']} ขนาด {r['synthetic_test']['mean_size']} ว่าง {r['synthetic_test']['empty']} กำกวม {r['synthetic_test']['ambiguous']}"
                       f" · ภาพจริง coverage เฉลี่ย {np.mean([r['real'][n]['coverage'] for n in names]):.4f} ต่ำสุด {min(r['real'][n]['coverage'] for n in names)} ขนาดเฉลี่ย {np.mean([r['real'][n]['mean_size'] for n in names]):.3f}")
    num("t25", f"ลูกที่เซตมี 2 สี (จำนวนลูกที่เซตมีหลายสี, จำนวนลูกของสีนั้น): {amb} · {sets}")
    save("t25_conformal.png")


def tray_scores():
    import tray_anomaly as ta                                        # สคริปต์ของขั้นที่ 17 จากรอบที่รันพรอมต์ตามตัวอักษร (find_pieces, fit_scorers)
    with open(os.path.join(DATA, "tray.json"), encoding="utf-8") as f:
        truth = json.load(f)
    imgs = {n: cv2.imread(os.path.join(DATA, n)) for n in ("tray_normal.png", "tray_val.png", "tray_test.png")}
    pc = {n: ta.find_pieces(im, truth[n]) for n, im in imgs.items()}
    Xn = pc["tray_normal.png"]["feature"]
    v, t = pc["tray_val.png"], pc["tray_test.png"]
    sc, gmm, _ = ta.fit_scorers(Xn)
    return Xn, (v["feature"], v["anomaly"]), (imgs["tray_test.png"], t["feature"], t["anomaly"], t["kind"], t["centroid"]), \
        {"Mahalanobis (1 Gaussian)": sc["mahalanobis"], "Gaussian mixture (2)": sc["gmm2"]}, gmm


TRAY_NAMES = {"euclidean": "Euclidean distance", "mahalanobis": "Mahalanobis (1 Gaussian)", "gmm2": "Gaussian mixture (2), -log likelihood", "isolation_forest": "isolation forest"}


def step17():
    return {TRAY_NAMES[k]: {**v, "threshold": v["threshold_from_val"], "val_best_f1": v["val_f1_at_threshold"], "test_tp": v["caught"], "test_fp": v["false_alarm"], "test_fn": v["missed"],
                            "test_precision": v["precision"], "test_recall": v["recall"], "test_f1": v["f1"], "test_accuracy": v["accuracy"]}
            for k, v in res("17_tray_anomaly.json")["methods"].items()}


def t26_metrics():
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
    Xn, (Xv, yv), (img, Xt, yt, kinds, xy), scorers, _ = tray_scores()
    j = {"methods": step17()}
    fig, ax = plt.subplots(1, 4, figsize=(23, 5.2))
    for name, fn in scorers.items():
        s = fn(Xt)
        fpr, tpr, _ = roc_curve(yt, s); p, r, _ = precision_recall_curve(yt, s)
        ax[0].plot(fpr, tpr, label=f"{name}: AUROC {roc_auc_score(yt, s):.3f}"); ax[1].plot(r, p, label=f"{name}: AP {average_precision_score(yt, s):.3f}")
        num("t26", f"ถาด test · {name}: AUROC {roc_auc_score(yt, s):.3f} · AP {average_precision_score(yt, s):.3f}")
    ax[0].plot([0, 1], [0, 1], "k:"); ax[0].set_xlabel("false positive rate"); ax[0].set_ylabel("true positive rate (recall)"); ax[0].legend(fontsize=8); ax[0].set_title("ROC on tray_test (12 off-colour of 192)")
    ax[1].axhline(yt.mean(), color="k", ls=":"); ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision"); ax[1].legend(fontsize=8); ax[1].set_title("precision-recall on the same scores")
    s = scorers["Gaussian mixture (2)"](Xt)
    ths = np.sort(s)
    acc = [((s >= t) == yt).mean() for t in ths]
    f1 = [2 * ((s >= t) & (yt == 1)).sum() / max((s >= t).sum() + yt.sum(), 1) for t in ths]
    ax[2].plot(ths, acc, label="accuracy"); ax[2].plot(ths, f1, label="F1 of the off-colour class")
    ax[2].axhline(1 - yt.mean(), color="k", ls=":", label=f"accuracy of 'all normal' = {1 - yt.mean():.3f}")
    ax[2].set_xscale("log"); ax[2].set_xlabel("threshold on the mixture score"); ax[2].legend(fontsize=8); ax[2].set_title("accuracy barely moves, F1 does")
    jp = res("16_plate_channels.json")["axes"]
    keys = sorted(jp, key=lambda k: -jp[k]["auc"]); pos = np.arange(len(keys))
    ax[3].bar(pos - 0.2, [jp[k]["auc"] for k in keys], 0.4, label="AUC"); ax[3].bar(pos + 0.2, [jp[k]["f1"] for k in keys], 0.4, label="F1 after Otsu threshold")
    ax[3].axhline(0.5, color="k", ls=":"); ax[3].set_xticks(pos); ax[3].set_xticklabels(keys, rotation=60); ax[3].legend(fontsize=8); ax[3].set_title("step 16: separability of each colour axis on plate.png")
    num("t26", f"ทายว่าปกติทุกเม็ด: accuracy {1 - yt.mean():.4f} · recall 0 · F1 0")
    for k, v in j["methods"].items():
        num("t26", f"ขั้นที่ 17 {k}: AP {v['test_average_precision']} · AUROC {v['test_auroc']} · TP {v['test_tp']} FP {v['test_fp']} FN {v['test_fn']} · P {v['test_precision']} R {v['test_recall']} F1 {v['test_f1']} · accuracy {v['test_accuracy']}")
    num("t26", "ขั้นที่ 16 AUC: " + " · ".join(f"{k} {jp[k]['auc']}" for k in keys))
    save("t26_metrics.png")


def t27_anomaly():
    Xn, (Xv, yv), (img, Xt, yt, kinds, xy), scorers, gmm = tray_scores()
    j = step17()
    fig, ax = plt.subplots(1, 4, figsize=(24, 5.6))
    ax[0].imshow(rgb(img)); ax[0].axis("off"); ax[0].set_title("tray_test.png: 192 items, 12 off-colour")
    aa, bb = np.meshgrid(np.linspace(-45, 22, 220), np.linspace(0, 55, 220))
    grid = np.c_[np.full(aa.size, Xn[:, 0].mean()), aa.ravel(), bb.ravel()]
    for a, (name, key) in zip(ax[1:3], [("Mahalanobis (1 Gaussian)", "Mahalanobis (1 Gaussian)"), ("Gaussian mixture (2)", "Gaussian mixture (2), -log likelihood")]):
        z = scorers[name](grid).reshape(aa.shape)
        a.contourf(aa, bb, z, levels=np.quantile(z, np.linspace(0, 1, 12)), cmap="Blues", alpha=0.6)
        a.contour(aa, bb, z, levels=[j[key]["threshold"]], colors="k", linewidths=2)
        a.scatter(Xn[:, 1], Xn[:, 2], s=10, c="0.4", label="normal items (training tray)")
        kinds_arr = np.array(kinds)
        for kind, mk, c in [("between", "X", "red"), ("yellowish", "^", "orange"), ("bluish", "v", "blue"), ("brown", "s", "saddlebrown")]:
            a.scatter(Xt[kinds_arr == kind, 1], Xt[kinds_arr == kind, 2], s=70, marker=mk, c=c, edgecolors="k", label=f"test: {kind}")
        a.set_xlabel("a*"); a.set_ylabel("b*"); a.legend(fontsize=7)
        a.set_title(f"{name}: black line = threshold chosen on tray_val\ncaught {j[key]['test_tp']}/12, false alarms {j[key]['test_fp']}, AP {j[key]['test_average_precision']:.3f}", fontsize=10)
    names = list(j)
    ax[3].barh(range(len(names)), [j[n]["test_average_precision"] for n in names], color=["C7", "C1", "C0", "C2"])
    for i, n in enumerate(names):
        ax[3].text(j[n]["test_average_precision"] + 0.01, i, f"AP {j[n]['test_average_precision']:.3f} | F1 {j[n]['test_f1']:.3f}", va="center")
    ax[3].set_yticks(range(len(names))); ax[3].set_yticklabels([n.split(",")[0] for n in names]); ax[3].invert_yaxis(); ax[3].set_xlim(0, 1.45); ax[3].set_title("step 17: average precision on tray_test")
    num("t27", f"สีปกติ 2 เฉด (ค่ากลางของ GMM: L*, a*, b*) {gmm.means_.round(1).tolist()} · น้ำหนัก {gmm.weights_.round(2).tolist()}")
    for n in names:
        num("t27", f"{n}: val AP {j[n]['val_average_precision']} F1 สูงสุด {j[n]['val_best_f1']} · test AP {j[n]['test_average_precision']} · จับได้ {j[n]['test_tp']} เตือนผิด {j[n]['test_fp']} พลาด {j[n]['missed_kinds']} · F1 {j[n]['test_f1']}")
    between = Xt[np.array(kinds) == "between"]
    num("t27", f"เม็ดชนิด between 4 เม็ด: ระยะ Mahalanobis {np.round(scorers['Mahalanobis (1 Gaussian)'](between), 2).tolist()} (เกณฑ์ {j['Mahalanobis (1 Gaussian)']['threshold']}) · "
               f"คะแนน mixture {np.round(scorers['Gaussian mixture (2)'](between), 1).tolist()} (เกณฑ์ {j['Gaussian mixture (2), -log likelihood']['threshold']})")
    save("t27_anomaly.png")


ALL = [t1_array, t2_uint8, t3_color, t4_hsv, t5_lab, t6_hist, t7_mask, t8_morph, t9_watershed, t10_alpha, t11_ml, t12_kmeans, t13_gmm,
       t14_classifiers, t15_circular, t16_light, t17_gp, t18_calibration, t19_limits,
       t20_logchroma, t21_trees, t22_synth, t23_curves, t24_pca_lda, t25_conformal, t26_metrics, t27_anomaly]

if __name__ == "__main__":
    want = set(sys.argv[1:])
    for f in ALL:
        if not want or f.__name__.split("_")[0] in want:
            f()
