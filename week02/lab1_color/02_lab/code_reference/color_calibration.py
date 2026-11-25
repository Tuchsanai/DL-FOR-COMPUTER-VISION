"""ขั้นที่ 10: ปรับเทียบสีของ data/game0_chart.png จากแผ่นสีอ้างอิง 24 ช่องด้วย regression 4 แบบ

รัน (จากโฟลเดอร์ week02/lab1_color/02_lab ใน container):
    python code/color_calibration.py
"""
import json
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, DotProduct, WhiteKernel
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

# ใช้ช่วง HSV ตายตัว เฉลย และวิธีหายอดของขั้นที่ 4
from count_balls_dt import COLORS, PANEL_ROWS, TRUTH, color_mask, find_peaks

# ---------- 1) ค่าที่กำหนด ----------
LAB_DIR = Path(__file__).resolve().parents[1]
IMAGE_PATH = LAB_DIR / "data" / "game0_chart.png"
CHART_PATH = LAB_DIR / "data" / "chart.json"
RESULT_DIR = LAB_DIR / "results"

SEED = 0
MARGIN = 8                              # เว้นขอบช่อง 8 พิกเซล
TEST_IDS = [3, 7, 11, 15, 19, 23]       # ช่องของชุดทดสอบ
COUNT_WINDOW = 61
CHUNK = 200_000                         # ทำนายทั้งภาพทีละก้อน กันหน่วยความจำไม่พอ
MODEL_LABELS = {"linear3x3": "linear 3x3", "poly2": "polynomial deg 2", "poly3": "polynomial deg 3",
                "gp": "Gaussian process"}


# ---------- 2) อ่านแผ่นสี ----------
def read_patches(img, chart):
    """คืน (หมายเลขช่อง, สีที่กล้องเห็น BGR 0-1, สีจริง BGR 0-1)"""
    ids, seen, true = [], [], []
    for p in chart["patches"]:
        r, c, s = int(p["row"]), int(p["col"]), int(p["size"])       # (row, col) = มุมบนซ้ายของช่อง
        inner = img[r + MARGIN:r + s - MARGIN, c + MARGIN:c + s - MARGIN]
        if inner.size == 0:
            raise ValueError(f"ช่อง {p['id']} อยู่นอกภาพหรือเล็กเกินไป")
        ids.append(int(p["id"]))
        seen.append(inner.reshape(-1, 3).mean(axis=0) / 255.0)
        true.append(np.array(p["bgr"], dtype=np.float64) / 255.0)
    return np.array(ids), np.array(seen), np.array(true)


# ---------- 3) แบบจำลอง 4 แบบ ----------
def make_models():
    gp_kernel = (ConstantKernel(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
                 + DotProduct(sigma_0=1.0) + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-8, 1e-1)))
    return {
        "linear3x3": LinearRegression(fit_intercept=False),                              # สีจริง = M (3x3) x สีที่เห็น
        "poly2": make_pipeline(PolynomialFeatures(degree=2), LinearRegression()),       # 10 พจน์ต่อช่องสี
        "poly3": make_pipeline(PolynomialFeatures(degree=3), LinearRegression()),       # 20 พจน์ต่อช่องสี
        "gp": GaussianProcessRegressor(kernel=gp_kernel, normalize_y=True, n_restarts_optimizer=3,
                                       random_state=SEED),
    }


def predict_clipped(model, x):
    return np.clip(model.predict(x), 0.0, 1.0)


# ---------- 4) ΔE แบบ CIEDE2000 ----------
def delta_e(bgr_a, bgr_b):
    """ΔE00 ระหว่างสี 2 ชุด (BGR 0-1, มองเป็น sRGB)"""
    lab_a = rgb2lab(np.clip(bgr_a, 0, 1)[:, ::-1].reshape(-1, 1, 3))
    lab_b = rgb2lab(np.clip(bgr_b, 0, 1)[:, ::-1].reshape(-1, 1, 3))
    return deltaE_ciede2000(lab_a, lab_b).ravel()


def de_summary(pred, true, is_test):
    de = delta_e(pred, true)
    return {"train_mean": round(float(de[~is_test].mean()), 3), "test_mean": round(float(de[is_test].mean()), 3),
            "test_max": round(float(de[is_test].max()), 3), "per_patch": [round(float(v), 2) for v in de]}


# ---------- 5) แก้สีทั้งภาพ และนับลูกบอล ----------
def correct_image(model, img):
    flat = img.reshape(-1, 3).astype(np.float64) / 255.0
    out = np.empty_like(flat)
    for start in range(0, len(flat), CHUNK):
        out[start:start + CHUNK] = predict_clipped(model, flat[start:start + CHUNK])
    return np.round(out * 255.0).astype(np.uint8).reshape(img.shape)


def count_balls(img):
    """นับลูกบอลใน 800 แถวบนแบบขั้นที่ 4: ช่วง HSV ตายตัว + ยอดของ distance transform"""
    hsv = cv2.cvtColor(img[:PANEL_ROWS], cv2.COLOR_BGR2HSV)
    counts = {}
    for name, cfg in COLORS.items():
        _, _, peaks = find_peaks(color_mask(hsv, cfg["h"]), COUNT_WINDOW)
        counts[name] = len(peaks)
    return {"counts": counts, "total": int(sum(counts.values())),
            "abs_error": int(sum(abs(counts[k] - TRUTH[k]) for k in TRUTH)),
            "all_correct": bool(all(counts[k] == TRUTH[k] for k in TRUTH))}


def labelled(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 44), (0, 0, 0), -1)
    cv2.putText(out, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main():
    t0 = time.time()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(IMAGE_PATH), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"อ่านภาพไม่ได้: {IMAGE_PATH}")
    with open(CHART_PATH, encoding="utf-8") as f:
        chart = json.load(f)
    ids, seen, true = read_patches(img, chart)
    is_test = np.isin(ids, TEST_IDS)
    print(f"ภาพ {IMAGE_PATH.name}: ขนาด {img.shape} · แผ่นสี {len(ids)} ช่อง "
          f"(ฝึก {int((~is_test).sum())} · ทดสอบ {int(is_test.sum())}: {sorted(ids[is_test].tolist())})")

    # ----- ก่อนแก้ -----
    results = {"before": {"delta_e": de_summary(seen, true, is_test), "counting": count_balls(img)}}
    corrected = {}

    # ----- ฝึก วัด ΔE แก้ทั้งภาพ และนับ -----
    for name, model in make_models().items():
        t_fit = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(seen[~is_test], true[~is_test])
        fit_seconds = time.time() - t_fit
        t_img = time.time()
        corrected[name] = correct_image(model, img)
        results[name] = {"delta_e": de_summary(predict_clipped(model, seen), true, is_test),
                         "counting": count_balls(corrected[name]),
                         "fit_seconds": round(fit_seconds, 2), "image_seconds": round(time.time() - t_img, 2)}
        if name == "linear3x3":
            results[name]["matrix_bgr"] = np.round(model.coef_, 4).tolist()
        if name == "gp":
            results[name]["kernel"] = str(model.kernel_)

    names = list(TRUTH)
    print("\nΔE (CIEDE2000) ของแผ่นสี และจำนวนลูกบอลที่นับได้")
    print(f"  {'แบบ':<12}{'ฝึกเฉลี่ย':>10}{'ทดสอบเฉลี่ย':>12}{'ทดสอบสูงสุด':>12}  "
          + "".join(f"{n:>8}" for n in names) + f"{'รวม':>7}{'ผิดรวม':>8}")
    print(f"  {'เฉลย':<12}{'':>34}  " + "".join(f"{TRUTH[n]:>8}" for n in names) + f"{sum(TRUTH.values()):>7}")
    for key, res in results.items():
        d, c = res["delta_e"], res["counting"]
        print(f"  {key:<12}{d['train_mean']:>10.2f}{d['test_mean']:>12.2f}{d['test_max']:>12.2f}  "
              + "".join(f"{c['counts'][n]:>8}" for n in names) + f"{c['total']:>7}{c['abs_error']:>8}")
    if "kernel" in results["gp"]:
        print(f"  kernel ของ Gaussian process หลังฝึก: {results['gp']['kernel']}")

    # ----- เลือกแบบที่นับถูกและ ΔE ของชุดทดสอบต่ำที่สุด -----
    model_names = [k for k in results if k != "before"]
    correct = [k for k in model_names if results[k]["counting"]["all_correct"]]
    if correct:
        best = min(correct, key=lambda k: results[k]["delta_e"]["test_mean"])
        best_note = "นับถูกทุกสี และ ΔE ของชุดทดสอบต่ำที่สุดในกลุ่มที่นับถูก"
    else:                                   # ไม่มีแบบไหนนับถูกทุกสี: เลือกแบบที่ผิดน้อยที่สุด แล้วค่อยดู ΔE
        best = min(model_names, key=lambda k: (results[k]["counting"]["abs_error"], results[k]["delta_e"]["test_mean"]))
        best_note = "ไม่มีแบบไหนนับถูกทุกสี จึงเลือกแบบที่ผลรวมค่าผิดน้อยที่สุด"
    print(f"\nแบบที่เลือก: {best} ({best_note})")

    # ----- ภาพเทียบ 3 ช่อง -----
    def caption(key):
        d, c = results[key]["delta_e"], results[key]["counting"]
        return f"dE00 test {d['test_mean']:.2f} | count {c['total']} (abs err {c['abs_error']})"

    before = img.copy()
    for p in chart["patches"]:                                     # กรอบของส่วนที่ใช้เฉลี่ยสี: เหลือง = ทดสอบ, ขาว = ฝึก
        r, c, s = int(p["row"]), int(p["col"]), int(p["size"])
        color = (0, 255, 255) if int(p["id"]) in TEST_IDS else (255, 255, 255)
        cv2.rectangle(before, (c + MARGIN, r + MARGIN), (c + s - MARGIN - 1, r + s - MARGIN - 1), color, 1)
    panels = [labelled(before, f"before | {caption('before')}"),
              labelled(corrected["linear3x3"], f"linear 3x3 | {caption('linear3x3')}"),
              labelled(corrected[best], f"best: {MODEL_LABELS[best]} | {caption(best)}")]
    out_img = RESULT_DIR / "10_calibration.jpg"
    cv2.imwrite(str(out_img), np.hstack(panels))

    out_json = RESULT_DIR / "10_calibration.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "image": "data/game0_chart.png", "chart": "data/chart.json", "margin": MARGIN,
            "train_ids": ids[~is_test].tolist(), "test_ids": ids[is_test].tolist(),
            "seen_bgr": np.round(seen * 255, 1).tolist(), "true_bgr": np.round(true * 255, 1).tolist(),
            "truth_counts": TRUTH, "truth_total": int(sum(TRUTH.values())), "count_window": COUNT_WINDOW,
            "results": results, "best": best, "best_note": best_note,
            "elapsed_seconds": round(time.time() - t0, 2),
        }, f, ensure_ascii=False, indent=2)
    print(f"บันทึก {out_img}\nบันทึก {out_json}\nใช้เวลา {time.time() - t0:.1f} วินาที")


if __name__ == "__main__":
    main()
