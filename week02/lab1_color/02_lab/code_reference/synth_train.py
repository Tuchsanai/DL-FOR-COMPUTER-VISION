"""ขั้นที่ 11: ฝึกตัวจำแนกสีรายพิกเซลด้วยภาพสังเคราะห์ (data/synth) แล้วทดสอบกับภาพจริงที่โมเดลไม่เคยเห็น

รัน (จากโฟลเดอร์ week02/lab1_color/02_lab ใน container):
    python code/synth_train.py
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from count_balls_dt import PANEL_ROWS, TRUTH, find_peaks       # หายอดของ distance transform แบบขั้นที่ 4

# ---------- 1) ค่าที่กำหนด ----------
LAB_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = LAB_DIR.parents[2]
SYNTH_DIR = LAB_DIR / "data" / "synth"
RESULT_DIR = LAB_DIR / "results"
REAL_DIRS = [REPO_DIR / "images", LAB_DIR / "data", LAB_DIR / "challenge"]

SEED = 0
TRAIN_SCENES = list(range(0, 32))
VAL_SCENES = list(range(32, 40))          # กันไว้ทั้งฉาก
PIXELS_PER_SCENE = 8000
TRAIN_SEED, VAL_SEED = 0, 1
IGNORE_LABEL = 255                        # ขอบของลูก ไม่ใช้
CLASS_NAMES = ["background", "red", "yellow", "green", "cyan", "blue", "purple"]      # ป้าย 0-6
BALL_CLASSES = {1: "red", 2: "yellow", 3: "green", 4: "cyan", 5: "blue", 6: "purple"}
CLASS_BGR = np.array([[40, 40, 40], [0, 0, 230], [0, 220, 255], [0, 190, 0], [255, 220, 0],
                      [255, 60, 0], [220, 0, 200]], np.uint8)

BLUR = 5
WHITE_WINDOW = 121                        # หน้าต่างของค่าสูงสุดที่ใช้เป็นค่าขาวเฉพาะบริเวณ
WHITE_SIGMA = 30
LOCAL_WINDOW = 15
PROBA_WINDOW = 9                          # เกลี่ยความน่าจะเป็นของแต่ละคลาส
COUNT_WINDOW = 61
EPS = 1.0 / 255.0

FEATURE_NAMES = ["raw_logBG", "raw_logRG", "raw_cosH", "raw_sinH", "raw_S", "raw_V",
                 "norm_logBG", "norm_logRG", "norm_cosH", "norm_sinH", "norm_S", "norm_V",
                 "local_logBG", "local_logRG", "local_V"]
FEATURE_GROUPS = {"raw": list(range(0, 6)), "norm": list(range(6, 12)), "local": list(range(12, 15))}
REAL_IMAGES = ["game0.jpg", "game0_dim.jpg", "game0_warm.jpg", "game0_shadow.jpg", "game0_spot.jpg",
               "game0_twolights.jpg"]


# ---------- 2) feature รายพิกเซล 15 ค่า ----------
def six_features(img01):
    """log(B/G), log(R/G), cos H, sin H, S, V ของภาพ BGR float32 ค่า 0-1"""
    b, g, r = img01[:, :, 0], img01[:, :, 1], img01[:, :, 2]
    hsv = cv2.cvtColor(img01, cv2.COLOR_BGR2HSV)            # ภาพ float: H 0-360 องศา, S 0-1, V 0-1
    hue = np.deg2rad(hsv[:, :, 0])
    return [np.log((b + EPS) / (g + EPS)), np.log((r + EPS) / (g + EPS)),
            np.cos(hue), np.sin(hue), hsv[:, :, 1], hsv[:, :, 2]]


def local_white(img01):
    """ค่าขาวเฉพาะบริเวณของแต่ละช่องสี: ค่าสูงสุดในหน้าต่าง 121x121 แล้วเบลอ Gaussian sigma 30"""
    local_max = cv2.dilate(img01, np.ones((WHITE_WINDOW, WHITE_WINDOW), np.uint8))
    return cv2.GaussianBlur(local_max, (0, 0), WHITE_SIGMA)


def compute_features(bgr):
    """คืนอาร์เรย์ (สูง, กว้าง, 15) float32 เรียงตาม FEATURE_NAMES"""
    img01 = cv2.GaussianBlur(bgr, (BLUR, BLUR), 0).astype(np.float32) / 255.0
    raw = six_features(img01)
    normalized = np.clip(img01 / np.maximum(local_white(img01), EPS), 0.0, 1.0).astype(np.float32)
    norm = six_features(normalized)
    local = [cv2.blur(norm[i], (LOCAL_WINDOW, LOCAL_WINDOW)) for i in (0, 1, 5)]     # log(B/G), log(R/G), V
    return np.dstack(raw + norm + local).astype(np.float32)


# ---------- 3) ข้อมูลจากภาพสังเคราะห์ ----------
def load_scene(scene_id, variant="full"):
    """variant = ชุดของแสง: full (ค่าเดิม), bright หรือ plain · ป้ายใช้ร่วมกันทุกชุด"""
    img = cv2.imread(str(SYNTH_DIR / f"scene_{scene_id:02d}_{variant}.jpg"), cv2.IMREAD_COLOR)
    label = cv2.imread(str(SYNTH_DIR / f"scene_{scene_id:02d}_label.png"), cv2.IMREAD_UNCHANGED)
    if img is None or label is None:
        raise FileNotFoundError(f"อ่านฉาก {scene_id:02d} ใน {SYNTH_DIR} ไม่ได้")
    if label.ndim == 3:
        label = label[:, :, 0]
    return img, label


def sample_scenes(scene_ids, seed, n_per_scene=PIXELS_PER_SCENE, variant="full"):
    """สุ่ม n_per_scene พิกเซลต่อฉาก (ไม่เอาป้าย 255) คืน X (n, 15), y, หมายเลขฉากของแต่ละพิกเซล"""
    rng = np.random.default_rng(seed)
    xs, ys, groups = [], [], []
    for scene_id in scene_ids:
        img, label = load_scene(scene_id, variant)
        feats = compute_features(img)
        rows, cols = np.nonzero(label != IGNORE_LABEL)
        pick = rng.choice(len(rows), size=min(n_per_scene, len(rows)), replace=False)
        xs.append(feats[rows[pick], cols[pick]])
        ys.append(label[rows[pick], cols[pick]])
        groups.append(np.full(len(pick), scene_id))
    return np.concatenate(xs), np.concatenate(ys).astype(int), np.concatenate(groups)


# ---------- 4) โมเดล ----------
def make_models():
    return {
        "extra_trees": ExtraTreesClassifier(n_estimators=100, min_samples_leaf=5, random_state=SEED, n_jobs=4),
        "hist_gb": HistGradientBoostingClassifier(max_iter=150, random_state=SEED),
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED)),
    }


def fit_and_validate(model, x_train, y_train, x_val, y_val):
    """ฝึกโมเดล คืน (เวลาฝึก, accuracy, macro-F1 ของฉากที่กันไว้)"""
    t_start = time.time()
    model.fit(x_train, y_train)
    seconds = time.time() - t_start
    pred = model.predict(x_val)
    return seconds, float(accuracy_score(y_val, pred)), float(f1_score(y_val, pred, average="macro"))


# ---------- 5) ใช้กับภาพจริง ----------
def find_real_image(name):
    for folder in REAL_DIRS:
        if (folder / name).is_file():
            return folder / name
    raise FileNotFoundError(f"หาภาพจริงไม่เจอ: {name}")


def load_real_panels(names=REAL_IMAGES):
    """คืน {ชื่อภาพ: (แผงลูกบอล 800 แถวบน, feature ของแผง)}"""
    panels = {}
    for name in names:
        img = cv2.imread(str(find_real_image(name)), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"อ่านภาพไม่ได้: {name}")
        panel = img[:PANEL_ROWS]
        panels[name] = (panel, compute_features(panel))
    return panels


def predict_class_map(model, feats, columns=None):
    """ทำนายความน่าจะเป็นรายพิกเซล เกลี่ยด้วยหน้าต่าง 9x9 แล้วเลือกคลาส (columns = feature ที่โมเดลใช้)"""
    h, w = feats.shape[:2]
    x = feats.reshape(-1, feats.shape[2])
    if columns is not None:
        x = x[:, columns]
    proba = model.predict_proba(x).astype(np.float32).reshape(h, w, -1)
    smooth = np.dstack([cv2.blur(proba[:, :, k], (PROBA_WINDOW, PROBA_WINDOW)) for k in range(proba.shape[2])])
    return np.asarray(model.classes_)[smooth.argmax(axis=2)].astype(np.uint8)


def count_class_map(class_map):
    """นับลูกบอลของแต่ละสีด้วยยอดของ distance transform คืน (จำนวนรายสี, ตำแหน่งยอดรายสี)"""
    counts, peaks_by_color = {}, {}
    for cls, name in BALL_CLASSES.items():
        mask = (class_map == cls).astype(np.uint8) * 255
        _, _, peaks = find_peaks(mask, COUNT_WINDOW)
        counts[name] = len(peaks)
        peaks_by_color[name] = [(x, y) for x, y, _, _ in peaks]
    return counts, peaks_by_color


def summarize(counts):
    return {"counts": counts, "total": int(sum(counts.values())),
            "abs_error": int(sum(abs(counts[k] - TRUTH[k]) for k in TRUTH)),
            "all_correct": bool(all(counts[k] == TRUTH[k] for k in TRUTH))}


def evaluate_real(model, panels, columns=None, keep_maps=False):
    """ใช้โมเดลกับภาพจริงทุกภาพ คืน {ชื่อภาพ: สรุปจำนวน} (และแผนที่คลาส + ยอด ถ้า keep_maps)"""
    results, maps = {}, {}
    for name, (_, feats) in panels.items():
        class_map = predict_class_map(model, feats, columns)
        counts, peaks = count_class_map(class_map)
        results[name] = summarize(counts)
        if keep_maps:
            maps[name] = (class_map, peaks)
    return (results, maps) if keep_maps else results


def draw_pair(panel, class_map, peaks, caption, scale=0.5):
    """ภาพจริงคู่กับแผนที่คลาสที่มีจุดที่นับได้"""
    vis = CLASS_BGR[class_map]
    for name, pts in peaks.items():
        for x, y in pts:
            cv2.circle(vis, (x, y), 9, (255, 255, 255), -1)
            cv2.circle(vis, (x, y), 9, (0, 0, 0), 2)
    pair = cv2.resize(np.hstack([panel, vis]), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    banner = np.zeros((30, pair.shape[1], 3), np.uint8)
    cv2.putText(banner, caption, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([banner, pair])


def main():
    t0 = time.time()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # ----- ข้อมูลฝึกและข้อมูลตรวจ -----
    x_train, y_train, _ = sample_scenes(TRAIN_SCENES, TRAIN_SEED)
    x_val, y_val, _ = sample_scenes(VAL_SCENES, VAL_SEED)
    data_seconds = time.time() - t0
    print(f"ข้อมูลฝึก {x_train.shape} จากฉาก {TRAIN_SCENES[0]}-{TRAIN_SCENES[-1]} · "
          f"ข้อมูลตรวจ {x_val.shape} จากฉาก {VAL_SCENES[0]}-{VAL_SCENES[-1]} · เตรียม {data_seconds:.1f} วินาที")
    print("  จำนวนพิกเซลฝึกต่อคลาส: " + " · ".join(f"{CLASS_NAMES[c]} {int((y_train == c).sum())}"
                                                  for c in np.unique(y_train)))

    panels = load_real_panels()
    names = list(TRUTH)
    summary, all_maps = {}, {}
    for model_name, model in make_models().items():
        fit_seconds, acc, f1 = fit_and_validate(model, x_train, y_train, x_val, y_val)
        t_real = time.time()
        real, maps = evaluate_real(model, panels, keep_maps=True)
        real_seconds = time.time() - t_real
        all_maps[model_name] = maps
        summary[model_name] = {
            "fit_seconds": round(fit_seconds, 2), "val_accuracy": round(acc, 4), "val_macro_f1": round(f1, 4),
            "real_seconds": round(real_seconds, 2), "real": real,
            "real_images_all_correct": int(sum(r["all_correct"] for r in real.values())),
            "real_abs_error_total": int(sum(r["abs_error"] for r in real.values())),
        }
        print(f"\n{model_name}: ฝึก {fit_seconds:.1f} วินาที · ฉากที่กันไว้ accuracy {acc:.4f} · macro-F1 {f1:.4f} · "
              f"ทำนายภาพจริง 6 ภาพ {real_seconds:.1f} วินาที")
        print(f"  {'ภาพ':<22}" + "".join(f"{n:>8}" for n in names) + f"{'รวม':>7}{'ผิดรวม':>8}")
        print(f"  {'เฉลย':<22}" + "".join(f"{TRUTH[n]:>8}" for n in names) + f"{sum(TRUTH.values()):>7}")
        for image_name, res in real.items():
            print(f"  {image_name:<22}" + "".join(f"{res['counts'][n]:>8}" for n in names)
                  + f"{res['total']:>7}{res['abs_error']:>8}")

    # ----- ภาพผลของโมเดลที่ผิดรวมบนภาพจริงน้อยที่สุด (เท่ากันให้ดู macro-F1) -----
    best = min(summary, key=lambda k: (summary[k]["real_abs_error_total"], -summary[k]["val_macro_f1"]))
    print(f"\nโมเดลที่ใช้วาดภาพ: {best} (ผิดรวมบนภาพจริง {summary[best]['real_abs_error_total']} · "
          f"ถูกทุกสี {summary[best]['real_images_all_correct']} จาก {len(panels)} ภาพ)")
    pairs = []
    for image_name, (panel, _) in panels.items():
        class_map, peaks = all_maps[best][image_name]
        res = summary[best]["real"][image_name]
        pairs.append(draw_pair(panel, class_map, peaks,
                               f"{image_name} | {best} | count {res['total']} / 150 | abs err {res['abs_error']}"))
    rows = [np.hstack(pairs[i:i + 2]) for i in range(0, len(pairs), 2)]
    out_img = RESULT_DIR / "11_synth_real.jpg"
    cv2.imwrite(str(out_img), np.vstack(rows))

    out_json = RESULT_DIR / "11_synth_real.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "train_scenes": TRAIN_SCENES, "val_scenes": VAL_SCENES, "pixels_per_scene": PIXELS_PER_SCENE,
            "n_train": int(len(y_train)), "n_val": int(len(y_val)), "feature_names": FEATURE_NAMES,
            "real_images": REAL_IMAGES, "truth_counts": TRUTH, "truth_total": int(sum(TRUTH.values())),
            "models": summary, "model_drawn": best, "elapsed_seconds": round(time.time() - t0, 1),
        }, f, ensure_ascii=False, indent=2)
    print(f"บันทึก {out_img}\nบันทึก {out_json}\nใช้เวลา {time.time() - t0:.1f} วินาที")


if __name__ == "__main__":
    main()
