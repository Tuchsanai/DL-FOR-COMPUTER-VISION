"""ขั้นที่ 15: split conformal prediction — ให้ตัวจำแนกสีตอบเป็นเซตของคลาสที่ครอบคลุมคำตอบจริงตามระดับที่กำหนด

รัน (จากโฟลเดอร์ week02/lab1_color/02_lab ใน container):
    python code/conformal_sets.py
"""
import json
import math
import time
from collections import Counter
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import synth_train as st                                   # feature, ตัวโหลดข้อมูล, โมเดล ของขั้นที่ 11
from count_balls_dt import COLORS, PANEL_ROWS, color_mask, find_peaks   # ช่วง Hue และตัวหายอดของขั้นที่ 4

# ---------- 1) ค่าที่กำหนด ----------
RESULT_DIR = Path(__file__).resolve().parents[1] / "results"
TRAIN_SCENES = list(range(0, 24))
CAL_SCENES = list(range(24, 32))
TEST_SCENES = list(range(32, 40))
TRAIN_SEED, CAL_SEED, TEST_SEED = 0, 1, 2
ALPHAS = [0.20, 0.10, 0.05, 0.02, 0.01]
N_CLASSES = len(st.CLASS_NAMES)                            # 7 = พื้นหลัง + 6 สี
MODEL_COLUMNS = {"raw": st.FEATURE_GROUPS["raw"], "all": list(range(len(st.FEATURE_NAMES)))}
BALL_IMAGE, BALL_MODEL, BALL_ALPHA = "game0_warm.jpg", "raw", 0.05
BALL_RADIUS = 20
COLOR_NAMES = list(COLORS)                                 # red ... purple = คลาส 1-6 (ลำดับเดียวกับ st.BALL_CLASSES)


# ---------- 2) ความน่าจะเป็นรายพิกเซลที่เกลี่ยแล้ว ----------
def proba_map(model, feats, columns):
    """ความน่าจะเป็นของทั้งภาพ (สูง, กว้าง, 7) เกลี่ยด้วยหน้าต่าง 9x9 · คอลัมน์ k = คลาส k"""
    h, w = feats.shape[:2]
    raw = model.predict_proba(feats.reshape(-1, feats.shape[2])[:, columns]).astype(np.float32)
    full = np.zeros((h * w, N_CLASSES), np.float32)
    full[:, np.asarray(model.classes_, int)] = raw          # เผื่อโมเดลไม่เคยเห็นบางคลาส
    full = full.reshape(h, w, N_CLASSES)
    return np.dstack([cv2.blur(full[:, :, k], (st.PROBA_WINDOW, st.PROBA_WINDOW)) for k in range(N_CLASSES)])


def scene_probabilities(models, scene_ids, seed):
    """สุ่ม 8,000 พิกเซลต่อฉาก (ตำแหน่งเดียวกันทุกโมเดล) คืน ({โมเดล: ความน่าจะเป็น (n, 7)}, ป้ายจริง)"""
    rng = np.random.default_rng(seed)
    probs, labels = {name: [] for name in models}, []
    for scene_id in scene_ids:
        img, label = st.load_scene(scene_id, "full")
        feats = st.compute_features(img)
        rows, cols = np.nonzero(label != st.IGNORE_LABEL)
        pick = rng.choice(len(rows), size=min(st.PIXELS_PER_SCENE, len(rows)), replace=False)
        labels.append(label[rows[pick], cols[pick]].astype(int))
        for name, model in models.items():
            probs[name].append(proba_map(model, feats, MODEL_COLUMNS[name])[rows[pick], cols[pick]])
    return {name: np.concatenate(v) for name, v in probs.items()}, np.concatenate(labels)


# ---------- 3) split conformal ----------
def conformal_quantile(cal_scores, alpha):
    """q = quantile ลำดับ ceil((n+1)(1-alpha))/n ของคะแนนบนชุด calibration"""
    n = len(cal_scores)
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(cal_scores, level, method="higher"))


def set_metrics(proba, y_true, q):
    """proba (n, 7), y_true (n,) -> coverage, ขนาดเซตเฉลี่ย, สัดส่วนเซตว่าง, สัดส่วนเซตที่มีมากกว่า 1 คลาส"""
    member = proba >= (1.0 - q)                              # เซตคำตอบ = ทุกคลาสที่ความน่าจะเป็นไม่ต่ำกว่า 1 - q
    size = member.sum(axis=1)
    return {"coverage": round(float(member[np.arange(len(y_true)), y_true].mean()), 4),
            "mean_set_size": round(float(size.mean()), 4),
            "empty_fraction": round(float((size == 0).mean()), 4),
            "multi_fraction": round(float((size > 1).mean()), 4)}


# ---------- 4) สีจริงและจุดกลางของลูกบอลในภาพจริง (จาก game0.jpg เท่านั้น) ----------
def real_truth():
    img = cv2.imread(str(st.find_real_image("game0.jpg")), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError("อ่าน game0.jpg ไม่ได้")
    hsv = cv2.cvtColor(img[:PANEL_ROWS], cv2.COLOR_BGR2HSV)
    label = np.zeros(hsv.shape[:2], np.uint8)
    centers = {}
    for idx, name in enumerate(COLOR_NAMES, start=1):
        mask = color_mask(hsv, COLORS[name]["h"])           # S และ V ไม่ต่ำกว่า 90
        label[mask > 0] = idx
        _, _, peaks = find_peaks(mask, st.COUNT_WINDOW)
        centers[name] = [(x, y) for x, y, _, _ in peaks]
    return label, centers


def ball_sets(member, centers):
    """member (สูง, กว้าง, 7) bool -> เซตของแต่ละลูก: คลาสที่อยู่ในเซตของพิกเซลเกินครึ่งในวงรัศมี 20"""
    h, w = member.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    out = {}
    for name, pts in centers.items():
        balls = []
        for x, y in pts:
            disc = (xx - x) ** 2 + (yy - y) ** 2 <= BALL_RADIUS ** 2
            frac = member[disc].mean(axis=0)                 # สัดส่วนของพิกเซลในวงที่มีแต่ละคลาสอยู่ในเซต
            classes = [st.CLASS_NAMES[k] for k in range(N_CLASSES) if frac[k] > 0.5]
            balls.append({"x": int(x), "y": int(y), "set": classes,
                          "colors_in_set": [c for c in classes if c != "background"],
                          "fractions": [round(float(v), 3) for v in frac]})
        out[name] = balls
    return out


def main():
    t0 = time.time()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # ----- ฝึก 2 โมเดลจากฉาก 0-23 -----
    x_train, y_train, _ = st.sample_scenes(TRAIN_SCENES, TRAIN_SEED)
    models = {}
    for name, columns in MODEL_COLUMNS.items():
        models[name] = st.make_models()["extra_trees"].fit(x_train[:, columns], y_train)
    print(f"ฝึก ExtraTrees 2 โมเดลจาก {len(y_train)} พิกเซล (ฉาก 0-23) · raw {len(MODEL_COLUMNS['raw'])} ค่า · "
          f"all {len(MODEL_COLUMNS['all'])} ค่า · {time.time() - t0:.1f} วินาที")

    # ----- ความน่าจะเป็นของชุด calibration, ชุดทดสอบ และภาพจริง -----
    cal_proba, y_cal = scene_probabilities(models, CAL_SCENES, CAL_SEED)
    test_proba, y_test = scene_probabilities(models, TEST_SCENES, TEST_SEED)
    truth_map, centers = real_truth()
    ball_rows, ball_cols = np.nonzero(truth_map)
    y_real = truth_map[ball_rows, ball_cols].astype(int)
    print(f"calibration {len(y_cal)} พิกเซล · ทดสอบ {len(y_test)} พิกเซล · พิกเซลลูกบอลของภาพจริง {len(y_real)} ต่อภาพ · "
          f"จุดกลางลูก {sum(len(v) for v in centers.values())} ลูก ({ {k: len(v) for k, v in centers.items()} })")
    real_proba = {name: {} for name in models}               # {โมเดล: {ภาพ: ความน่าจะเป็นของพิกเซลลูกบอล}}
    warm_maps = {}
    for image_name, (_, feats) in st.load_real_panels().items():
        for name, model in models.items():
            pm = proba_map(model, feats, MODEL_COLUMNS[name])
            real_proba[name][image_name] = pm[ball_rows, ball_cols]
            if image_name == BALL_IMAGE:
                warm_maps[name] = pm
    print(f"คำนวณความน่าจะเป็นครบ · {time.time() - t0:.1f} วินาที")

    # ----- conformal ที่แต่ละ alpha -----
    results = {}
    for name in models:
        cal_scores = 1.0 - cal_proba[name][np.arange(len(y_cal)), y_cal]      # คะแนน = 1 - ความน่าจะเป็นของคลาสจริง
        real_all = np.concatenate([real_proba[name][n] for n in st.REAL_IMAGES])
        y_real_all = np.tile(y_real, len(st.REAL_IMAGES))
        acc = {"calibration": round(float((cal_proba[name].argmax(axis=1) == y_cal).mean()), 4),
               "test": round(float((test_proba[name].argmax(axis=1) == y_test).mean()), 4),
               "real_pooled": round(float((real_all.argmax(axis=1) == y_real_all).mean()), 4),
               "real_per_image": {n: round(float((real_proba[name][n].argmax(axis=1) == y_real).mean()), 4)
                                  for n in st.REAL_IMAGES}}
        per_alpha = {}
        print(f"\nโมเดล {name}: accuracy ของคำตอบเดี่ยว — ทดสอบ {acc['test']:.4f} · ภาพจริงรวม {acc['real_pooled']:.4f}")
        print(f"  {'alpha':>6}{'1-alpha':>8}{'q':>8}{'เกณฑ์ p':>9} | {'ทดสอบ: cov':>11}{'ขนาด':>7}{'ว่าง':>7}{'>1':>7} | "
              f"{'ภาพจริง: cov':>12}{'ขนาด':>7}{'ว่าง':>7}{'>1':>7}")
        for alpha in ALPHAS:
            q = conformal_quantile(cal_scores, alpha)
            entry = {"q": round(q, 5), "prob_threshold": round(1.0 - q, 5),
                     "test": set_metrics(test_proba[name], y_test, q),
                     "real_pooled": set_metrics(real_all, y_real_all, q),
                     "real_per_image": {n: set_metrics(real_proba[name][n], y_real, q) for n in st.REAL_IMAGES}}
            per_alpha[f"{alpha:.2f}"] = entry
            t, r = entry["test"], entry["real_pooled"]
            print(f"  {alpha:>6.2f}{1 - alpha:>8.2f}{q:>8.4f}{1 - q:>9.4f} | {t['coverage']:>11.4f}{t['mean_set_size']:>7.3f}"
                  f"{t['empty_fraction']:>7.4f}{t['multi_fraction']:>7.4f} | {r['coverage']:>12.4f}{r['mean_set_size']:>7.3f}"
                  f"{r['empty_fraction']:>7.4f}{r['multi_fraction']:>7.4f}")
        key = f"{BALL_ALPHA:.2f}"
        print(f"  coverage รายภาพที่ alpha {BALL_ALPHA}: " + " · ".join(
            f"{n.replace('.jpg', '')} {per_alpha[key]['real_per_image'][n]['coverage']:.4f}" for n in st.REAL_IMAGES))
        results[name] = {"accuracy": acc, "alphas": per_alpha}

    # ----- ลูกบอลของ game0_warm.jpg: โมเดล raw ที่ alpha 0.05 -----
    key = f"{BALL_ALPHA:.2f}"
    members = {name: warm_maps[name] >= (1.0 - results[name]["alphas"][key]["q"]) for name in models}
    balls = ball_sets(members[BALL_MODEL], centers)
    ball_summary = {}
    print(f"\nลูกบอลใน {BALL_IMAGE} · โมเดล {BALL_MODEL} · alpha {BALL_ALPHA} (สีอยู่ในเซตของลูกเมื่ออยู่ในเซตของพิกเซลเกินครึ่ง "
          f"ในวงรัศมี {BALL_RADIUS})")
    for name, items in balls.items():
        multi = [b for b in items if len(b["colors_in_set"]) > 1]
        empty = [b for b in items if len(b["colors_in_set"]) == 0]
        missing = [b for b in items if name not in b["colors_in_set"]]
        combos = Counter(" + ".join(b["colors_in_set"]) for b in multi)
        ball_summary[name] = {"balls": len(items), "multi_color": len(multi), "no_color": len(empty),
                              "true_color_missing": len(missing), "with_background": sum("background" in b["set"] for b in items),
                              "multi_sets": dict(combos)}
        print(f"  {name:<8} {len(items):>3} ลูก · เซตมีมากกว่า 1 สี {len(multi):>3} ลูก · ไม่มีสีเลย {len(empty)} · "
              f"ไม่มีสีจริงในเซต {len(missing)} · เซตที่พบ: {dict(combos)}")

    # ----- ภาพ -----
    fig, axes = plt.subplots(2, 2, figsize=(17, 11))
    target = [1 - a for a in ALPHAS]
    styles = {("raw", "test"): "o--", ("raw", "real_pooled"): "o-", ("all", "test"): "s--", ("all", "real_pooled"): "s-"}
    for (name, part), style in styles.items():
        label = f"{name} model, {'synthetic test scenes' if part == 'test' else '6 real images (ball pixels)'}"
        axes[0, 0].plot(target, [results[name]["alphas"][f"{a:.2f}"][part]["coverage"] for a in ALPHAS], style, label=label)
        axes[0, 1].plot(target, [results[name]["alphas"][f"{a:.2f}"][part]["mean_set_size"] for a in ALPHAS], style, label=label)
    axes[0, 0].plot([0.78, 1.0], [0.78, 1.0], "k:", label="target: coverage = 1 - alpha")
    axes[0, 0].set_xlabel("1 - alpha (requested coverage)")
    axes[0, 0].set_ylabel("measured coverage")
    axes[0, 0].set_title("Coverage vs requested level")
    axes[0, 1].set_xlabel("1 - alpha (requested coverage)")
    axes[0, 1].set_ylabel("mean set size (classes)")
    axes[0, 1].set_title("Set size")
    for ax in axes[0]:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
    for ax, name in zip(axes[1], ["raw", "all"]):
        size = members[name].sum(axis=2)
        im = ax.imshow(size, cmap="viridis", vmin=0, vmax=max(3, int(size.max())), interpolation="nearest")
        ax.set_title(f"{BALL_IMAGE}: set size per pixel, {name} model, alpha {BALL_ALPHA} "
                     f"(mean {size.mean():.2f}, empty {100 * (size == 0).mean():.1f}%, >1 {100 * (size > 1).mean():.1f}%)", fontsize=10)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.03, label="classes in set")
    fig.tight_layout()
    out_png = RESULT_DIR / "15_conformal.png"
    fig.savefig(out_png, dpi=100)
    plt.close(fig)

    out_json = RESULT_DIR / "15_conformal.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"train_scenes": TRAIN_SCENES, "calibration_scenes": CAL_SCENES, "test_scenes": TEST_SCENES,
                   "n_train": int(len(y_train)), "n_calibration": int(len(y_cal)), "n_test": int(len(y_test)),
                   "n_real_ball_pixels_per_image": int(len(y_real)), "real_images": st.REAL_IMAGES, "alphas": ALPHAS,
                   "classes": st.CLASS_NAMES, "models": results,
                   "balls": {"image": BALL_IMAGE, "model": BALL_MODEL, "alpha": BALL_ALPHA, "radius": BALL_RADIUS,
                             "summary": ball_summary, "per_ball": balls},
                   "elapsed_seconds": round(time.time() - t0, 1)}, f, ensure_ascii=False, indent=2)
    print(f"\nบันทึก {out_png}\nบันทึก {out_json}\nใช้เวลา {time.time() - t0:.1f} วินาที")


if __name__ == "__main__":
    main()
