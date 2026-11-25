"""ขั้นที่ 12: อะไรทำให้โมเดลของขั้นที่ 11 ใช้กับภาพจริงได้ — ablation, learning curve, feature importance

รัน (จากโฟลเดอร์ week02/lab1_color/02_lab ใน container):
    python code/synth_ablation.py
"""
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score

import synth_train as st      # feature, ตัวโหลดข้อมูล, ตัวทำนาย และตัวนับ ใช้ของขั้นที่ 11 ทั้งหมด

# ---------- 1) ค่าที่กำหนด ----------
RESULT_DIR = Path(__file__).resolve().parents[1] / "results"
SEED = 0
VARIANTS = ["plain", "bright", "full"]
ABLATION_MODELS = ["extra_trees", "hist_gb"]
PIXEL_STEPS = [5, 20, 80, 320, 1280, 8000]        # พิกเซลต่อฉาก (ใช้ครบ 32 ฉาก)
SCENE_STEPS = [1, 2, 4, 8, 16, 32]                # จำนวนฉากแรกที่ใช้
SCENE_CURVE_TOTAL = 32000                         # พิกเซลรวมคงที่ของ learning curve แบบเพิ่มฉาก
PERM_SAMPLES = 10000
PERM_REPEATS = 3
N_REAL = len(st.REAL_IMAGES)


# ---------- 2) ฟังก์ชันช่วย ----------
def real_summary(model, panels):
    """นับลูกบอลในภาพจริงทุกภาพด้วยตัวทำนายและตัวนับของขั้นที่ 11 แล้วย่อผล"""
    real = st.evaluate_real(model, panels)
    return {"totals": {name: res["total"] for name, res in real.items()},
            "abs_errors": {name: res["abs_error"] for name, res in real.items()},
            "counts": {name: res["counts"] for name, res in real.items()},
            "sum_total": int(sum(res["total"] for res in real.values())),
            "sum_abs_error": int(sum(res["abs_error"] for res in real.values())),
            "images_all_correct": int(sum(res["all_correct"] for res in real.values()))}


def new_extra_trees():
    return st.make_models()["extra_trees"]


def curve_point(x_train, y_train, x_val, y_val, panels):
    """ฝึก ExtraTrees 1 ครั้ง คืน accuracy ของชุดฝึก ของฉากที่กันไว้ และผลบนภาพจริง"""
    model = new_extra_trees().fit(x_train, y_train)
    real = real_summary(model, panels)
    return {"n_train": int(len(y_train)),
            "train_accuracy": round(float(accuracy_score(y_train, model.predict(x_train))), 4),
            "val_accuracy": round(float(accuracy_score(y_val, model.predict(x_val))), 4),
            "real_images_all_correct": real["images_all_correct"], "real_sum_abs_error": real["sum_abs_error"],
            "real_totals": real["totals"]}


def group_sums(values):
    return {group: round(float(np.sum(np.asarray(values)[cols])), 4) for group, cols in st.FEATURE_GROUPS.items()}


# ---------- 3) การทดลอง ----------
def run_ablation(val_sets, panels):
    """ฝึกด้วยชุด plain / bright / full แยกกัน คืน (ผล, โมเดล ExtraTrees ของแต่ละชุด)"""
    results, forests = {}, {}
    for variant in VARIANTS:
        x_train, y_train, _ = st.sample_scenes(st.TRAIN_SCENES, st.TRAIN_SEED, variant=variant)
        results[variant] = {}
        for model_name in ABLATION_MODELS:
            model = st.make_models()[model_name]
            t_start = time.time()
            model.fit(x_train, y_train)
            fit_seconds = time.time() - t_start
            x_same, y_same = val_sets[variant]
            x_full, y_full = val_sets["full"]
            res = {"fit_seconds": round(fit_seconds, 2),
                   "val_accuracy_same": round(float(accuracy_score(y_same, model.predict(x_same))), 4),
                   "val_accuracy_full": round(float(accuracy_score(y_full, model.predict(x_full))), 4),
                   "real": real_summary(model, panels)}
            results[variant][model_name] = res
            if model_name == "extra_trees":
                forests[variant] = model
            print(f"  ฝึกด้วย {variant:<7}{model_name:<12} accuracy ชุดเดียวกัน {res['val_accuracy_same']:.4f} · "
                  f"ชุด full {res['val_accuracy_full']:.4f} · ภาพจริง: รวม {res['real']['sum_total']} "
                  f"(เฉลย {150 * N_REAL}) · ผิดรวม {res['real']['sum_abs_error']} · "
                  f"ถูกทุกสี {res['real']['images_all_correct']}/{N_REAL} ภาพ · "
                  f"รายภาพ {list(res['real']['totals'].values())}")
    return results, forests


def run_pixel_curve(val_full, panels):
    points = []
    for n in PIXEL_STEPS:
        x_train, y_train, _ = st.sample_scenes(st.TRAIN_SCENES, st.TRAIN_SEED, n_per_scene=n, variant="full")
        point = {"pixels_per_scene": n, **curve_point(x_train, y_train, *val_full, panels)}
        points.append(point)
        print(f"  {n:>5} พิกเซล/ฉาก (รวม {point['n_train']:>6}): ฝึก {point['train_accuracy']:.4f} · "
              f"กันไว้ {point['val_accuracy']:.4f} · ภาพจริงถูกทุกสี {point['real_images_all_correct']}/{N_REAL} · "
              f"ผิดรวม {point['real_sum_abs_error']}")
    return points


def run_scene_curve(val_full, panels):
    points = []
    for k in SCENE_STEPS:
        x_train, y_train, _ = st.sample_scenes(st.TRAIN_SCENES[:k], st.TRAIN_SEED,
                                               n_per_scene=SCENE_CURVE_TOTAL // k, variant="full")
        point = {"n_scenes": k, "pixels_per_scene": SCENE_CURVE_TOTAL // k,
                 **curve_point(x_train, y_train, *val_full, panels)}
        points.append(point)
        print(f"  {k:>2} ฉาก x {SCENE_CURVE_TOTAL // k:>5} พิกเซล (รวม {point['n_train']:>6}): "
              f"ฝึก {point['train_accuracy']:.4f} · กันไว้ {point['val_accuracy']:.4f} · "
              f"ภาพจริงถูกทุกสี {point['real_images_all_correct']}/{N_REAL} · ผิดรวม {point['real_sum_abs_error']}")
    return points


def run_importance(forests, val_full):
    """impurity importance ของ ExtraTrees ชุด plain เทียบชุด full และ permutation importance ของชุด full"""
    x_val, y_val = val_full
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(y_val), size=min(PERM_SAMPLES, len(y_val)), replace=False)
    perm = permutation_importance(forests["full"], x_val[idx], y_val[idx], n_repeats=PERM_REPEATS,
                                  random_state=SEED, scoring="accuracy")
    imp_plain, imp_full = forests["plain"].feature_importances_, forests["full"].feature_importances_
    return {
        "feature_names": st.FEATURE_NAMES,
        "impurity_plain": [round(float(v), 4) for v in imp_plain],
        "impurity_full": [round(float(v), 4) for v in imp_full],
        "impurity_plain_groups": group_sums(imp_plain), "impurity_full_groups": group_sums(imp_full),
        "permutation_full_mean": [round(float(v), 4) for v in perm.importances_mean],
        "permutation_full_std": [round(float(v), 4) for v in perm.importances_std],
        "permutation_full_groups": group_sums(perm.importances_mean),
        "permutation_samples": int(len(idx)), "permutation_repeats": PERM_REPEATS,
    }


# ---------- 4) ภาพสรุป ----------
def plot_summary(ablation, pixel_curve, scene_curve, importance, out_path):
    fig, axes = plt.subplots(2, 3, figsize=(22, 11))

    # (ก) ตารางผลนับของ ablation
    ax = axes[0, 0]
    ax.axis("off")
    short = [name.replace("game0_", "").replace("game0.jpg", "normal").replace(".jpg", "") for name in st.REAL_IMAGES]
    header = ["train set", "model", "acc same", "acc full"] + short + ["all ok"]
    rows = []
    for variant in VARIANTS:
        for model_name in ABLATION_MODELS:
            res = ablation[variant][model_name]
            rows.append([variant, model_name, f"{res['val_accuracy_same']:.3f}", f"{res['val_accuracy_full']:.3f}"]
                        + [str(res["real"]["totals"][name]) for name in st.REAL_IMAGES]
                        + [f"{res['real']['images_all_correct']}/{N_REAL}"])
    table = ax.table(cellText=rows, colLabels=header, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1.0, 1.9)
    ax.set_title("Ablation: counts on 6 real images (truth 150 each)")

    # (ข) learning curve 2 แบบ
    for ax, points, key, xlabel, title in (
            (axes[0, 1], pixel_curve, "pixels_per_scene", "pixels per scene (32 scenes)", "Learning curve: more pixels"),
            (axes[0, 2], scene_curve, "n_scenes", "number of scenes (32,000 pixels in total)",
             "Learning curve: more scenes")):
        xs = [p[key] for p in points]
        ax.plot(xs, [p["train_accuracy"] for p in points], "o-", label="train accuracy")
        ax.plot(xs, [p["val_accuracy"] for p in points], "s-", label="held-out scene accuracy")
        ax.set_xscale("log", base=2)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("accuracy")
        ax.grid(alpha=0.3)
        twin = ax.twinx()
        twin.plot(xs, [p["real_images_all_correct"] for p in points], "^--", color="tab:green",
                  label="real images all correct")
        twin.set_ylim(-0.3, N_REAL + 0.3)
        twin.set_ylabel(f"real images with every colour correct (of {N_REAL})")
        lines = ax.get_lines() + twin.get_lines()
        ax.legend(lines, [line.get_label() for line in lines], loc="lower right", fontsize=8)
        ax.set_title(title)

    # (ค) importance
    names = importance["feature_names"]
    pos = np.arange(len(names))
    ax = axes[1, 0]
    ax.bar(pos - 0.2, importance["impurity_plain"], 0.4, label="trained on plain")
    ax.bar(pos + 0.2, importance["impurity_full"], 0.4, label="trained on full")
    ax.set_xticks(pos)
    ax.set_xticklabels(names, rotation=60, ha="right", fontsize=8)
    ax.set_title("ExtraTrees impurity importance per feature")
    ax.legend()

    ax = axes[1, 1]
    groups = list(st.FEATURE_GROUPS)
    gpos = np.arange(len(groups))
    ax.bar(gpos - 0.2, [importance["impurity_plain_groups"][g] for g in groups], 0.4, label="trained on plain")
    ax.bar(gpos + 0.2, [importance["impurity_full_groups"][g] for g in groups], 0.4, label="trained on full")
    ax.set_xticks(gpos)
    ax.set_xticklabels(groups)
    ax.set_title("Impurity importance summed per feature group")
    ax.legend()

    ax = axes[1, 2]
    ax.bar(pos, importance["permutation_full_mean"], yerr=importance["permutation_full_std"], color="tab:purple")
    ax.set_xticks(pos)
    ax.set_xticklabels(names, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("drop in accuracy")
    ax.set_title(f"Permutation importance (full model, {importance['permutation_samples']} held-out pixels)")

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=90)
    plt.close(fig)


def main():
    t0 = time.time()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    panels = st.load_real_panels()
    val_sets = {}
    for variant in VARIANTS:
        x_val, y_val, _ = st.sample_scenes(st.VAL_SCENES, st.VAL_SEED, variant=variant)
        val_sets[variant] = (x_val, y_val)

    print("1) ablation ของชุดฝึก (ฉาก 0-31, 8,000 พิกเซลต่อฉาก)")
    t_part = time.time()
    ablation, forests = run_ablation(val_sets, panels)
    seconds = {"ablation": round(time.time() - t_part, 1)}

    print("\n2) learning curve แบบเพิ่มพิกเซล (ExtraTrees, ชุด full, 32 ฉาก)")
    t_part = time.time()
    pixel_curve = run_pixel_curve(val_sets["full"], panels)
    seconds["pixel_curve"] = round(time.time() - t_part, 1)

    print(f"\n3) learning curve แบบเพิ่มฉาก (ExtraTrees, ชุด full, รวม {SCENE_CURVE_TOTAL} พิกเซล)")
    t_part = time.time()
    scene_curve = run_scene_curve(val_sets["full"], panels)
    seconds["scene_curve"] = round(time.time() - t_part, 1)

    print("\n4) feature importance ของ ExtraTrees")
    t_part = time.time()
    importance = run_importance(forests, val_sets["full"])
    seconds["importance"] = round(time.time() - t_part, 1)
    print(f"  {'feature':<14}{'impurity plain':>16}{'impurity full':>15}{'permutation full':>18}")
    for i, name in enumerate(importance["feature_names"]):
        print(f"  {name:<14}{importance['impurity_plain'][i]:>16.4f}{importance['impurity_full'][i]:>15.4f}"
              f"{importance['permutation_full_mean'][i]:>18.4f}")
    for group in st.FEATURE_GROUPS:
        print(f"  กลุ่ม {group:<8}{importance['impurity_plain_groups'][group]:>16.4f}"
              f"{importance['impurity_full_groups'][group]:>15.4f}{importance['permutation_full_groups'][group]:>18.4f}")

    out_img = RESULT_DIR / "12_synth_ablation.png"
    plot_summary(ablation, pixel_curve, scene_curve, importance, out_img)
    out_json = RESULT_DIR / "12_synth_ablation.json"
    seconds["total"] = round(time.time() - t0, 1)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"real_images": st.REAL_IMAGES, "truth_counts": st.TRUTH, "ablation": ablation,
                   "pixel_curve": pixel_curve, "scene_curve": scene_curve, "importance": importance,
                   "seconds": seconds}, f, ensure_ascii=False, indent=2)
    print(f"\nบันทึก {out_img}\nบันทึก {out_json}\nเวลาแต่ละส่วน (วินาที): {seconds}")


if __name__ == "__main__":
    main()
