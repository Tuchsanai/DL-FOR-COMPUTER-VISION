"""coins_ml.py - เหรียญมีกี่ชนิด: GMM + BIC บนตารางเหรียญของขั้นที่ 7 และตัวจำแนกชนิดโลหะ

วิธีรัน (รันจากโฟลเดอร์ 02_lab ใน container):
    python code/coins_ml.py --radius r_eq --cov tied
        --radius  รัศมีที่ใช้: r_eq (จากพื้นที่) | r_dist (จาก distance transform)
        --cov     ความแปรปรวนของ GMM บนรัศมี: tied (ทุกกลุ่มเท่ากัน) | free (แต่ละกลุ่มมีของตัวเอง)

ผลที่ได้ (โฟลเดอร์ results/):
    13_coins_<radius>_<cov>.png   histogram ของรัศมีกับเส้นของ GMM · กราฟ BIC · สีในระนาบ a-b
    13_coins_<radius>_<cov>.json  ตัวเลขทั้งหมด
"""
import argparse
import csv
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
LAB_DIR = os.path.normpath(os.path.join(HERE, ".."))
RESULTS_DIR = os.path.join(LAB_DIR, "results")
COINS_CSV = os.path.join(RESULTS_DIR, "7_coins_color.csv")
TRUTH_CSV = os.path.join(LAB_DIR, "challenge", "coins_truth.csv")

SEED = 0
K_RANGE = range(1, 7)


def parse_args():
    p = argparse.ArgumentParser(description="GMM + BIC บนตารางเหรียญ")
    p.add_argument("--radius", choices=["r_eq", "r_dist"], default="r_eq", help="รัศมีที่ใช้")
    p.add_argument("--cov", choices=["tied", "free"], default="tied",
                   help="tied = ทุกกลุ่มความแปรปรวนเท่ากัน, free = แต่ละกลุ่มมีของตัวเอง")
    return p.parse_args()


def read_csv(path):
    if not os.path.exists(path):
        raise SystemExit("ไม่พบไฟล์: %s" % path)
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(f)]


def match_truth(coins, truth):
    """จับคู่เหรียญแต่ละเหรียญกับป้ายที่จุดกลางใกล้ที่สุด คืน (index ของป้าย, ระยะ)"""
    cxy = np.array([[float(c["x"]), float(c["y"])] for c in coins])
    txy = np.array([[float(t["x"]), float(t["y"])] for t in truth])
    d = np.hypot(cxy[:, None, 0] - txy[None, :, 0], cxy[:, None, 1] - txy[None, :, 1])
    return d.argmin(axis=1), d.min(axis=1)


def fit_gmms(X, cov_type):
    """ฝึก GMM ที่ k = 1..6 คืน (dict k -> model, dict k -> BIC, k ที่ BIC ต่ำสุด)"""
    models, bic = {}, {}
    for k in K_RANGE:
        gm = GaussianMixture(n_components=k, covariance_type=cov_type, n_init=5,
                             reg_covar=1e-3, random_state=SEED).fit(X)
        models[k], bic[k] = gm, float(gm.bic(X))
    return models, bic, min(bic, key=bic.get)


def component_std_1d(gm):
    """ส่วนเบี่ยงเบนมาตรฐานของแต่ละกลุ่มของ GMM 1 มิติ (ทั้งแบบ tied และ full)"""
    cov = np.asarray(gm.covariances_)
    if gm.covariance_type == "tied":
        return np.full(gm.n_components, float(np.sqrt(cov.reshape(-1)[0])))
    return np.sqrt(cov.reshape(gm.n_components))


def relabel_by_mean(gm, X, key):
    """label และ posterior โดยเรียงกลุ่มใหม่ตาม key (เช่น ค่าเฉลี่ยจากน้อยไปมาก)"""
    order = np.argsort(key)
    post = gm.predict_proba(X)[:, order]
    return order, post.argmax(axis=1), post


def main():
    args = parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    tag = "%s_%s" % (args.radius, args.cov)
    report = {"radius": args.radius, "cov": args.cov}

    # ---------- 1) ตารางเหรียญ + ป้าย
    coins, truth = read_csv(COINS_CSV), read_csv(TRUTH_CSV)
    ids = [c["id"] for c in coins]
    r = np.array([float(c[args.radius]) for c in coins])
    ab = np.array([[float(c["a"]), float(c["b"])] for c in coins])
    idx, dist = match_truth(coins, truth)
    metal = np.array([truth[i]["metal"] for i in idx])
    size = np.array([truth[i]["size"] for i in idx])
    n = len(coins)
    print("เหรียญจากขั้นที่ 7: %d เหรียญ  ป้ายของผู้สอน: %d แถว" % (n, len(truth)))
    print("ระยะจับคู่จุดกลาง: เฉลี่ย %.1f สูงสุด %.1f พิกเซล  ป้ายที่ถูกใช้ซ้ำ: %d"
          % (dist.mean(), dist.max(), n - len(set(idx.tolist()))))
    kinds, counts = np.unique(metal, return_counts=True)
    print("ป้ายโลหะ: " + ", ".join("%s %d" % (k, c) for k, c in zip(kinds, counts)))
    kinds_s, counts_s = np.unique(size, return_counts=True)
    print("ป้ายขนาด: " + ", ".join("%s %d" % (k, c) for k, c in zip(kinds_s, counts_s)))
    report["n_coins"] = n
    report["match_max_distance"] = round(float(dist.max()), 2)
    report["metal_counts"] = {str(k): int(c) for k, c in zip(kinds, counts)}
    report["size_counts"] = {str(k): int(c) for k, c in zip(kinds_s, counts_s)}

    # ---------- 2) GMM บนรัศมี (1 มิติ)
    R = r.reshape(-1, 1)
    cov_type = "tied" if args.cov == "tied" else "full"
    r_models, r_bic, r_k = fit_gmms(R, cov_type)
    print()
    print("== GMM บนรัศมี %s (ความแปรปรวนแบบ %s) ==" % (args.radius, args.cov))
    for k in K_RANGE:
        print("  k=%d  BIC=%9.2f%s" % (k, r_bic[k], "   <- ต่ำสุด" if k == r_k else ""))
    gm = r_models[r_k]
    order, r_label, post = relabel_by_mean(gm, R, gm.means_.ravel())
    means, stds = gm.means_.ravel()[order], component_std_1d(gm)[order]
    expected = post.sum(axis=0)
    expected_sd = np.sqrt((post * (1.0 - post)).sum(axis=0))
    print("เลือก k = %d" % r_k)
    print("  %-5s %10s %8s %8s %12s %10s" % ("กลุ่ม", "ค่าเฉลี่ย", "SD", "จำนวน", "จำนวนคาดหมาย", "SD ของจำนวน"))
    report["radius_gmm"] = {"bic": {str(k): round(v, 2) for k, v in r_bic.items()}, "k": int(r_k), "groups": []}
    for j in range(r_k):
        cnt = int((r_label == j).sum())
        print("  %-5d %10.2f %8.2f %8d %12.2f %10.2f" % (j + 1, means[j], stds[j], cnt, expected[j], expected_sd[j]))
        report["radius_gmm"]["groups"].append({"group": j + 1, "mean": round(float(means[j]), 2),
                                               "std": round(float(stds[j]), 2), "count": cnt,
                                               "expected": round(float(expected[j]), 2),
                                               "expected_sd": round(float(expected_sd[j]), 2)})
    conf = post.max(axis=1)
    u = int(conf.argmin())
    print("เหรียญที่ไม่แน่ใจที่สุด: id %s  %s = %.2f  กลุ่มที่เลือก %d  ความน่าจะเป็น %.4f  (ป้าย: %s, %s)"
          % (ids[u], args.radius, r[u], r_label[u] + 1, conf[u], metal[u], size[u]))
    report["radius_gmm"]["most_uncertain"] = {"id": ids[u], "radius": round(float(r[u]), 2),
                                              "group": int(r_label[u] + 1), "prob": round(float(conf[u]), 4)}

    # ---------- 3) GMM บนสี (a, b) ที่มาตรฐานแล้ว แต่ละกลุ่มมีความแปรปรวนของตัวเอง
    AB = StandardScaler().fit_transform(ab)
    c_models, c_bic, c_k = fit_gmms(AB, "full")
    print()
    print("== GMM บนสี (a, b มาตรฐานแล้ว, ความแปรปรวนของแต่ละกลุ่ม) ==")
    for k in K_RANGE:
        print("  k=%d  BIC=%9.2f%s" % (k, c_bic[k], "   <- ต่ำสุด" if k == c_k else ""))
    cgm = c_models[c_k]
    _, c_label, c_post = relabel_by_mean(cgm, AB, cgm.means_[:, 1])     # เรียงตาม b
    print("เลือก k = %d" % c_k)
    report["color_gmm"] = {"bic": {str(k): round(v, 2) for k, v in c_bic.items()}, "k": int(c_k), "groups": []}
    for j in range(c_k):
        m = c_label == j
        mix = ", ".join("%s %d" % (k, int((metal[m] == k).sum())) for k in kinds)
        print("  กลุ่มสี %d: %d เหรียญ  a เฉลี่ย %.1f  b เฉลี่ย %.1f  (ป้ายโลหะ: %s)"
              % (j + 1, int(m.sum()), ab[m, 0].mean() if m.any() else float("nan"),
                 ab[m, 1].mean() if m.any() else float("nan"), mix))
        report["color_gmm"]["groups"].append({"group": j + 1, "count": int(m.sum()),
                                              "a_mean": round(float(ab[m, 0].mean()), 1) if m.any() else None,
                                              "b_mean": round(float(ab[m, 1].mean()), 1) if m.any() else None})

    # ---------- 4) adjusted Rand index
    ari = {"radius_vs_metal": float(adjusted_rand_score(metal, r_label)),
           "color_vs_metal": float(adjusted_rand_score(metal, c_label)),
           "radius_vs_color": float(adjusted_rand_score(r_label, c_label)),
           "radius_vs_size": float(adjusted_rand_score(size, r_label))}
    print()
    print("== adjusted Rand index ==")
    print("  กลุ่มรัศมี กับ ป้ายโลหะ : %.4f" % ari["radius_vs_metal"])
    print("  กลุ่มสี กับ ป้ายโลหะ    : %.4f" % ari["color_vs_metal"])
    print("  กลุ่มรัศมี กับ กลุ่มสี   : %.4f" % ari["radius_vs_color"])
    print("  (เพิ่มเติม) กลุ่มรัศมี กับ ป้ายขนาด: %.4f" % ari["radius_vs_size"])
    report["ari"] = {k: round(v, 4) for k, v in ari.items()}

    # ---------- 5) ตัวจำแนกชนิดโลหะ: kNN k=3 วัดแบบ leave-one-out
    print()
    print("== ตัวจำแนกชนิดโลหะ (StandardScaler + kNN k=3, leave-one-out) ==")
    report["knn"] = {}
    for name, X in (("สี (a, b)", ab), ("รัศมี", R), ("สี + รัศมี", np.hstack([ab, R]))):
        clf = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3))
        pred = cross_val_predict(clf, X, metal, cv=LeaveOneOut())
        wrong = [{"id": ids[i], "truth": str(metal[i]), "pred": str(pred[i]), "radius": round(float(r[i]), 1)}
                 for i in np.flatnonzero(pred != metal)]
        print("  %-12s ถูก %d จาก %d  ผิด: %s" % (name, n - len(wrong), n,
              ", ".join("id %s (%s ทายเป็น %s)" % (w["id"], w["truth"], w["pred"]) for w in wrong) or "-"))
        report["knn"][name] = {"correct": n - len(wrong), "total": n, "wrong": wrong}

    # ---------- 6) ภาพ
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    ax = axes[0]
    bins = np.linspace(r.min() - 5, r.max() + 5, 24)
    ax.hist(r, bins=bins, color="lightgray", edgecolor="gray")
    xs = np.linspace(bins[0], bins[-1], 600)
    scale = n * (bins[1] - bins[0])
    weights = gm.weights_[order]
    total = np.zeros_like(xs)
    for j in range(r_k):
        y = weights[j] * np.exp(-0.5 * ((xs - means[j]) / stds[j]) ** 2) / (stds[j] * np.sqrt(2 * np.pi))
        total += y
        ax.plot(xs, y * scale, label="group %d: mean %.1f, sd %.1f, n %d" % (j + 1, means[j], stds[j], int((r_label == j).sum())))
    ax.plot(xs, total * scale, "k--", linewidth=1, label="mixture")
    ax.plot(r, np.full(n, -0.15), "|", color="black", markersize=10)
    ax.set_xlabel("%s (pixels)" % args.radius)
    ax.set_ylabel("coins")
    ax.set_title("Radius histogram + GMM (k=%d, %s covariance)" % (r_k, args.cov))
    ax.legend(fontsize=8)

    ax = axes[1]
    ks = list(K_RANGE)
    ax.plot(ks, [r_bic[k] for k in ks], "o-", label="radius (%s), best k=%d" % (args.cov, r_k))
    ax.plot(ks, [c_bic[k] for k in ks], "s-", label="colour a,b (full), best k=%d" % c_k)
    ax.set_xlabel("k (number of components)")
    ax.set_ylabel("BIC (lower is better)")
    ax.set_title("BIC")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[2]
    markers = ["o", "s", "^", "D", "v", "P"]
    colors = plt.cm.tab10(np.arange(10))
    for mi, kind in enumerate(kinds):
        for j in range(c_k):
            m = (metal == kind) & (c_label == j)
            if m.any():
                ax.scatter(ab[m, 0], ab[m, 1], s=90, marker=markers[mi % len(markers)], color=colors[j],
                           edgecolors="black", label="label %s / colour group %d" % (kind, j + 1))
    for i in range(n):
        ax.annotate(ids[i], (ab[i, 0], ab[i, 1]), textcoords="offset points", xytext=(5, 4), fontsize=7)
    ax.set_xlabel("mean a")
    ax.set_ylabel("mean b")
    ax.set_title("Coin colour in a-b plane (marker = teacher label, colour = GMM group)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "13_coins_%s.png" % tag)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print()
    print("บันทึก", out)

    report["table"] = [{"id": ids[i], args.radius: round(float(r[i]), 2), "a": float(ab[i, 0]), "b": float(ab[i, 1]),
                        "metal": str(metal[i]), "size": str(size[i]), "radius_group": int(r_label[i] + 1),
                        "radius_prob": round(float(conf[i]), 4), "color_group": int(c_label[i] + 1)}
                       for i in range(n)]
    out = os.path.join(RESULTS_DIR, "13_coins_%s.json" % tag)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("บันทึก", out)


if __name__ == "__main__":
    main()
