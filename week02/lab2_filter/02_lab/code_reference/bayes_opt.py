"""ขั้นที่ 14: ค้นหาค่าของตัวกรอง 2 ตัวพร้อมกันด้วย Bayesian optimisation เทียบกับ grid และ random search

วิธีรัน (ใน container deep_vision_5090_vllm ที่โฟลเดอร์ week02/lab2_filter/02_lab):
    python code/bayes_opt.py <bilateral หรือ nlm> <จำนวนครั้งที่ลองได้>
ตัวอย่าง:
    python code/bayes_opt.py bilateral 16
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel

LAB_DIR = Path(__file__).resolve().parents[1]      # .../week02/lab2_filter/02_lab
REPO_DIR = Path(__file__).resolve().parents[4]     # โฟลเดอร์รีโป
OUT_DIR = LAB_DIR / "results"
NOISY_PATH = LAB_DIR / "data" / "taj_noisy_a.png"
ORIG_PATH = REPO_DIR / "images" / "Taj_Mahal.jpg"

# ช่วงค้นหาของค่า 2 ตัว และค่าตัวที่สองที่ตรึงไว้ในภาพ 1 มิติ
SPACES = {
    "bilateral": {"names": ("sigmaColor", "sigmaSpace"), "bounds": ((10.0, 150.0), (1.0, 10.0)), "fixed2": 3.0},
    "nlm": {"names": ("h", "hColor"), "bounds": ((2.0, 40.0), (2.0, 40.0)), "fixed2": 15.0},
}
SEEDS = [0, 1, 2, 3, 4]
N_INIT = 5              # จำนวนจุดสุ่มเริ่มต้นของ Bayesian optimisation
N_CAND = 2000           # จำนวนจุดผู้สมัครที่ใช้หา expected improvement สูงสุด
XI = 0.01               # ส่วนเผื่อใน expected improvement (dB)
MAP_SHAPE = (15, 10)    # แผนที่เฉลย: 15 ค่าของตัวแรก x 10 ค่าของตัวที่สอง


class Objective:
    """PSNR ของ taj_noisy_a.png หลังกรอง เทียบกับ Taj_Mahal.jpg (จำค่าที่เคยคำนวณไว้ และนับจำนวนครั้งที่กรองจริง)"""

    def __init__(self, name):
        self.name = name
        self.noisy = cv2.imread(str(NOISY_PATH), cv2.IMREAD_COLOR)
        self.orig = cv2.imread(str(ORIG_PATH), cv2.IMREAD_COLOR)
        if self.noisy is None or self.orig is None:
            raise ValueError("อ่านภาพไม่ได้")
        self.cache = {}

    def __call__(self, a, b):
        key = (round(float(a), 6), round(float(b), 6))
        if key not in self.cache:
            if self.name == "bilateral":
                out = cv2.bilateralFilter(self.noisy, 9, key[0], key[1])
            else:
                out = cv2.fastNlMeansDenoisingColored(self.noisy, None, key[0], key[1], 7, 21)
            self.cache[key] = float(cv2.PSNR(self.orig, out))
        return self.cache[key]


def to_unit(x, bounds):
    """แปลงค่าจริงเป็นช่วง 0..1 ของแต่ละแกน (GP ทำงานบนช่วงนี้)"""
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    return (np.asarray(x, dtype=float) - lo) / (hi - lo)


def from_unit(u, bounds):
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    return lo + np.asarray(u, dtype=float) * (hi - lo)


def make_gp(n_dims, seed):
    kernel = Matern(length_scale=np.full(n_dims, 0.3), length_scale_bounds=(0.02, 5.0), nu=2.5) \
        + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-8, 1e-1))
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=3, random_state=seed)


def expected_improvement(gp, U, best):
    """EI ของการหาค่าสูงสุด: (mu - best - xi) * Phi(z) + sd * phi(z)"""
    mu, sd = gp.predict(U, return_std=True)
    sd = np.maximum(sd, 1e-9)
    z = (mu - best - XI) / sd
    return (mu - best - XI) * norm.cdf(z) + sd * norm.pdf(z), mu, sd


def grid_shape(n):
    """แบ่ง n ครั้งเป็นตาราง a x b ที่ใกล้จัตุรัสที่สุดและไม่เกิน n เช่น 16 -> 4 x 4"""
    a = int(np.floor(np.sqrt(n)))
    return a, n // a


def grid_search(f, bounds, n):
    a, b = grid_shape(n)
    pts = [(x, y) for x in np.linspace(*bounds[0], a) for y in np.linspace(*bounds[1], b)]
    return pts, [f(*p) for p in pts]


def random_search(f, bounds, n, seed):
    rng = np.random.default_rng(seed)
    pts = [tuple(p) for p in from_unit(rng.random((n, 2)), bounds)]
    return pts, [f(*p) for p in pts]


def bayes_search(f, bounds, n, seed):
    rng = np.random.default_rng(seed)
    n_init = min(N_INIT, n)
    U = rng.random((n_init, 2))                                   # จุดสุ่มเริ่มต้น (หน่วย 0..1)
    y = [f(*from_unit(u, bounds)) for u in U]
    while len(y) < n:
        gp = make_gp(2, seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gp.fit(U, np.array(y))
        cand = rng.random((N_CAND, 2))
        ei, _, _ = expected_improvement(gp, cand, max(y))
        u_next = cand[int(np.argmax(ei))]
        U = np.vstack([U, u_next])
        y.append(f(*from_unit(u_next, bounds)))
    pts = [tuple(p) for p in from_unit(U, bounds)]
    return pts, y


def summarize(pts, vals):
    i = int(np.argmax(vals))
    return {"best_psnr": float(vals[i]), "best_params": [float(pts[i][0]), float(pts[i][1])],
            "points": [[float(p[0]), float(p[1])] for p in pts], "psnr": [float(v) for v in vals]}


def gp_1d_demo(f, bounds, fixed2, names, path):
    """Bayesian optimisation 1 มิติตามค่าตัวแรก (ตรึงค่าตัวที่สอง): 4 จุดแรกสุ่ม จุดที่ 5-8 เลือกด้วย EI
    วาด GP หลังลอง 4 จุดและ 8 จุด"""
    b1 = (bounds[0],)
    xs_true = np.linspace(*bounds[0], 40)
    ys_true = np.array([f(x, fixed2) for x in xs_true])
    rng = np.random.default_rng(0)
    U = rng.random((4, 1))
    y = [f(from_unit(u, b1)[0], fixed2) for u in U]
    grid_u = np.linspace(0, 1, 400)[:, None]
    grid_x = from_unit(grid_u, b1)[:, 0]
    snapshots = {}
    while True:
        gp = make_gp(1, 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gp.fit(U, np.array(y))
        ei, mu, sd = expected_improvement(gp, grid_u, max(y))
        u_next = grid_u[int(np.argmax(ei))]
        if len(y) in (4, 8):
            snapshots[len(y)] = {"x": from_unit(U, b1)[:, 0].copy(), "y": np.array(y), "mu": mu, "sd": sd,
                                 "next": float(from_unit(u_next, b1)[0])}
        if len(y) >= 8:
            break
        U = np.vstack([U, u_next])
        y.append(f(from_unit(u_next, b1)[0], fixed2))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, n in zip(axes, (4, 8)):
        s = snapshots[n]
        ax.plot(xs_true, ys_true, "k--", lw=1.2, label="true PSNR")
        ax.plot(grid_x, s["mu"], color="tab:blue", label="GP mean")
        ax.fill_between(grid_x, s["mu"] - 2 * s["sd"], s["mu"] + 2 * s["sd"], color="tab:blue", alpha=0.2,
                        label="GP mean +/- 2 std")
        ax.scatter(s["x"], s["y"], color="tab:red", zorder=5, label="tried points")
        ax.axvline(s["next"], color="tab:green", ls=":", lw=2, label="next point (max EI)")
        ax.set_title(f"after {n} points")
        ax.set_xlabel(f"{names[0]}   ({names[1]} fixed at {fixed2:g})")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("PSNR (dB)")
    axes[0].legend(fontsize=8, loc="lower center")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return {str(n): {"x": s["x"].tolist(), "psnr": s["y"].tolist(), "next": s["next"]} for n, s in snapshots.items()}, \
        {"x": xs_true.tolist(), "psnr": ys_true.tolist()}


def main():
    parser = argparse.ArgumentParser(description="grid / random / Bayesian optimisation ของค่าตัวกรอง 2 ตัว")
    parser.add_argument("filter", choices=sorted(SPACES), help="ชื่อตัวกรอง: bilateral หรือ nlm")
    parser.add_argument("n_trials", type=int, help="จำนวนครั้งที่ลองได้ของแต่ละวิธี (เช่น 16)")
    args = parser.parse_args()
    if args.n_trials < 4:
        parser.error("จำนวนครั้งที่ลองต้องไม่น้อยกว่า 4")
    n = args.n_trials
    space = SPACES[args.filter]
    names, bounds = space["names"], space["bounds"]
    f = Objective(args.filter)
    t_start = time.perf_counter()

    # ---------- แผนที่เฉลย 15 x 10 ----------
    ax1 = np.linspace(*bounds[0], MAP_SHAPE[0])
    ax2 = np.linspace(*bounds[1], MAP_SHAPE[1])
    truth = np.array([[f(a, b) for b in ax2] for a in ax1])            # [ตัวแรก, ตัวที่สอง]
    ti, tj = np.unravel_index(int(truth.argmax()), truth.shape)
    print(f"ตัวกรอง: {args.filter}   ค้นหา {names[0]} ในช่วง {bounds[0][0]:g}-{bounds[0][1]:g} และ {names[1]} "
          f"ในช่วง {bounds[1][0]:g}-{bounds[1][1]:g}   จำนวนครั้งที่ลองได้: {n}")
    print(f"แผนที่เฉลย {MAP_SHAPE[0]}x{MAP_SHAPE[1]} = {truth.size} จุด: PSNR สูงสุด {truth.max():.4f} dB ที่ "
          f"{names[0]} = {ax1[ti]:.2f}, {names[1]} = {ax2[tj]:.2f}   ต่ำสุด {truth.min():.4f} dB")

    # ---------- การค้นหา 3 วิธี ----------
    ga, gb = grid_shape(n)
    grid = summarize(*grid_search(f, bounds, n))
    randoms = [summarize(*random_search(f, bounds, n, s)) for s in SEEDS]
    bayes = [summarize(*bayes_search(f, bounds, n, s)) for s in SEEDS]
    r_best = np.array([r["best_psnr"] for r in randoms])
    b_best = np.array([r["best_psnr"] for r in bayes])

    print(f"\n{'วิธี':<26}{'PSNR ที่ดีที่สุด (dB)':>26}{'ห่างจากเฉลย':>14}")
    print(f"{'แผนที่เฉลย (150 ครั้ง)':<26}{truth.max():>26.4f}{0.0:>14.4f}")
    print(f"{f'grid {ga}x{gb} ({ga * gb} ครั้ง)':<26}{grid['best_psnr']:>26.4f}{grid['best_psnr'] - truth.max():>14.4f}")
    print(f"{f'random ({n} ครั้ง x 5 seed)':<26}{f'{r_best.mean():.4f} +/- {r_best.std():.4f}':>26}"
          f"{r_best.mean() - truth.max():>14.4f}")
    print(f"{f'Bayesian ({n} ครั้ง x 5 seed)':<26}{f'{b_best.mean():.4f} +/- {b_best.std():.4f}':>26}"
          f"{b_best.mean() - truth.max():>14.4f}")
    print(f"grid ดีที่สุดที่ {names[0]} = {grid['best_params'][0]:.2f}, {names[1]} = {grid['best_params'][1]:.2f}")
    for s, r, b in zip(SEEDS, randoms, bayes):
        print(f"seed {s}: random {r['best_psnr']:.4f} ที่ ({r['best_params'][0]:.2f}, {r['best_params'][1]:.2f})   "
              f"Bayesian {b['best_psnr']:.4f} ที่ ({b['best_params'][0]:.2f}, {b['best_params'][1]:.2f})")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"14_{args.filter}_n{n}"

    # ---------- ภาพ 1 มิติของ Gaussian process ----------
    gp_path = OUT_DIR / f"{tag}_gp1d.png"
    snapshots, true_line = gp_1d_demo(f, bounds, space["fixed2"], names, gp_path)

    # ---------- แผนที่ PSNR + จุดที่แต่ละวิธีลองตามลำดับ (random และ Bayesian แสดง seed 0) ----------
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.6), sharey=True)
    extent = [bounds[0][0], bounds[0][1], bounds[1][0], bounds[1][1]]
    panels = [(f"grid {ga}x{gb}", grid), ("random (seed 0)", randoms[0]), ("Bayesian (seed 0)", bayes[0])]
    for ax, (title, res) in zip(axes, panels):
        im = ax.imshow(truth.T, origin="lower", extent=extent, aspect="auto", cmap="viridis")
        pts = np.array(res["points"])
        ax.scatter(pts[:, 0], pts[:, 1], c="white", edgecolors="black", s=150, zorder=3)
        for k, (px, py) in enumerate(pts, start=1):
            ax.text(px, py, str(k), ha="center", va="center", fontsize=7, zorder=4)
        ax.scatter(*res["best_params"], marker="*", c="red", s=320, edgecolors="black", zorder=5)
        ax.scatter(ax1[ti], ax2[tj], marker="x", c="red", s=120, zorder=5)
        ax.set_title(f"{title}: best {res['best_psnr']:.2f} dB")
        ax.set_xlabel(names[0])
    axes[0].set_ylabel(names[1])
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label="true PSNR (dB)")
    fig.suptitle(f"{args.filter}: true PSNR map {MAP_SHAPE[0]}x{MAP_SHAPE[1]} (max {truth.max():.2f} dB at red x), "
                 f"numbers = trial order, red star = best found")
    map_path = OUT_DIR / f"{tag}_map.png"
    fig.savefig(map_path, dpi=120, bbox_inches="tight")
    plt.close(fig)

    info = {
        "filter": args.filter,
        "n_trials": n,
        "param_names": list(names),
        "bounds": [list(b) for b in bounds],
        "truth_map": {"axis1": ax1.tolist(), "axis2": ax2.tolist(), "psnr": truth.tolist(),
                      "best_psnr": float(truth.max()), "best_params": [float(ax1[ti]), float(ax2[tj])]},
        "grid": {"shape": [ga, gb], **grid},
        "random": {"seeds": SEEDS, "best_mean": float(r_best.mean()), "best_std": float(r_best.std()), "runs": randoms},
        "bayes": {"seeds": SEEDS, "n_init": N_INIT, "best_mean": float(b_best.mean()), "best_std": float(b_best.std()),
                  "runs": bayes},
        "gp_1d": {"fixed_second": space["fixed2"], "snapshots": snapshots, "true_line": true_line},
        "filter_calls": len(f.cache),
        "seconds": time.perf_counter() - t_start,
    }
    json_path = OUT_DIR / f"{tag}.json"
    json_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nกรองภาพจริงทั้งหมด {len(f.cache)} ครั้ง ใช้เวลา {info['seconds']:.1f} วินาที")
    print(f"บันทึก: {json_path}")
    print(f"บันทึก: {gp_path}")
    print(f"บันทึก: {map_path}")


if __name__ == "__main__":
    main()
