#!/usr/bin/env python3
"""สร้างข้อมูลทั้งหมดของ LAB 3 (ภาพโจทย์ ชุดฝึก ชุดทดสอบ และเฉลย) จากค่าที่กำหนดไว้ · ใช้ seed คงที่ รันซ้ำได้ภาพเดิม

  python tools/make_data.py            # รันใน container ที่โฟลเดอร์ week02/lab3_shape/02_lab

ขั้นที่ 1-2, 8, 10, 11  หน้ากระดาษ
  data/page_gt.png          เฉลย: ตัวหนังสือ 0 กระดาษ 255 (ฟอนต์ Loma ขนาด 40 · 8 บรรทัด)
  data/page_shaded.png      หน้าเดียวกัน หมึกเทา 60 กระดาษ 230 คูณด้วยแสงที่ลดจากซ้ายบน (1.0) ไปขวาล่าง (0.30) บวก Gaussian noise sigma 6
  data/page_hard.png (+ _gt) หน้าทดสอบที่ยากขึ้น: ข้อความใหม่ มีเงาขอบคม (แสงเหลือ 45%) ทับครึ่งหน้า แสงสปอต และ noise sigma 8
  data/train_pages/train_1..6.png (+ _gt)  หน้าฝึก 6 หน้า: ข้อความ ฟอนต์ ขนาด ความเข้มหมึก และแสง ต่างจากหน้าทดสอบทุกหน้า
ขั้นที่ 9  รูปทรง
  data/shapes.npz           ภาพขาวดำ 128x128 ของรูปทรง 5 คลาส: X_train/y_train (600) · X_test/y_test (250) · X_rough/y_rough (250 ขอบขรุขระ)
  data/shapes_preview.png   ตัวอย่างของแต่ละชุด
ขั้นที่ 10  ตัวอักษร
  data/glyphs.npz           ภาพตัวอักษร 32x32 ของ 62 คลาส (0-9 A-Z a-z) จาก 6 ฟอนต์: X · y · font · meta (สูง กว้าง ตำแหน่งขอบล่าง เทียบกับความสูงของบรรทัด)
  data/glyphs_preview.png
ขั้นที่ 12  รอยร้าว
  data/crack/normal_1..4.png  ผิวปกติ (ไม่มีรอยร้าว) ใช้ฝึก
  data/crack/test_1..4.png (+ _gt)  ผิวแบบเดียวกันที่มีรอยร้าวเส้นบาง · เฉลย: รอยร้าว 255
ขั้นที่ 14  โจทย์ท้าทาย
  challenge/label_tilted.png (+ _gt)  ป้ายพัสดุ 4 บรรทัด ถูกหมุน 17 องศา แสงไม่สม่ำเสมอ · ข้อความเฉลยอยู่ที่ตัวแปร LABEL_LINES
"""
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.join(HERE, "..")
OUT = os.path.join(LAB, "data")
TLWG = "/usr/share/fonts/opentype/tlwg/"
FONT = TLWG + "Loma.otf"                                    # ฟอนต์ไทยใน container
LINES = ["ภาพหนึ่งภาพคือตารางของตัวเลข", "คอมพิวเตอร์ไม่ได้เห็นตัวหนังสือ", "มันเห็นเพียงค่าความสว่างของพิกเซล",
         "การแบ่งขาวดำคือการเลือกเส้นแบ่ง", "ถ้าแสงไม่เท่ากันทั้งหน้ากระดาษ", "เส้นแบ่งเส้นเดียวจะใช้ไม่ได้",
         "ต้องให้เส้นแบ่งเปลี่ยนตามบริเวณ", "Threshold 0123456789 OpenCV"]
W, H = 900, 640


def render(lines, font_path, size, x0=40, y0=30, pitch=74, w=W, h=H):
    """วาดข้อความสีดำบนพื้นขาว คืนเฉลย (ตัวหนังสือ 0 · กระดาษ 255)"""
    page = Image.new("L", (w, h), 255)
    draw = ImageDraw.Draw(page)
    font = ImageFont.truetype(font_path, size)
    for i, text in enumerate(lines):
        draw.text((x0, y0 + i * pitch), text, font=font, fill=0)
    return (np.array(page) > 127).astype(np.uint8) * 255


# ---------------------------------------------------------------- หน้ากระดาษของขั้นที่ 1-2
def make_page():
    gt = render(LINES, FONT, 40)
    cv2.imwrite(os.path.join(OUT, "page_gt.png"), gt)
    ink = np.where(gt == 0, 60.0, 230.0)
    ys, xs = np.mgrid[0:H, 0:W]
    light = 1.0 - 0.70 * (0.65 * xs / (W - 1) + 0.35 * ys / (H - 1))   # 1.0 ที่ซ้ายบน → 0.30 ที่ขวาล่าง
    noise = np.random.default_rng(2569).normal(0, 6, gt.shape)
    shaded = np.clip(ink * light + noise, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(OUT, "page_shaded.png"), shaded)
    print("page_shaded.png", shaded.shape, "text pixels:", int((gt == 0).sum()),
          "components:", cv2.connectedComponents(255 - gt)[0] - 1)


# ---------------------------------------------------------------- แสงแบบต่าง ๆ
def light_linear(angle_deg, low):
    """แสงลดเป็นเส้นตรงตามทิศ angle จาก 1.0 เหลือ low"""
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    a = np.deg2rad(angle_deg)
    t = xs * np.cos(a) + ys * np.sin(a)
    t = (t - t.min()) / (t.max() - t.min())
    return 1.0 - (1.0 - low) * t


def light_spot(cx, cy, radius, low):
    """แสงสปอต: สว่างที่ (cx, cy) แล้วลดลงตามระยะจนเหลือ low"""
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    d2 = (xs - cx) ** 2 + (ys - cy) ** 2
    return low + (1.0 - low) * np.exp(-d2 / (2 * radius ** 2))


def light_shadow(angle_deg, offset, strength, soft):
    """เงาที่มีขอบ: ด้านหนึ่งของเส้นตรงถูกคูณด้วย strength · soft คือความกว้างของขอบเงาเป็นพิกเซล"""
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    a = np.deg2rad(angle_deg)
    d = (xs - W / 2) * np.cos(a) + (ys - H / 2) * np.sin(a) - offset
    return 1.0 - (1.0 - strength) / (1.0 + np.exp(-d / soft))


def shade(gt, light, ink, paper, sigma, seed):
    base = np.where(gt == 0, float(ink), float(paper))
    noise = np.random.default_rng(seed).normal(0, sigma, gt.shape)
    return np.clip(base * light + noise, 0, 255).astype(np.uint8)


TRAIN_TEXT = [
    ["กล้องบันทึกแสงที่สะท้อนจากวัตถุ", "เซนเซอร์แปลงแสงเป็นประจุไฟฟ้า", "แล้ววงจรแปลงประจุเป็นตัวเลข",
     "ภาพสีมีสามช่องคือแดงเขียวน้ำเงิน", "ภาพเทามีช่องเดียว", "ค่าศูนย์คือดำสนิท", "Camera 2468 sensor QWERTY", "pixel value 13579 gamma"],
    ["แมวนอนอยู่บนหลังคาบ้านสีฟ้า", "ฝนตกหนักตั้งแต่เช้าจนถึงค่ำ", "นักศึกษาส่งงานก่อนเที่ยงคืน", "ตลาดน้ำเปิดทุกวันเสาร์อาทิตย์",
     "รถไฟออกจากสถานีตรงเวลา", "Zebra jumps over 97531 fences", "ผู้ใหญ่บ้านปลูกต้นไม้ริมถนน"],
    ["ข้อมูลที่ดีสำคัญกว่าโมเดลที่ซับซ้อน", "แบ่งชุดฝึกกับชุดทดสอบให้ขาดจากกัน", "วัดผลบนข้อมูลที่โมเดลไม่เคยเห็น",
     "ตัวเลขที่สูงเกินจริงมักมาจากข้อมูลรั่ว", "Machine learning 8642 with scikit", "ต้นไม้ตัดสินใจถามคำถามทีละข้อ",
     "ป่าสุ่มคือต้นไม้หลายต้นช่วยกันโหวต", "kNN SVM GMM DBSCAN RANSAC"],
    ["เช้าวันจันทร์อากาศเย็นสบาย", "กาแฟร้อนหนึ่งแก้วราคาห้าสิบบาท", "ห้องสมุดปิดเวลาสองทุ่มครึ่ง", "Invoice 40719 total 2580 baht",
     "ปลาทูทอดกับน้ำพริกกะปิ", "ฤดูหนาวปีนี้มาเร็วกว่าทุกปี"],
    ["ขอบของวัตถุคือจุดที่ความสว่างเปลี่ยน", "เส้นขอบที่ต่อกันเป็นวงเรียกว่าคอนทัวร์", "พื้นที่และเส้นรอบรูปบอกรูปทรง",
     "วงกลมมีค่าความกลมเข้าใกล้หนึ่ง", "Contour hull 1029 defect XYZ", "เปลือกนูนคือยางรัดรอบวัตถุ", "ร่องลึกระหว่างนิ้วคือดีเฟกต์",
     "Edge map 3847 Canny Sobel"],
    ["สวัสดีครับยินดีต้อนรับสู่ห้องปฏิบัติการ", "กรุณาปิดไฟและแอร์ก่อนออกจากห้อง", "เครื่องพิมพ์อยู่ที่มุมซ้ายของห้อง",
     "Open 0830 close 1630 Monday", "ห้ามนำอาหารและเครื่องดื่มเข้ามา", "ฝากกุญแจไว้ที่เจ้าหน้าที่ชั้นหนึ่ง", "Wifi guest 5566 JKLMNOP"],
]
#           ฟอนต์                 ขนาด pitch หมึก กระดาษ sigma  แสง
TRAIN_SPEC = [
    (TLWG + "Loma-Bold.otf", 36, 74, 45, 235, 5, lambda: light_linear(200, 0.35)),
    ("/usr/share/fonts/truetype/freefont/FreeSerif.ttf", 46, 84, 80, 220, 8, lambda: light_spot(250, 200, 330, 0.30)),
    (TLWG + "Loma-Oblique.otf", 32, 72, 60, 240, 4, lambda: light_shadow(20, -60, 0.45, 6) * light_linear(90, 0.75)),
    (TLWG + "Loma.otf", 50, 98, 70, 225, 7, lambda: light_linear(-40, 0.30)),
    ("/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf", 34, 74, 55, 230, 9, lambda: light_shadow(110, 40, 0.50, 3) * light_spot(650, 150, 420, 0.55)),
    (TLWG + "Loma-Bold.otf", 42, 82, 90, 215, 6, lambda: light_spot(700, 520, 300, 0.28) * light_shadow(-60, 120, 0.60, 12)),
]
HARD_LINES = ["เงาของมือทับลงบนหน้ากระดาษ", "ขอบเงาคมกว่าแสงที่ค่อยๆลดลง", "ค่าเฉลี่ยในหน้าต่างจึงเปลี่ยนกะทันหัน",
              "วิธีที่ดีต้องไม่เห็นขอบเงาเป็นหมึก", "Shadow edge 9081726354 test", "ตัวจำแนกเรียนรู้จากตัวอย่าง",
              "ไม่มีใครบอกค่าคงที่ให้มัน", "Learned binariser QRSTUVWXYZ"]


def make_train_pages():
    d = os.path.join(OUT, "train_pages")
    os.makedirs(d, exist_ok=True)
    for k, (lines, (font, size, pitch, ink, paper, sigma, light)) in enumerate(zip(TRAIN_TEXT, TRAIN_SPEC), 1):
        gt = render(lines, font, size, pitch=pitch)
        cv2.imwrite(os.path.join(d, f"train_{k}_gt.png"), gt)
        cv2.imwrite(os.path.join(d, f"train_{k}.png"), shade(gt, light(), ink, paper, sigma, 100 + k))
    gt = render(HARD_LINES, FONT, 40)
    cv2.imwrite(os.path.join(OUT, "page_hard_gt.png"), gt)
    light = light_shadow(35, 30, 0.45, 2.5) * light_spot(300, 250, 520, 0.55)
    cv2.imwrite(os.path.join(OUT, "page_hard.png"), shade(gt, light, 65, 228, 8, 77))
    print("train_pages 1-6 · page_hard.png text pixels:", int((gt == 0).sum()))


# ---------------------------------------------------------------- รูปทรงของขั้นที่ 9
SHAPES = ["triangle", "rectangle", "pentagon", "circle", "star"]
S = 128


def shape_polygon(kind, rng):
    """จุดยอดของรูปทรง 1 ชิ้น (ยังไม่หมุน) รัศมีรอบนอกเท่ากับ 1"""
    if kind == "triangle":
        while True:
            ang = np.sort(rng.uniform(0, 2 * np.pi, 3))
            gaps = np.diff(np.r_[ang, ang[0] + 2 * np.pi])
            if gaps.min() > np.deg2rad(75) and gaps.max() < np.deg2rad(165):    # ไม่เอาสามเหลี่ยมแบนมาก
                break
        return np.c_[np.cos(ang), np.sin(ang)]
    if kind == "rectangle":
        a = rng.uniform(1.0, 2.2)                                               # อัตราส่วนด้านยาวต่อด้านสั้น
        p = np.array([[-a, -1], [a, -1], [a, 1], [-a, 1]], float)
        return p / np.hypot(a, 1)
    if kind == "pentagon":
        ang = np.arange(5) * 2 * np.pi / 5
        return np.c_[np.cos(ang), np.sin(ang)]
    if kind == "circle":
        ang = np.linspace(0, 2 * np.pi, 90, endpoint=False)
        e = rng.uniform(0.88, 1.0)                                              # รีได้เล็กน้อย
        return np.c_[np.cos(ang), e * np.sin(ang)]
    n = int(rng.choice([4, 5, 6]))                                              # ดาว 4-6 แฉก
    inner = rng.uniform(0.32, 0.52)
    ang = np.arange(2 * n) * np.pi / n
    r = np.where(np.arange(2 * n) % 2 == 0, 1.0, inner)
    return np.c_[r * np.cos(ang), r * np.sin(ang)]


def shape_image(kind, rng, rough):
    """ภาพขาวดำ 128x128 ของรูปทรง 1 ชิ้น: สุ่มมุมหมุน ขนาด ตำแหน่ง ขยับจุดยอดเล็กน้อย · rough คือความขรุขระของขอบ"""
    p = shape_polygon(kind, rng)
    p = p + rng.normal(0, 0.025, p.shape) * (kind != "circle")                 # รูปผิดสัดส่วนเล็กน้อย
    th = rng.uniform(0, 2 * np.pi)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    radius = rng.uniform(26, 52)
    c = rng.uniform(S / 2 - 6, S / 2 + 6, 2)
    pts = (p @ R.T) * radius + c
    img = np.zeros((S, S), np.uint8)
    cv2.fillPoly(img, [np.round(pts * 16).astype(np.int32)], 255, lineType=cv2.LINE_AA, shift=4)
    if rough > 0:                                                               # ขอบขรุขระ: เบลอ บวก noise ที่เบลอแล้ว แล้วตัดที่ครึ่งหนึ่ง
        f = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.5)
        n = cv2.GaussianBlur(rng.normal(0, 1, (S, S)).astype(np.float32), (0, 0), 1.5)
        img = ((f + rough * 255 * n / n.std()) > 127).astype(np.uint8) * 255
        n_lab, lab, st, _ = cv2.connectedComponentsWithStats(img)
        if n_lab > 1:
            img = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8) * 255   # เก็บชิ้นใหญ่สุด
    else:
        img = (img > 127).astype(np.uint8) * 255
    return img


def make_shapes():
    def batch(n_per, seed, rough_range):
        rng = np.random.default_rng(seed)
        X, y = [], []
        for ci, kind in enumerate(SHAPES):
            for _ in range(n_per):
                X.append(shape_image(kind, rng, rng.uniform(*rough_range)))
                y.append(ci)
        return np.array(X), np.array(y)
    Xtr, ytr = batch(120, 11, (0.0, 0.04))
    Xte, yte = batch(50, 22, (0.0, 0.04))
    Xro, yro = batch(50, 33, (0.10, 0.16))
    np.savez_compressed(os.path.join(OUT, "shapes.npz"), X_train=Xtr, y_train=ytr, X_test=Xte, y_test=yte,
                        X_rough=Xro, y_rough=yro, classes=np.array(SHAPES))
    rows = []
    for X, y in ((Xtr, ytr), (Xte, yte), (Xro, yro)):
        rows.append(np.hstack([np.pad(X[y == c][i], 2, constant_values=90) for c in range(5) for i in range(3)]))
    cv2.imwrite(os.path.join(OUT, "shapes_preview.png"), np.vstack(rows))
    print("shapes.npz", Xtr.shape, Xte.shape, Xro.shape)


# ---------------------------------------------------------------- ตัวอักษรของขั้นที่ 10
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
GLYPH_FONTS = [TLWG + "Loma.otf", TLWG + "Loma-Bold.otf", TLWG + "Loma-Oblique.otf",
               "/usr/share/fonts/truetype/freefont/FreeSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
G = 32


def glyph_box(mask):
    ys, xs = np.nonzero(mask)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def normalize_glyph(mask):
    """ตัดกรอบของตัวอักษร ย่อให้ด้านยาวเท่ากับ 24 พิกเซลโดยคงสัดส่วน แล้ววางกลางภาพ 32x32 (ตัวอักษร 255 พื้น 0)"""
    x0, y0, x1, y1 = glyph_box(mask)
    crop = (mask[y0:y1, x0:x1] > 0).astype(np.uint8) * 255
    h, w = crop.shape
    s = 24.0 / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    small = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((G, G), np.uint8)
    oy, ox = (G - nh) // 2, (G - nw) // 2
    out[oy:oy + nh, ox:ox + nw] = small
    return out


def make_glyphs():
    rng = np.random.default_rng(303)
    X, y, meta, fid = [], [], [], []
    for fi, font_path in enumerate(GLYPH_FONTS):
        for rep in range(10):
            size = int(rng.integers(30, 57))
            font = ImageFont.truetype(font_path, size)
            canvas = (size * 3, size * 3)

            def draw(ch):
                im = Image.new("L", canvas, 0)
                ImageDraw.Draw(im).text((size, size), ch, font=font, fill=255)
                return np.array(im)
            top_d = glyph_box(draw("d") > 127)[1]                # ขอบบนของตัวที่มีหางบน
            base = glyph_box(draw("x") > 127)[3]                 # เส้นฐาน (ขอบล่างของ x)
            href = float(base - top_d)                           # ความสูงของบรรทัด
            for ci, ch in enumerate(CHARS):
                g = draw(ch).astype(np.float32)
                ang = rng.uniform(-4, 4)                         # เอียงเล็กน้อย
                M = cv2.getRotationMatrix2D((canvas[0] / 2, canvas[1] / 2), ang, 1.0)
                g = cv2.warpAffine(g, M, canvas)
                g = cv2.GaussianBlur(g, (0, 0), rng.uniform(0.3, 1.2))
                g = g + rng.normal(0, 12, g.shape)
                mask = (g > rng.uniform(95, 160)).astype(np.uint8)        # ระดับตัดต่างกัน → เส้นหนาบางต่างกัน
                n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
                keep = np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 8])
                x0, y0, x1, y1 = glyph_box(keep)
                X.append(normalize_glyph(keep)); y.append(ci); fid.append(fi)
                meta.append(((y1 - y0) / href, (x1 - x0) / href, (y1 - base) / href))
    X, y, meta = np.array(X), np.array(y), np.array(meta, np.float32)
    fid = np.array(fid)
    np.savez_compressed(os.path.join(OUT, "glyphs.npz"), X=X, y=y, meta=meta, font=fid, chars=np.array(list(CHARS)),
                        fonts=np.array([os.path.basename(f) for f in GLYPH_FONTS]))
    rows = [np.hstack([np.pad(X[np.flatnonzero((y == c) & (fid == f))[0]], 1, constant_values=90) for c in range(0, 62, 3)]) for f in range(6)]
    cv2.imwrite(os.path.join(OUT, "glyphs_preview.png"), np.vstack(rows))
    print("glyphs.npz", X.shape, "classes:", len(CHARS))


# ---------------------------------------------------------------- ผิวและรอยร้าวของขั้นที่ 12
CS = 512


def surface(rng):
    """ผิวปกติ: สีพื้น 165 · ความสว่างที่เปลี่ยนช้า ๆ · รูพรุนสีเข้มกระจาย · noise ละเอียด"""
    low = cv2.GaussianBlur(rng.normal(0, 1, (CS, CS)).astype(np.float32), (0, 0), 45)
    img = 165 + 22 * low / low.std()
    ys, xs = np.mgrid[0:CS, 0:CS]
    img += 18 * (xs / CS - 0.5) * rng.choice([-1, 1]) + 12 * (ys / CS - 0.5)
    pores = np.zeros((CS, CS), np.float32)
    for _ in range(260):
        x, y = rng.integers(3, CS - 3, 2)
        cv2.circle(pores, (int(x), int(y)), int(rng.integers(1, 3)), float(rng.uniform(14, 34)), -1)
    img -= cv2.GaussianBlur(pores, (0, 0), 0.8)
    return img + rng.normal(0, 4.0, (CS, CS))


def add_cracks(img, rng):
    """เพิ่มรอยร้าว 3 เส้น: เส้นเดินสุ่มกว้าง 1 พิกเซล เข้มกว่าผิว 16-30 ระดับ · คืนภาพและเฉลย"""
    gt = np.zeros((CS, CS), np.uint8)
    dark = np.zeros((CS, CS), np.float32)
    for _ in range(3):
        p = rng.uniform(60, CS - 60, 2)
        ang = rng.uniform(0, 2 * np.pi)
        pts = [p.copy()]
        for _ in range(int(rng.integers(18, 34))):
            ang += rng.normal(0, 0.35)
            p = p + 11 * np.array([np.cos(ang), np.sin(ang)])
            if not (8 < p[0] < CS - 8 and 8 < p[1] < CS - 8):
                break
            pts.append(p.copy())
        poly = np.round(np.array(pts)).astype(np.int32).reshape(-1, 1, 2)
        one = np.zeros((CS, CS), np.uint8)
        cv2.polylines(one, [poly], False, 255, 1)
        gt |= one
        dark = np.maximum(dark, (one > 0) * float(rng.uniform(16, 30)))
    out = img - 1.9 * cv2.GaussianBlur(dark, (0, 0), 0.7)
    return out, gt


def make_cracks():
    d = os.path.join(OUT, "crack")
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(1212)
    for k in range(1, 5):
        cv2.imwrite(os.path.join(d, f"normal_{k}.png"), np.clip(surface(rng), 0, 255).astype(np.uint8))
    total = 0
    for k in range(1, 5):
        img, gt = add_cracks(surface(rng), rng)
        cv2.imwrite(os.path.join(d, f"test_{k}.png"), np.clip(img, 0, 255).astype(np.uint8))
        cv2.imwrite(os.path.join(d, f"test_{k}_gt.png"), gt)
        total += int((gt > 0).sum())
    print("crack: 4 normal + 4 test · crack pixels:", total)


# ---------------------------------------------------------------- โจทย์ท้าทาย: ป้ายที่ถูกหมุน
LABEL_LINES = ["Parcel 48217 Zone B7", "Lot 2569 Rack Q3 Row 14", "Net 1250 g Box 96 of 300", "Bangkok 10520 Thab Road"]
LW, LH, LABEL_ANGLE = 1000, 700, 17.0


def make_label():
    d = os.path.join(LAB, "challenge")
    gt = render(LABEL_LINES, FONT, 44, x0=215, y0=185, pitch=80, w=LW, h=LH)
    M = cv2.getRotationMatrix2D((LW / 2, LH / 2), LABEL_ANGLE, 1.0)              # หมุนทวนเข็ม 17 องศา
    rot = cv2.warpAffine(gt, M, (LW, LH), flags=cv2.INTER_LINEAR, borderValue=255)
    gt_rot = (rot > 127).astype(np.uint8) * 255
    ys, xs = np.mgrid[0:LH, 0:LW].astype(np.float64)
    light = (0.40 + 0.60 * np.exp(-((xs - 250) ** 2 + (ys - 200) ** 2) / (2 * 480 ** 2)))
    dd = (xs - LW / 2) * np.cos(np.deg2rad(-25)) + (ys - LH / 2) * np.sin(np.deg2rad(-25)) - 150
    light *= 1.0 - 0.5 / (1.0 + np.exp(-dd / 3.0))
    soft = cv2.GaussianBlur(rot.astype(np.float32), (0, 0), 0.6) / 255.0          # ขอบตัวอักษรนุ่มเหมือนภาพถ่าย
    base = 62 + (226 - 62) * soft
    noise = np.random.default_rng(1414).normal(0, 7, rot.shape)
    cv2.imwrite(os.path.join(d, "label_tilted.png"), np.clip(base * light + noise, 0, 255).astype(np.uint8))
    cv2.imwrite(os.path.join(d, "label_tilted_gt.png"), gt_rot)
    print("label_tilted.png", (LH, LW), "chars:", sum(len(s.replace(' ', '')) for s in LABEL_LINES))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    make_page()
    make_train_pages()
    make_shapes()
    make_glyphs()
    make_cracks()
    make_label()
