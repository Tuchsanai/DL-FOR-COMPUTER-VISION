## แอปพลิเคชัน 6 — นับนิ้วมือจากรูปทรงของมือ

> **โจทย์:** ถ้าเราลากเส้นตามขอบมือ จะใช้ร่องระหว่างนิ้วนับนิ้วที่กางได้เมื่อใด? ให้ทำเครื่องหมายร่องที่นับบนภาพลายเส้น `hand.jpg` แล้วเปรียบเทียบผลกับภาพถ่ายมือที่แตะกันใน `hand00.jpg` โดยใช้ปลายนิ้วที่แยกเห็นได้ในต้นฉบับเป็นค่าอ้างอิง

Notebook: [notebooks/app6_finger_count.ipynb](notebooks/app6_finger_count.ipynb) · สไลด์: {{deck.app6_link}}

**แผนที่ของบท** (จับคู่หัวข้อของเอกสารนี้กับหัวข้อในโน้ตบุ๊ก)

| หัวข้อ | หัวข้อในโน้ตบุ๊ก | สิ่งที่ได้เห็นเมื่อรัน | ฟังก์ชันหลัก |
|---|---|---|---|
| A6.0 เตรียมภาพ | `## A6.0 เตรียมเครื่องมือ` | ภาพลายเส้นและภาพถ่ายในสีที่ถูกต้อง | `cv2.imread`, `cv2.cvtColor` |
| ลำดับงานใน A6.0 | `### ภาพรวมของ pipeline` | ขั้นตอนจาก mask ของมือไปถึงการนับร่องระหว่างนิ้ว | — |
| A6.1 เติมภาพลายเส้น | `## A6.1 ขั้นที่ 1 สร้าง mask ทึบจากภาพลายเส้น` | เส้นขาวและบริเวณมือที่เติมทึบ | `cv2.threshold`, `cv2.drawContours` |
| A6.2 วัดพื้นที่มือ | `## A6.2 ขั้นที่ 2 เลือก contour ของมือและวัดพื้นที่` | จำนวนพิกเซลขาวเทียบกับพื้นที่ภายในขอบ | `cv2.countNonZero`, `cv2.contourArea` |
| A6.3 วัดรอยเว้า | `## A6.3 ขั้นที่ 3 หา convex hull และวัดรอยเว้า` | กรอบนูนที่พาดข้ามร่องและตำแหน่งเว้าบนขอบมือ | `cv2.convexHull`, `cv2.convexityDefects` |
| A6.4 คัดร่องนิ้ว | `## A6.4 ขั้นที่ 4 กรองรอยเว้าแล้วนับนิ้ว` | มุมที่ก้นร่องและจำนวนนิ้วที่ประมาณได้ | `angle_deg`, `accepted_valleys` |
| A6.5 แยกสีผิว | `## A6.5 ใช้สีสร้าง mask สำหรับภาพถ่าย` | บริเวณที่แต่ละช่วงสีเลือกได้จากภาพเดียวกัน | `cv2.inRange`, `cv2.morphologyEx` |
| A6.6 เทียบกับต้นฉบับ | `## A6.6 สรุปผลลัพธ์เทียบกับการนับด้วยตา` | ผลประมาณของทั้งสองภาพเทียบกับปลายนิ้วที่เห็น | `finger_estimate` |
| A6.7 ทดลองตัดขั้น | `## A6.7 ผลของการตัดแต่ละขั้น` | ผลเมื่อเปลี่ยนเกณฑ์กรองหรือเว้นการเตรียมภาพบางขั้น | `estimate_from_mask` |
| A6.8 ตรวจกรณีล้มเหลว | `## A6.8 กรณีที่วิธีนี้ล้มเหลว` | ขอบรูในภาพถ่ายและผลของท่ามือสังเคราะห์ | `cv2.findContours`, `estimate_from_mask` |
| ข้อผิดพลาดที่พบบ่อย | `## ข้อผิดพลาดที่พบบ่อย` | ตรวจดัชนี hull หน่วยความลึก และวิธีวัดพื้นที่ | — |
| ตัวอย่างเต็ม | `## ตัวอย่างเต็ม: pipeline ทั้งหมดในฟังก์ชันเดียว` | จำนวนนิ้วที่ประมาณได้จากภาพมือทั้งสอง | `count_fingers` |
| โจทย์ท้ายบท | `## โจทย์ท้ายบท` | ทดลองแยกท่ามือและแยกมือที่แตะกัน | — |
| บันทึกสำหรับผู้สอน | `## (สำหรับผู้สอน) บันทึกตัวเลขผลการทดลอง` | ไฟล์ JSON ที่เก็บผลการทดลองของบท | `json.dump` |

### A6.0 เตรียมเครื่องมือ

รันจากโฟลเดอร์ `notebooks` โดยอ่านภาพจาก `IMAGE_DIR` บันทึกภาพผลใน `OUTPUT_DIR` และเขียนตัวเลขลง `RESULT_FILE` ฟังก์ชัน `show` จัดภาพเทียบกันและสลับช่องสี BGR เป็น RGB ก่อนแสดงภาพสี สำหรับภาพช่องเดียวใช้ `cmap` และ `vmax` กำหนดมาตราสี ระบุ `save` เพื่อบันทึกภาพ

```python
import os
import math

import cv2
import numpy as np

IMAGE_DIR = "../../images"

def read_image(filename):
    path = os.path.join(IMAGE_DIR, filename)
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"อ่านภาพจาก {path} ไม่สำเร็จ")
    return img


drawing = read_image("hand.jpg")
photo = read_image("hand00.jpg")
```

ภาพลายเส้นในโน้ตบุ๊กแสดงปลายนิ้วที่กางแยกกัน ส่วนภาพถ่ายมีปลายนิ้วของมือข้างหนึ่งแตะข้อมืออีกข้าง ให้สังเกตว่าช่องระหว่างนิ้วใดเปิดออกถึงพื้นหลัง

#### ภาพรวมของ pipeline

แต่ละขั้นใช้ผลจากขั้นก่อนหน้า

1. สร้าง **mask** หรือภาพที่ระบุบริเวณมือด้วยพิกเซลขาวบนพื้นดำ
2. เลือก **contour** หรือชุดจุดที่เรียงตามขอบนอกของมือ
3. หา **convex hull** หรือกรอบนูนเล็กที่สุดที่ล้อม contour แล้ววัด **convexity defect** หรือรอยที่ขอบมือเว้าเข้าจากกรอบนั้น
4. เลือกรอยเว้าที่ลึกและแคบพอจะเป็นร่องระหว่างนิ้ว แล้วใช้จำนวนร่องประมาณจำนวนนิ้ว

ภาพลายเส้นใช้ความเข้มสร้าง mask ส่วนภาพถ่ายใช้สีผิว เมื่อได้ mask แล้วจึงใช้ขั้นที่ 2–4 ร่วมกัน

### A6.1 ขั้นที่ 1 สร้าง mask ทึบจากภาพลายเส้น

เริ่มจากแยกเส้นสีเข้มออกจากพื้นขาว แปลงภาพเป็นระดับเทา (บทที่ 4) ให้ $g$ เป็นความเข้มของพิกเซล ตั้งแต่ 0 (ดำ) ถึง 255 (ขาว) การทำ threshold แบบกลับค่าในบทที่ 9 ให้ค่า $\mathrm{outline}(g)$ ตามสูตร

$$\mathrm{outline}(g)=\begin{cases}255 & g\le 200\\0 & g>200\end{cases} \tag{A6.1}$$

ที่รอยต่อ $g=200$ จึงให้เส้นสีขาว ส่วน $g=201$ ให้พื้นสีดำ ขั้นต่อไปใช้ `findContours` โหมด `RETR_EXTERNAL` เพื่อหาเฉพาะขอบนอก และ `CHAIN_APPROX_SIMPLE` เพื่อเก็บเฉพาะจุดปลายของช่วงตรง (บทที่ 13) ฟังก์ชัน `largest_contour` เลือกขอบที่ `contourArea` วัดพื้นที่ได้มากที่สุด แล้ว `drawContours` ระบายด้านในของขอบนั้นด้วยสีขาวบนภาพดำเมื่อกำหนด `thickness=-1`

```python
threshold_value = 200

def largest_contour(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("ไม่พบ contour ภายนอกใน mask ที่ส่งมา")
    return max(contours, key=cv2.contourArea)


gray = cv2.cvtColor(drawing, cv2.COLOR_BGR2GRAY)
_, outline = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY_INV)  # สูตร (A6.1)
drawing_mask = np.zeros_like(gray)
cv2.drawContours(drawing_mask, [largest_contour(outline)], -1, 255, thickness=-1)
```

ในภาพที่โน้ตบุ๊กแสดง แผงกลางยังเห็นฝ่ามือสีดำภายในเส้นขาวบาง ส่วนแผงขวาหลังระบายทึบเห็นฝ่ามือกับนิ้วเป็นบริเวณขาวต่อกัน ช่องเปิดระหว่างนิ้วยังเป็นสีดำ

### A6.2 ขั้นที่ 2 เลือก contour ของมือและวัดพื้นที่

หา contour บน mask ทึบอีกครั้งเพื่อเลือกขอบที่จะใช้วัดรูปทรง ขั้นนี้ใช้ได้กับทั้งสองชนิดภาพ ส่วนการหาขอบใน A6.1 ใช้เฉพาะตอนเลือกเส้นที่จะระบาย

`cv2.countNonZero` นับพิกเซลที่มีค่าไม่เป็นศูนย์ รวมพิกเซลขาวบนขอบด้วย (บทที่ 4 หัวข้อ 4.4) ส่วน `cv2.contourArea` วัดพื้นที่ของรูปหลายเหลี่ยมที่เชื่อมพิกัดจุดบนขอบ หน่วยเป็น px²

ลองใช้สี่เหลี่ยมขาวเต็ม $3\times3$ พิกเซล จะนับพิกเซลขาวได้ $3\times3=9$ พิกเซล แต่จากศูนย์กลางพิกเซลแรกถึงพิกเซลสุดท้ายยาวด้านละ $3-1=2$ พิกเซล พื้นที่ contour จึงเท่ากับ $2\times2=4$ px²

```python
square = np.full((3, 3), 255, dtype=np.uint8)
print("Square:", cv2.countNonZero(square), "white pixels, side =", square.shape[0] - 1,
      "px, contour area =", cv2.contourArea(largest_contour(square)), "px²")

drawing_contour = largest_contour(drawing_mask)
drawing_area = cv2.contourArea(drawing_contour)
drawing_pixels = cv2.countNonZero(drawing_mask)
```

ผลของสี่เหลี่ยมตรงกับที่คำนวณไว้ สำหรับ `hand.jpg` โน้ตบุ๊กแสดงเส้นเขียวที่ตามขอบมือเข้าไปถึงร่องระหว่างนิ้ว วัดได้ {{app6.hand_mask_px:,d}} พิกเซลขาว และพื้นที่ contour {{app6.hand_area_px:,.1f}} px² การเลือกขอบมือใช้พื้นที่รูปหลายเหลี่ยม ส่วนการวัดว่ามีกี่พิกเซลใน mask ใช้จำนวนพิกเซลขาว

### A6.3 ขั้นที่ 3 หา convex hull และวัดรอยเว้า

นึกถึงหนังยางที่รัดรอบมือที่กางนิ้ว เส้นของ convex hull พาดข้ามร่องระหว่างนิ้ว เราวัดความเว้าได้จากระยะที่ขอบมือถอยเข้าไปจากเส้นพาดนั้น

`cv2.convexHull` คืนพิกัดสำหรับวาดเมื่อกำหนด `returnPoints=True` ส่วน `returnPoints=False` คืนดัชนีจุดใน contour เดิมสำหรับส่งให้ `cv2.convexityDefects` แต่ละรอยเว้ามีดัชนี `start`, `end` ของปลายเส้นพาด ดัชนี `far` ของจุดขอบที่ไกลจากเส้นพาดที่สุด และความลึกจำนวนเต็ม $d$ โค้ดจัดข้อมูลเป็นแถวละสี่ค่าด้วย `reshape(-1, 4)`

OpenCV เก็บ $d$ ในหน่วย $1/256$ พิกเซล จึงแปลงเป็นความลึก $\mathrm{depth}$ ในหน่วยพิกเซลได้ดังนี้

$$\mathrm{depth}=\frac{d}{256}\quad\text{(px)} \tag{A6.2}$$

ตัวอย่าง $d=25600$ ให้ความลึก $25600/256=100$ พิกเซล

```python
def depth_px(d):
    return d / 256.0  # สูตร (A6.2)


def defect_rows(contour):
    hull_indices = cv2.convexHull(contour, returnPoints=False)
    defects = cv2.convexityDefects(contour, hull_indices)
    if defects is None:
        return np.empty((0, 4), dtype=int)
    return defects.reshape(-1, 4)

drawing_hull = cv2.convexHull(drawing_contour, returnPoints=True)
drawing_rows = defect_rows(drawing_contour)
```

![ขอบมือ กรอบนูน และจุดเว้าดิบของภาพลายเส้น](images/results/app6_contour_and_hull.png)

เทียบแผงกลางกับแผงขวา เส้นเขียวลงไปตามร่องนิ้ว ส่วนเส้นน้ำเงินพาดข้ามร่อง จุดแดงแสดงรอยเว้าดิบ {{app6.hand_raw_defects}} จุด บางจุดอยู่ตามปลายนิ้วและข้อมือ จึงต้องตรวจรูปทรงรอบจุด `far` ก่อนนับเป็นร่องนิ้ว

### A6.4 ขั้นที่ 4 กรองรอยเว้าแล้วนับนิ้ว

รอยหยักตื้นที่ปลายนิ้วกับรอยเว้าลึกแต่กว้างที่ข้อมือต้องใช้คนละเกณฑ์ในการคัดออก ให้ $a$ เป็นระยะจาก `start` ถึง `end` และ $b,c$ เป็นระยะจาก `far` ถึง `start` และ `end` ตามลำดับ วัดระยะเส้นตรงด้วย `math.dist` มุม $\gamma$ ที่ก้นร่อง `far` อยู่ตรงข้ามด้าน $a$

จากกฎของโคไซน์ $a^2=b^2+c^2-2bc\cos\gamma$ ให้ $u$ เป็นค่าโคไซน์ที่คำนวณจากด้านทั้งสาม ใช้ `clip` จำกัดค่าให้อยู่ในช่วง $[-1,1]$ ก่อนหาอาร์กโคไซน์เพื่อรองรับความคลาดเคลื่อนจากเลขทศนิยม แล้วแปลงเรเดียนเป็นองศา ถ้า $b$ หรือ $c$ เป็นศูนย์ ให้ข้ามจุดนั้นเพื่อเลี่ยงการหารด้วยศูนย์

$$u=\frac{b^2+c^2-a^2}{2bc},\qquad
\gamma=\frac{180^\circ}{\pi}\arccos(\operatorname{clip}(u,-1,1)) \tag{A6.3}$$

สำหรับภาพขนาดนี้ รับร่องเมื่อ $\gamma<90^\circ$ **และ** $\mathrm{depth}>20$ พิกเซล การวัดมุมเป็นเกณฑ์ที่แอปนี้เพิ่มจากบทที่ 13 ถ้านิ้วของมือเดียวกางเรียงกัน นิ้วที่อยู่ติดกันแต่ละคู่มีร่องคั่นหนึ่งร่อง ให้ $V$ เป็นจำนวนร่องที่ผ่านเกณฑ์ และ $F$ เป็นจำนวนนิ้วที่ประมาณได้

$$F=V+1 \tag{A6.4}$$

ลองใช้ `start` $=(100,50)$, `end` $=(140,50)$, `far` $=(120,150)$ และ $d=25600$ จะได้ $a=40$ และ $b=c=\sqrt{20^2+100^2}=\sqrt{10400}$ พิกเซล แทนค่าเต็มก่อนปัดเศษได้ $u=(10400+10400-1600)/20800=19200/20800$ จึงได้ $\gamma\approx22.6^\circ$ และความลึก $100$ พิกเซล ถ้าทั้งมือมีร่องที่ผ่านเช่นนี้เพียงร่องเดียว จะได้ $F=1+1=2$ นิ้ว

`measure_defects` วัดมุมและความลึกของแต่ละรอยเว้า แล้ว `accepted_valleys` เก็บจุดที่ผ่านทั้งสองเกณฑ์

```python
def angle_deg(a, b, c):
    if b * c == 0:
        return None
    u = (b**2 + c**2 - a**2) / (2 * b * c)  # สูตร (A6.3)
    gamma = math.degrees(math.acos(np.clip(u, -1.0, 1.0)))  # สูตร (A6.3)
    return gamma


def finger_estimate(V):
    return V + 1  # สูตร (A6.4)


angle_limit = 90.0
depth_limit = 20.0
```

เมื่อได้ดัชนีของแต่ละรอยเว้าแล้ว ใช้ดัชนีอ่านพิกัดทั้งสามจาก contour เพื่อวัดมุมและความลึก จากนั้นนับร่องที่ผ่านเกณฑ์

```python
def measure_defects(contour, rows):
    measurements = []
    for start_index, end_index, far_index, d in rows:
        start = tuple(contour[start_index, 0])
        end = tuple(contour[end_index, 0])
        far = tuple(contour[far_index, 0])
        a = math.dist(start, end)
        b = math.dist(far, start)
        c = math.dist(far, end)
        gamma = angle_deg(a, b, c)
        if gamma is not None:
            measurements.append(dict(angle=gamma, depth=depth_px(d), start=start, end=end, far=far))
    return measurements


def accepted_valleys(measurements):
    return [point for point in measurements
            if point["angle"] < angle_limit and point["depth"] > depth_limit]


drawing_points = measure_defects(drawing_contour, drawing_rows)
drawing_valleys = accepted_valleys(drawing_points)
drawing_estimate = finger_estimate(len(drawing_valleys))
```

![ร่องระหว่างนิ้วที่ผ่านเกณฑ์บนภาพลายเส้น](images/results/app6_finger_count_result.png)

แผงซ้ายเป็นมือทั้งมือ แผงกลางขยายก้นร่อง จุดแดงและป้ายองศาบอกตำแหน่งและมุมที่วัด แผงขวาขยายร่องหนึ่ง ด้านสีน้ำเงิน $a$ เชื่อมปลายร่อง ส่วนด้านสีส้ม $b,c$ เชื่อมปลายแต่ละด้านกับจุดแดงที่มุม $\gamma$ ร่องที่ผ่านมีมุม {{app6.hand_min_defect_angle_deg:.1f}}–{{app6.hand_max_defect_angle_deg:.1f}} องศา ลึก {{app6.hand_min_defect_depth_px:.1f}}–{{app6.hand_max_defect_depth_px:.1f}} พิกเซล จึงนับได้ $F={{app6.hand_valid_defects}}+1={{app6.hand_fingers_est}}$ นิ้ว ตรงกับปลายนิ้วที่เห็น

### A6.5 ใช้สีสร้าง mask สำหรับภาพถ่าย

ภาพถ่ายมีมือและแขนสีใกล้กันบนพื้นเทา เราจึงเปลี่ยนขั้นสร้าง mask มาทดลองเลือกพิกเซลจากช่วงสี ในระบบ YCrCb ช่อง $Y$ แทนความสว่าง ส่วน $Cr$ และ $Cb$ แทนความต่างสีแดงและความต่างสีน้ำเงิน ในระบบ HSV ช่อง $H,S,V$ แทนโทนสี ความอิ่มตัว และความสว่างตามลำดับ (บทที่ 4) สำหรับภาพ 8 บิตใน OpenCV โทนสี $H$ อยู่ในช่วง 0–179

`inRange` ให้ค่า 255 เมื่อทุกช่องอยู่ในช่วงที่กำหนดรวมค่าปลายทั้งสอง มิฉะนั้นให้ 0 สำหรับช่วง YCrCb จาก $(0,133,77)$ ถึง $(255,173,127)$ พิกเซล $(120,150,100)$ จึงให้ 255 แต่เมื่อเปลี่ยน $Cr$ เป็น 132 จะได้ 0 ส่วนช่วง HSV ที่ทดลองกับภาพนี้คือ $(0,30,60)$ ถึง $(20,150,255)$

ทำความสะอาด mask ทั้งสองแบบด้วย kernel หรือแบบรูปเพื่อนบ้านรูปวงรีขนาด $7\times7$ พิกเซลเหมือนกัน ขั้น closing ขยายส่วนขาวแล้วหดกลับเพื่อปิดช่องเล็ก ขั้น opening หดส่วนขาวแล้วขยายกลับเพื่อลดเศษขาวเล็ก ๆ (บทที่ 12) สุดท้าย `bitwise_and` คัดสีต้นฉบับเฉพาะบริเวณที่ mask อนุญาต (บทที่ 8)

```python
skin_lower = (0, 133, 77)
skin_upper = (255, 173, 127)

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def clean_mask(mask):
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)


ycrcb = cv2.cvtColor(photo, cv2.COLOR_BGR2YCrCb)
ycrcb_raw = cv2.inRange(ycrcb, skin_lower, skin_upper)
photo_mask = clean_mask(ycrcb_raw)
hsv = cv2.cvtColor(photo, cv2.COLOR_BGR2HSV)
hsv_mask = clean_mask(cv2.inRange(hsv, (0, 30, 60), (20, 150, 255)))
ycrcb_pixels = cv2.countNonZero(photo_mask)
hsv_pixels = cv2.countNonZero(hsv_mask)
skin = cv2.bitwise_and(photo, photo, mask=photo_mask)
```

![mask จากช่วงสี YCrCb ก่อนและหลังทำความสะอาด เทียบกับ HSV และผิวที่เลือกได้](images/results/app6_skin_segmentation.png)

แผงซ้ายเป็น mask จาก YCrCb ก่อนทำความสะอาด ดูช่องดำที่แทรกในฝ่ามือของแผง Clean HSV แล้วเทียบกับตำแหน่งเดียวกันใน Clean YCrCb หลังทำความสะอาด HSV เลือกได้ {{app6.hand00_hsv_skin_px:,d}} พิกเซล ส่วน YCrCb เลือกได้ {{app6.hand00_ycrcb_skin_px:,d}} พิกเซล แผง Selected skin แสดงว่าส่วนผิวที่ช่วง YCrCb นี้เลือกได้ยังรวมแขนและบริเวณที่มือแตะกันไว้ด้วย

### A6.6 สรุปผลลัพธ์เทียบกับการนับด้วยตา

นำ mask ที่ทำความสะอาดแล้วจาก YCrCb เข้าไปวัดด้วยขั้นที่ 2–4 เหมือนภาพลายเส้น เมื่อตรวจผลด้วยตา ให้นับเฉพาะปลายนิ้วที่แยกเห็นในต้นฉบับ สำหรับภาพถ่ายให้นับที่มือล่างและมือบนแล้วรวมกัน ส่วนโปรแกรมใช้ร่องที่ผ่านบนขอบนอกที่เลือกเพียงขอบเดียว

```python
photo_contour = largest_contour(photo_mask)
photo_area = cv2.contourArea(photo_contour)
photo_rows = defect_rows(photo_contour)
photo_points = measure_defects(photo_contour, photo_rows)
photo_valleys = accepted_valleys(photo_points)
photo_estimate = finger_estimate(len(photo_valleys))
```

| ภาพ | ผลเทียบกับปลายนิ้วที่นับด้วยตา | พื้นที่ contour (px²) | รอยเว้าดิบ | ร่องที่ผ่าน | มุมที่ผ่าน (°) | ความลึกที่ผ่าน (px) | ค่าประมาณ (นิ้ว) |
|---|---|---:|---:|---:|---:|---:|---:|
| `hand.jpg` | ตรงกับจำนวนปลายนิ้วที่เห็น | {{app6.hand_area_px:,.1f}} | {{app6.hand_raw_defects}} | {{app6.hand_valid_defects}} | {{app6.hand_min_defect_angle_deg:.1f}}–{{app6.hand_max_defect_angle_deg:.1f}} | {{app6.hand_min_defect_depth_px:.1f}}–{{app6.hand_max_defect_depth_px:.1f}} | {{app6.hand_fingers_est}} |
| `hand00.jpg` | ต่ำกว่าจำนวนปลายนิ้วที่เห็นรวมกันทั้งสองมือ | {{app6.hand00_contour_area_px:,.1f}} | {{app6.hand00_raw_defects}} | {{app6.hand00_valid_defects}} | — | — | {{app6.hand00_fingers_est}} |

ขีดในตารางหมายถึงไม่มีร่องที่ผ่านให้วัดช่วงมุมและความลึก ภาพถ่ายมีปลายนิ้วให้เห็นหลายปลาย แต่ไม่มีรอยเว้าบนขอบนอกที่ผ่านทั้งสองเกณฑ์ สูตร (A6.4) จึงให้ค่าต่ำกว่าที่เห็น

### A6.7 ผลของการตัดแต่ละขั้น

ถ้าต้องการรู้ว่ามุมหรือความลึกช่วยคัดรอยเว้าใดออก ให้ตรึง mask และรอยเว้าของภาพลายเส้นไว้ แล้วเปลี่ยนเฉพาะเงื่อนไขที่ใช้รับรอยเว้า ทุกกรณีใช้สูตร (A6.4) แปลงจำนวนร่องเป็นจำนวนนิ้วเหมือนกัน

```python
depth_only = [point for point in drawing_points if point["depth"] > depth_limit]
angle_only = [point for point in drawing_points if point["angle"] < angle_limit]
unfiltered_estimate = finger_estimate(len(drawing_rows))
```

| เกณฑ์ที่ใช้กับภาพลายเส้น | จำนวนนิ้วที่ประมาณได้ |
|---|---:|
| มุมและความลึก | {{app6.hand_fingers_est}} |
| ความลึกอย่างเดียว | {{app6.hand_depth_only_fingers}} |
| มุมอย่างเดียว | {{app6.hand_angle_only_fingers}} |
| รับรอยเว้าดิบทั้งหมด | {{app6.hand_fail_unfiltered_fingers}} |

![ผลนับนิ้วเมื่อเปลี่ยนเกณฑ์ที่ใช้กรองรอยเว้า](images/results/app6_ablation.png)

อ่านแท่งจากบนลงล่างตามลำดับในตาราง สำหรับภาพนี้ การใช้ความลึกอย่างเดียวนับรอยเว้าลึกที่เปิดกว้างเพิ่มเข้ามา ส่วนการใช้มุมอย่างเดียวยังได้ผลเท่ากับการใช้ทั้งสองเกณฑ์ หากใช้รอยเว้าดิบทั้งหมดจะได้ {{app6.hand_raw_defects}} + 1 = {{app6.hand_fail_unfiltered_fingers}} นิ้ว

อีกการทดลองหนึ่งเปลี่ยนเฉพาะ mask โดยให้ `estimate_from_mask` เลือกขอบ วัดรอยเว้า และนับด้วยเกณฑ์เดิม

```python
def estimate_from_mask(mask):
    contour = largest_contour(mask)
    points = measure_defects(contour, defect_rows(contour))
    return finger_estimate(len(accepted_valleys(points)))


outline_estimate = estimate_from_mask(outline)
raw_skin_estimate = estimate_from_mask(ycrcb_raw)
```

| ภาพ | เตรียม mask ครบ (นิ้ว) | เว้นขั้นที่ระบุ (นิ้ว) | ผลต่อจำนวนพิกเซลขาวเมื่อเว้นขั้น |
|---|---:|---:|---|
| ภาพลายเส้น | {{app6.hand_fingers_est}} | {{app6.hand_outline_only_fingers}} | เมื่อเว้นการระบายทึบ เหลือเฉพาะเส้นขาว จำนวนพิกเซลขาวจึงลดลง |
| ภาพถ่าย | {{app6.hand00_fingers_est}} | {{app6.hand00_without_cleanup_fingers}} | เมื่อเว้น closing และ opening จำนวนพิกเซลขาวลดลงเล็กน้อย |

แม้จำนวนพิกเซลขาวเปลี่ยน ผลนับของแต่ละภาพยังเท่าเดิม ภาพลายเส้นยังมีขอบนอกล้อมมือ ส่วนขั้นที่ 2 และ 3 สร้างข้อมูลให้ขั้นถัดไป ถ้าเว้นการหา contour จะไม่มีขอบสำหรับหา hull และถ้าเว้นการหารอยเว้าจะไม่มีจุดให้กรอง

### A6.8 กรณีที่วิธีนี้ล้มเหลว

ในภาพถ่าย ช่องระหว่างนิ้วอาจกลายเป็นรูเมื่อปลายนิ้วแตะข้อมืออีกข้าง โหมด `RETR_EXTERNAL` ตามเฉพาะขอบนอก รูจึงยังอยู่ใน mask และดูได้ด้วย `RETR_CCOMP` ซึ่งแยกขอบนอกกับขอบรูเป็นสองระดับ

สำหรับ contour ลำดับ $i$ ค่า `hierarchy[0][i]` เก็บดัชนีตัวถัดไป ตัวก่อนหน้า ลูกตัวแรก และแม่ตามลำดับ ค่า $-1$ หมายถึงไม่มีญาติในตำแหน่งนั้น ขอบรูจึงเลือกได้จากสมาชิก `[3]` ที่ต่างจาก $-1$ แยกรูตามพื้นที่ที่ขอบรูล้อมไว้ โดยใช้ $1000$ px² เป็นเกณฑ์เฉพาะภาพนี้ เช่น $999.5$ px² อยู่กลุ่มเล็ก ส่วน $1000$ px² อยู่กลุ่มใหญ่ ต้องดูตำแหน่งในภาพประกอบจึงจะบอกได้ว่ารูใดอยู่ระหว่างนิ้ว

ทดสอบข้อจำกัดอีกกรณีด้วย mask สังเคราะห์ ใช้วงกลมแทนกำปั้น และใช้วงกลมร่วมกับสี่เหลี่ยมแทนมือที่ชูนิ้วเดียว แล้วนับด้วยขั้นตอนเดิม

```python
large_hole_area = 1000.0

contours, hierarchy = cv2.findContours(photo_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
hole_contours = []
for i, contour in enumerate(contours):
    if hierarchy[0][i][3] != -1:
        hole_contours.append(contour)
hole_areas = sorted([cv2.contourArea(hole) for hole in hole_contours], reverse=True)
large_holes = sum(area >= large_hole_area for area in hole_areas)
small_holes = len(hole_areas) - large_holes

fist_mask = np.zeros((340, 300), dtype=np.uint8)
cv2.circle(fist_mask, (150, 200), 65, 255, thickness=-1)
one_finger_mask = np.zeros_like(fist_mask)
cv2.circle(one_finger_mask, (150, 225), 60, 255, thickness=-1)
cv2.rectangle(one_finger_mask, (132, 85), (168, 200), 255, thickness=-1)
cv2.circle(one_finger_mask, (150, 85), 18, 255, thickness=-1)


fist_estimate = estimate_from_mask(fist_mask)
one_finger_estimate = estimate_from_mask(one_finger_mask)
```

![ขอบรูและรอยเว้าของมือที่แตะกัน เทียบกับกำปั้นและมือที่ชูนิ้วเดียว](images/results/app6_failure_cases.png)

ในแผงซ้าย เส้นเหลืองล้อมรู {{app6.hand00_hole_count}} รู แบ่งเป็นรูใหญ่ {{app6.hand00_large_hole_count}} รูระหว่างนิ้วมือล่าง และรูเล็ก {{app6.hand00_small_hole_count}} รู ขอบนอกสีเขียวผ่านรอบกลุ่มมือและแขน พื้นที่ที่ขอบนี้ล้อมไว้ {{app6.hand00_contour_area_px:,.1f}} px² จึงครอบบริเวณรูด้วย ขณะที่พิกเซลขาว {{app6.hand00_ycrcb_skin_px:,d}} พิกเซลเว้นบริเวณรูไว้

จุดแดงบนขอบนอกคือรอยเว้าที่ลึกเกิน 20 พิกเซล มี {{app6.hand00_deep_defects_over_20px}} จุด มุมอยู่ระหว่าง {{app6.hand00_min_deep_angle_deg:.1f}} ถึง {{app6.hand00_max_deep_angle_deg:.1f}} องศา ทุกจุดจึงถูกคัดออกด้วยเกณฑ์มุม ส่วนแผงกลางรูปกำปั้นได้ {{app6.fail_zero_finger_est}} นิ้ว และแผงขวารูปชูนิ้วเดียวได้ {{app6.fail_one_finger_est}} นิ้ว ทั้งสองท่าไม่มีร่องระหว่างนิ้วให้แยกจากกันด้วยสูตร (A6.4)

### ฟังก์ชันของ OpenCV ที่ใช้ในบทนี้

| ฟังก์ชัน | ทำอะไร | พารามิเตอร์สำคัญ | ใช้ในหัวข้อ |
|---|---|---|---|
| `cv2.imread` | อ่านภาพสีเป็น BGR | เส้นทางไฟล์ภาพ | A6.0 |
| `cv2.cvtColor` | แปลงลำดับช่องหรือระบบสี | `COLOR_BGR2RGB`, `COLOR_BGR2GRAY`, `COLOR_BGR2YCrCb`, `COLOR_BGR2HSV` | A6.0, A6.1, A6.5 |
| `cv2.threshold` | เลือกพิกเซลที่ความเข้มต่ำกว่าหรือเท่ากับค่าแบ่ง | ค่าแบ่ง 200, ค่าสูงสุด 255, `THRESH_BINARY_INV` | A6.1 |
| `cv2.findContours` | ตามขอบนอกหรือค้นขอบรูภายในด้วย | `RETR_EXTERNAL` หรือ `RETR_CCOMP`, `CHAIN_APPROX_SIMPLE` | A6.1, A6.2, A6.6–A6.8 |
| `cv2.drawContours` | ระบายพื้นที่ภายในหรือวาดเส้นขอบ | รายการ contour, สี, `thickness=-1` สำหรับระบายทึบ | A6.1–A6.3, A6.8 |
| `cv2.contourArea` | วัดพื้นที่รูปหลายเหลี่ยมที่ขอบล้อมไว้ | contour ของขอบที่ต้องการวัด | A6.1, A6.2, A6.6–A6.8 |
| `cv2.countNonZero` | นับพิกเซลขาวใน mask | mask ช่องเดียว | A6.2, A6.5, A6.7 |
| `cv2.convexHull` | หาพิกัดกรอบนูนหรือดัชนีจุดบนกรอบ | `returnPoints` | A6.3, A6.6–A6.8 |
| `cv2.convexityDefects` | หารอยเว้าระหว่าง contour กับ hull | contour และดัชนีของ hull | A6.3, A6.6–A6.8 |
| `cv2.line`, `cv2.circle` | ลากด้านของร่องและทำจุดที่ก้นร่อง ส่วนป้ายมุมวางด้วย Matplotlib | พิกัดปลายเส้น ศูนย์กลางวงกลม และสี | A6.4 และใช้วงกลมใน A6.3, A6.8 |
| `cv2.inRange` | เลือกพิกเซลที่ทุกช่องอยู่ในช่วง | ขอบล่างและขอบบนตามลำดับช่องสี | A6.5 |
| `cv2.getStructuringElement` | สร้าง kernel สำหรับทำความสะอาด mask | `MORPH_ELLIPSE`, ขนาด `(7, 7)` | A6.5 |
| `cv2.morphologyEx` | ปิดช่องเล็กแล้วลดเศษขาว | `MORPH_CLOSE` ตามด้วย `MORPH_OPEN` และ kernel เดียวกัน | A6.5 |
| `cv2.bitwise_and` | คัดสีจากภาพต้นฉบับ | ภาพต้นฉบับทั้งสองอาร์กิวเมนต์และ `mask` | A6.5 |
| `cv2.rectangle` | วาดสี่เหลี่ยมเป็นส่วนของนิ้วในภาพสังเคราะห์ | พิกัดมุมตรงข้ามและ `thickness=-1` | A6.8 |

### ข้อผิดพลาดที่พบบ่อย

| อาการ | สาเหตุ | วิธีแก้ |
|---|---|---|
| `convexityDefects` จับคู่ hull กับ contour ไม่ได้ | ส่งพิกัดจุดบน hull เข้าไป | ใช้ `convexHull(contour, returnPoints=False)` เพื่อส่งดัชนีใน contour เดิม |
| เกณฑ์ความลึกคัดร่องผิด | เปรียบเทียบ $d$ โดยตรงกับเกณฑ์พิกเซล หรือปรับขนาดภาพแล้วใช้เกณฑ์เดิม | แปลงหน่วยตามสูตร (A6.2) และทบทวนเกณฑ์เมื่อขนาดภาพเปลี่ยน |
| พื้นที่ที่รายงานคลาดจากบริเวณที่ต้องการวัด | ใช้จำนวนพิกเซลขาวแทนพื้นที่ภายในขอบนอก | ตรวจรูภายใน mask แล้วเลือก `countNonZero` สำหรับจำนวนพิกเซลขาว หรือ `contourArea` สำหรับพื้นที่ที่ขอบล้อมไว้ |

### ตัวอย่างเต็ม: pipeline ทั้งหมดในฟังก์ชันเดียว

รันเซลล์นี้จากโฟลเดอร์โน้ตบุ๊กได้โดยลำพัง `count_fingers` รับชื่อไฟล์และชนิดภาพ ระบายภายในขอบนอกบน mask เดิมสำหรับ `drawing` หรือเลือกสีผิวและทำความสะอาด mask สำหรับ `photo` จากนั้นเลือกขอบที่มีพื้นที่มากที่สุดแล้วนับร่องที่ผ่านเกณฑ์มุมและความลึก

```python
import os
import math
import cv2
import numpy as np
IMAGE_DIR = "../../images"

def count_fingers(filename, kind, angle_limit=90.0, depth_limit=20.0):
    path = os.path.join(IMAGE_DIR, filename)
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"อ่านภาพจาก {path} ไม่สำเร็จ")
    if kind == "drawing":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
        edges, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(mask, edges, -1, 255, cv2.FILLED)
    elif kind == "photo":
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    else:
        raise ValueError("กรุณาระบุชนิดภาพเป็น drawing หรือ photo")
    edges, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not edges:
        raise ValueError("ไม่พบขอบมือใน mask")
    contour = max(edges, key=cv2.contourArea)
    indices = cv2.convexHull(contour, returnPoints=False)
    defects = cv2.convexityDefects(contour, indices)
    V = 0
    if defects is not None:
        for start_index, end_index, far_index, d in defects.reshape(-1, 4):
            start, end, far = contour[[start_index, end_index, far_index], 0]
            a = math.dist(start, end)
            b = math.dist(far, start)
            c = math.dist(far, end)
            if b * c > 0 and d / 256.0 > depth_limit:  # สูตร (A6.2)
                u = (b**2 + c**2 - a**2) / (2 * b * c)  # สูตร (A6.3)
                if math.degrees(math.acos(np.clip(u, -1, 1))) < angle_limit:
                    V += 1
    return V + 1  # สูตร (A6.4)

for filename, kind in [("hand.jpg", "drawing"), ("hand00.jpg", "photo")]:
    print(f"{filename}: {count_fingers(filename, kind)}")
```

ผลเมื่อใช้เกณฑ์เริ่มต้นตรงกับการรันทีละขั้น

```text
hand.jpg: {{app6.hand_fingers_est}}
hand00.jpg: {{app6.hand00_fingers_est}}
```

### โจทย์ท้ายบท

1. **ลองแยกกำปั้นจากมือที่ชูนิ้วเดียว** ใช้ mask สังเคราะห์ของ A6.8 วัด solidity ซึ่งเป็นพื้นที่ contour หารด้วยพื้นที่ hull และใช้ `boundingRect` จากบทที่ 13 วัดความสูงกับความกว้างของกรอบที่ล้อมมือ ค่าคู่ใดช่วยแยกสองท่านี้ได้?
2. **ลองแยกมือที่แตะกัน** บน mask ของ `hand00.jpg` ใช้ distance transform จากบทที่ 15 เพื่อหาระยะจากพิกเซลขาวถึงพื้นหลัง แล้วกำหนดจุดตั้งต้นให้ watershed ขยายบริเวณของแต่ละมือ วาด contour ใหม่เทียบกับต้นฉบับ ก่อนนับนิ้วแยกทีละมือ

### (สำหรับผู้สอน) บันทึกตัวเลขผลการทดลอง

เซลล์ท้ายเล่มรวบรวมผลจากทั้งสองภาพ การทดลองตัดขั้น และท่ามือสังเคราะห์ลงใน `../results/app6.json` โดยเก็บจำนวนเป็นจำนวนเต็ม และปัดค่ามุม ความลึก และพื้นที่เป็นทศนิยมไม่เกินสี่ตำแหน่ง

> **ลองรัน:** เปิด `notebooks/app6_finger_count.ipynb` แล้วรันตั้งแต่ A6.0 ถึง A6.8 ตามลำดับ จากนั้นรันตัวอย่างเต็มเพื่อเทียบผลกับ A6.6
