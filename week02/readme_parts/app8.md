## แอปพลิเคชัน 8 — ตรวจเส้นแบ่งเลนบนถนน

> **โจทย์:** จากภาพถนนมุมมองคนขับ จะวาดเส้นทับขอบถนนซ้าย ขอบถนนขวา และเส้นประกลางได้อย่างไร เมื่อนำวิธีที่ใช้กับถนนตรงใน `road_day.png` ไปใช้กับถนนใต้เงาไม้ใน `road_shadow.png` เส้นที่วาดยังตรงกับเครื่องหมายใดบ้าง

Notebook: [notebooks/app8_lane_lines.ipynb](notebooks/app8_lane_lines.ipynb) · สไลด์: {{deck.app8_link}}

**แผนที่ของบท**

| หัวข้อ | หัวข้อในโน้ตบุ๊ก | สิ่งที่ได้เห็นเมื่อรัน | ฟังก์ชันหลัก |
|---|---|---|---|
| A8.0 เตรียมเครื่องมือ | `## A8.0 เตรียมเครื่องมือ` | รุ่นของไลบรารีและฟังก์ชันแสดงภาพ | `show` |
| โจทย์และภาพต้นฉบับ | `## โจทย์และภาพต้นฉบับ` | ขอบถนนสองด้านและเส้นประกลาง | `cv2.imread` |
| ภาพรวมของ pipeline | `## ภาพรวมของ pipeline` | ลำดับการหาขอบ เลือกพื้นที่ ตรวจท่อน และวาดเส้น | — |
| A8.1 ขั้นที่ 1 หาขอบด้วย Canny | `## A8.1 ขั้นที่ 1 หาขอบด้วย Canny` | พิกเซลที่ความสว่างเปลี่ยนบนถนนและข้างทาง | `cv2.Canny` |
| A8.2 ขั้นที่ 2 เลือกพื้นที่ถนนด้วย mask | `## A8.2 ขั้นที่ 2 เลือกพื้นที่ถนนด้วย mask` | กรอบพื้นที่สนใจและขอบที่ผ่านกรอบ | `cv2.fillPoly`, `cv2.bitwise_and` |
| A8.3 ขั้นที่ 3 ตรวจท่อนเส้นตรง | `## A8.3 ขั้นที่ 3 ตรวจท่อนเส้นตรง` | จุดปลายของท่อนที่ตรวจได้ | `cv2.HoughLinesP` |
| A8.4 ขั้นที่ 4 แยกท่อนตามความชันและวาดเส้นเฉลี่ย | `## A8.4 ขั้นที่ 4 แยกท่อนตามความชันและวาดเส้นเฉลี่ย` | ท่อนแยกตามสีและขอบถนนที่วาดต่อเป็นเส้นยาว | `np.average`, `cv2.addWeighted` |
| A8.5 สรุปผลลัพธ์เทียบกับแนวที่นับด้วยตา | `## A8.5 สรุปผลลัพธ์เทียบกับแนวที่นับด้วยตา` | จำนวนแนวที่วาดตรงและจำนวนท่อนของแต่ละกลุ่ม | `draw_lanes` |
| A8.6 ผลของการตัดขั้นเลือก ROI | `## A8.6 ผลของการตัดขั้นเลือก ROI` | ตำแหน่งท่อนเมื่อใช้ขอบทั้งภาพและเมื่อเลือกเฉพาะถนน | `hough_segments` |
| A8.7 กรณีที่วิธีนี้ล้มเหลวบนถนนใต้เงาไม้ | `## A8.7 กรณีที่วิธีนี้ล้มเหลวบนถนนใต้เงาไม้` | ขอบใกล้กล้องที่ถูกตัด และท่อนที่วาดผิดแนว | `draw_groups` |
| ข้อผิดพลาดที่พบบ่อย | `## ข้อผิดพลาดที่พบบ่อย` | ตำแหน่งกรอบ ท่อนตั้ง และกรณีกลุ่มว่างที่ต้องตรวจ | — |
| ตัวอย่างเต็ม: pipeline ทั้งหมดในฟังก์ชันเดียว | `## ตัวอย่างเต็ม: pipeline ทั้งหมดในฟังก์ชันเดียว` | ภาพถนนที่วาดทับจากเซลล์เดียว | `lane_pipeline` |
| โจทย์ท้ายบท | `## โจทย์ท้ายบท` | แนวทางทดลองกับเงาและถนนโค้ง | `cv2.adaptiveThreshold`, `cv2.warpPerspective` |
| (สำหรับผู้สอน) บันทึกตัวเลขผลการทดลอง | `## (สำหรับผู้สอน) บันทึกตัวเลขผลการทดลอง` | ไฟล์ตัวเลขที่ใช้ประกอบเอกสาร | `json.dump` |

### A8.0 เตรียมเครื่องมือ

รันจากโฟลเดอร์ `notebooks` โดยอ่านภาพจาก `DATA_DIR` บันทึกภาพผลใน `OUTPUT_DIR` และเขียนตัวเลขลง `RESULT_FILE` ฟังก์ชัน `show` จัดภาพเทียบกันและสลับช่องสี BGR เป็น RGB ก่อนแสดงภาพสี สำหรับภาพช่องเดียวใช้ `cmap` และ `vmax` กำหนดมาตราสี ระบุ `save` เพื่อบันทึกภาพ

```python
import json
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = "../images/data"
OUTPUT_DIR = "../images/results"
RESULT_FILE = "../results/app8.json"

print(f"OpenCV {cv2.__version__} | NumPy {np.__version__}")
```

### โจทย์และภาพต้นฉบับ

เริ่มจากภาพถนนตรง `cv2.imread` อ่านไฟล์เป็นภาพสีและคืน `None` เมื่ออ่านไม่ได้ ส่วน `shape[:2]` ให้ความสูง $h$ แล้วจึงให้ความกว้าง $w$ ในหน่วยพิกเซล

```python
day_path = os.path.join(DATA_DIR, "road_day.png")
day = cv2.imread(day_path)
if day is None:
    raise FileNotFoundError(f"อ่านภาพไม่ได้ กรุณาตรวจสอบไฟล์ {day_path}")
h_img, w_img = day.shape[:2]
```

ภาพที่แสดงกว้าง {{app8.image_width}} พิกเซล สูง {{app8.image_height}} พิกเซล ลองไล่สายตาจากขอบล่างขึ้นไป ขอบขาวสองข้างทอดเข้าหากัน ส่วนแถบขาวตรงกลางมีช่องว่างคั่น เราจึงต้องการเส้นยาวตามขอบแต่ละด้านและท่อนแยกกันตามแนวเส้นประกลาง

### ภาพรวมของ pipeline

pipeline คือลำดับการทำงานที่ส่งผลจากขั้นหนึ่งให้อีกขั้นหนึ่ง สำหรับภาพถนนนี้มีสี่ขั้น

1. ใช้ Canny หาพิกเซลขอบซึ่งเป็นตำแหน่งที่ความสว่างเปลี่ยนเด่นชัด
2. ใช้ mask หรือภาพที่ระบุว่าพิกเซลใดผ่านได้ เพื่อเลือกขอบเฉพาะบริเวณถนน
3. ใช้ Hough transform ให้พิกเซลขอบโหวตหาแนวตรงร่วมกัน แล้วหาจุดปลายของแต่ละท่อน
4. แยกท่อนตามความชัน เฉลี่ยท่อนของขอบแต่ละด้านโดยให้น้ำหนักตามความยาว แล้ววาดขอบทั้งสองและท่อนกลางทับภาพถนน

### A8.1 ขั้นที่ 1 หาขอบด้วย Canny

เส้นสีขาวกับยางมะตอยต่างกันที่ความสว่าง ให้ $B,G,R$ เป็นค่าช่องสีน้ำเงิน เขียว และแดงของพิกเซล ตามลำดับ ส่วน $Y$ เป็นระดับสีเทาที่ `cvtColor` คำนวณจากทั้งสามช่อง สำหรับภาพ 8 บิต ค่าที่เก็บเป็นจำนวนเต็มตั้งแต่ 0 ถึง 255 (บทที่ 4)

$$Y \approx 0.114B+0.587G+0.299R \tag{A8.1}$$

พิกเซลแดงล้วนมี $(B,G,R)=(0,0,255)$ จึงได้ $Y\approx0.299(255)=76.245$ และเก็บเป็น 76 ก่อนหาขอบ `GaussianBlur` ลดรายละเอียดผิวถนนด้วยตารางน้ำหนักขนาด $5\times5$ พิกเซล จุดที่ใกล้ศูนย์กลางมีน้ำหนักมากกว่า โดยใช้ส่วนเบี่ยงเบนมาตรฐาน 1.4 พิกเซล (บทที่ 10)

Canny วัดขนาดและทิศทางของการเปลี่ยนความสว่าง (gradient) แล้วทำขอบให้บาง เกณฑ์บน 160 ใช้เลือกขอบแรงเป็นจุดตั้งต้น ส่วนจุดระหว่างเกณฑ์ล่าง 60 กับเกณฑ์บนจะคงอยู่เมื่อเชื่อมถึงขอบแรง ภาพผลเก็บพิกเซลขอบเป็น 255 และพื้นหลังเป็น 0 (บทที่ 11) จึงนับพิกเซลขอบได้ด้วย `np.count_nonzero`

```python
def road_edges(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # สูตร (A8.1): Y จาก B, G, R
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.4)
    return cv2.Canny(blurred, 60, 160)

edges_day = road_edges(day)
day_full_edge_px = int(np.count_nonzero(edges_day))
```

บนถนนตรงพบพิกเซลขอบทั้งภาพ {{app8.day_full_edge_px}} พิกเซล เมื่อดูภาพขอบในเซลล์จะเห็นจุดสีขาวทั้งบนเครื่องหมายและตามต้นไม้กับหญ้า ขั้นถัดไปจึงใช้ตำแหน่งของถนนช่วยเลือกขอบ

### A8.2 ขั้นที่ 2 เลือกพื้นที่ถนนด้วย mask

ถนนใกล้กล้องดูกว้างกว่าถนนไกลกล้อง จึงกำหนดพื้นที่สนใจ (region of interest หรือ ROI) เป็นสี่เหลี่ยมคางหมู พิกัด $(x,y)$ เริ่มที่มุมบนซ้าย $x$ เพิ่มไปทางขวาและ $y$ เพิ่มลงล่าง ขอบล่างของกรอบพาดเต็มแถว $h-1$ ส่วนขอบบนอยู่ที่แถว $y_{\rm top}$ จากคอลัมน์ $x_{\rm left}$ ถึง $x_{\rm right}$ เครื่องหมาย $\lfloor\cdot\rfloor$ หมายถึงการปัดลง

$$y_{\rm top}=\lfloor0.53h\rfloor,\quad x_{\rm left}=\lfloor0.42w\rfloor,\quad x_{\rm right}=\lfloor0.58w\rfloor \tag{A8.2}$$

แทนขนาดภาพจะได้ $y_{\rm top}=\lfloor0.53\times {{app8.image_height}}\rfloor={{app8.roi_top_y}}$ ส่วนคอลัมน์ขอบบนคำนวณด้วย $\lfloor0.42\times {{app8.image_width}}\rfloor$ และ $\lfloor0.58\times {{app8.image_width}}\rfloor$

อาร์เรย์ `poly` มีรูปทรง `(1, 4, 2)` แทนรูปหลายเหลี่ยมหนึ่งรูปที่มีสี่จุด จุดละสองพิกัด `fillPoly` ระบายในกรอบเป็น 255 ส่วนด้านนอกเป็น 0 เมื่อทำ AND ระดับบิตด้วย `bitwise_and` พิกเซลในกรอบจึงคงค่าเดิมและพิกเซลนอกกรอบกลายเป็น 0 ใช้ `polylines` วาดกรอบปิดทับภาพต้นฉบับเพื่อตรวจตำแหน่ง (บทที่ 7 และบทที่ 8)

```python
def road_mask(shape):
    h, w = shape
    y_top = int(0.53 * h)  # สูตร (A8.2)
    x_left = int(0.42 * w)  # สูตร (A8.2)
    x_right = int(0.58 * w)  # สูตร (A8.2)
    poly = np.int32([[(0, h - 1), (x_left, y_top), (x_right, y_top), (w - 1, h - 1)]])
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, poly, 255)
    return mask, poly, y_top

mask_day, poly_day, y_top = road_mask(edges_day.shape)
roi_day = cv2.bitwise_and(edges_day, mask_day)
day_roi_edge_px = int(np.count_nonzero(roi_day))
```

![กรอบพื้นที่ถนน ขอบทั้งภาพ และขอบภายในกรอบบนถนนตรง](images/results/app8_canny_and_roi.png)

เส้นขาวในสองแผงขวาผ่านการขยายด้วย `cv2.dilate` (บทที่ 12) เพื่อแสดงผล การนับพิกเซลขอบและการหาท่อนเส้นใช้ภาพขอบเดิม

ดูเส้นสีขาวริมถนนใกล้กล้องในภาพซ้าย ทั้งสองด้านอยู่เลยกรอบสีเขียว เทียบภาพกลางกับภาพขวาจะเห็นว่าขอบตามหญ้าและขอบฟ้าถูกตัดออก เหลือเส้นประกลางและช่วงบนของขอบถนน จำนวนพิกเซลขอบลดจาก {{app8.day_full_edge_px}} เหลือ {{app8.day_roi_edge_px}} พิกเซล

### A8.3 ขั้นที่ 3 ตรวจท่อนเส้นตรง

พิกเซลขอบยังไม่ระบุจุดปลายของเส้น Probabilistic Hough Transform ให้พิกเซลเหล่านี้โหวตหาแนวตรงแล้วคืนจุดปลาย $(x_1,y_1)$ และ $(x_2,y_2)$ ของท่อนที่ตรวจพบ (บทที่ 14)

ใน `HoughLinesP` ค่าความละเอียดของระยะตั้งฉาก `rho` เท่ากับ 1 พิกเซล ความละเอียดของมุมของเส้นตั้งฉาก `theta` เท่ากับ $1^\circ$ หรือ $\pi/180\approx0.017453$ เรเดียน เกณฑ์คะแนนโหวตคือ 40 ความยาวท่อนขั้นต่ำคือ 40 พิกเซล และช่องว่างบนแนวเดียวกันที่ยอมให้เชื่อมได้ยาวไม่เกิน 60 พิกเซล

ใช้ `setRNGSeed` กำหนดค่าเริ่มต้นของตัวสุ่ม ให้ $N$ เป็นจำนวนท่อน ถ้าผลมีรูปทรง $(N,1,4)$ คำสั่ง `reshape(-1, 4)` จัดให้แต่ละแถวเก็บพิกัดสี่ค่าของหนึ่งท่อน ถ้ามีรูปทรง $(N,4)$ อยู่แล้ว จำนวนแถวและคอลัมน์จะคงเดิม ถ้า OpenCV คืน `None` ฟังก์ชันจะส่งอาร์เรย์ว่างกลับไป

```python
def hough_segments(edges, show_shape=False):
    cv2.setRNGSeed(0)
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=40,
                            minLineLength=40, maxLineGap=60)
    if lines is None:
        return np.empty((0, 4), dtype=np.int32)
    if show_shape:
        print(f"พิกัดจาก OpenCV ก่อน reshape มีรูปร่าง {lines.shape}")
    return lines.reshape(-1, 4)

def draw_segments(canvas, segments, color, thickness):
    for x1, y1, x2, y2 in segments:
        cv2.line(canvas, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)


segments_day = hough_segments(roi_day, show_shape=True)
```

ผลบนถนนตรงมีรูปทรง `({{app8.day_total_lines}}, 4)` ทั้งก่อนและหลังจัดแถว เมื่อใช้ `cv2.line` วาดเชื่อมจุดปลาย จะเห็นท่อนสีแดงตามขอบถนนสองด้านและท่อนเกือบตั้งตามเส้นประกลาง แนวขาวหนึ่งแนวจึงให้ท่อนจาก Hough ได้หลายท่อน

### A8.4 ขั้นที่ 4 แยกท่อนตามความชันและวาดเส้นเฉลี่ย

เพื่อรวมท่อนที่มาจากขอบถนนด้านเดียวกัน ให้ $m$ เป็นความชัน $b$ เป็นจุดตัดแกน $y$ และ $L$ เป็นความยาวท่อนในหน่วยพิกเซล สำหรับท่อนที่ $x_1\ne x_2$ คำนวณได้ดังนี้

$$m=\frac{y_2-y_1}{x_2-x_1},\qquad b=y_1-mx_1,\qquad L=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2} \tag{A8.3}$$

เพราะ $y$ เพิ่มลงล่าง ขอบซ้ายของถนนตรงจึงมี $m$ ติดลบเมื่อไล่จากซ้ายไปขวา ส่วนขอบขวามี $m$ เป็นบวก ใช้เกณฑ์จากภาพถนนตรงจัดท่อนดังนี้

| กลุ่ม | เกณฑ์ | การวาด |
|---|---|---|
| ซ้าย | $-0.8\le m\le-0.25$ | เฉลี่ยเป็นเส้นสีฟ้า |
| ขวา | $0.25\le m\le0.8$ | เฉลี่ยเป็นเส้นสีเหลือง |
| กลาง | $x_1=x_2$ หรือ $\lvert m\rvert>4$ | ตรวจท่อนตั้งก่อนหาร วาดสีม่วงตามจุดปลายเดิม |
| ชันที่คัดออก | $0.8<\lvert m\rvert\le4$ | วาดสีแดงในภาพตรวจกลุ่ม |
| เกือบนอนที่คัดออก | $\lvert m\rvert<0.25$ | วาดสีแดงในภาพตรวจกลุ่ม |

โค้ดแยกท่อนตั้งเข้ากลุ่มกลางก่อนคำนวณความชัน แล้วใช้เกณฑ์ในตารางจัดท่อนที่เหลือ

```python
def line_terms(segment):
    x1, y1, x2, y2 = segment
    m = (y2 - y1) / (x2 - x1)  # สูตร (A8.3) ใช้กับท่อนที่ไม่ตั้ง
    b = y1 - m * x1  # สูตร (A8.3)
    L = np.hypot(x2 - x1, y2 - y1)  # สูตร (A8.3)
    return m, b, L


def group_segments(segments):
    groups = {"left": [], "right": [], "center": [], "steep": [], "flat": []}
    for segment in segments:
        x1, y1, x2, y2 = segment
        if x1 == x2:
            groups["center"].append(segment)
            continue
        m, b, L = line_terms(segment)
        if -0.8 <= m <= -0.25:
            group = "left"
        elif 0.25 <= m <= 0.8:
            group = "right"
        elif abs(m) > 4:
            group = "center"
        elif abs(m) > 0.8:
            group = "steep"
        else:
            group = "flat"
        groups[group].append(segment)
    return groups
```

สำหรับขอบแต่ละด้านที่มีท่อนผ่านเกณฑ์ ให้ $i$ แทนท่อนในกลุ่ม ถ่วงน้ำหนักด้วย $L_i$ เพื่อให้ท่อนยาวมีอิทธิพลมาก แล้วหาพิกัดปลายของเส้นเฉลี่ย $y=\bar m x+\bar b$ ที่แถวบนของ ROI และแถวล่างของภาพ โดยปัด $x$ เป็นจำนวนเต็มที่ใกล้ที่สุด

$$\bar m=\frac{\sum_i L_i m_i}{\sum_i L_i},\qquad \bar b=\frac{\sum_i L_i b_i}{\sum_i L_i} \tag{A8.4}$$

$$x(y)=\operatorname{round}\!\left(\frac{y-\bar b}{\bar m}\right),\qquad y\in\{y_{\rm top},h-1\} \tag{A8.5}$$

ตัวอย่างท่อนจาก $(200,800)$ ถึง $(600,600)$ ให้ $m_1=-200/400=-0.5$, $b_1=900$ และ $L_1\approx447.2136$ พิกเซล ท่อนจาก $(300,740)$ ถึง $(393,703)$ ให้ $m_2=-37/93$, $b_2\approx859.3548$ และ $L_2\approx100.0900$ พิกเซล ทั้งคู่เข้ากลุ่มซ้าย เมื่อใช้ค่าก่อนปัดจะได้ $\bar m\approx-0.481319$ และ $\bar b\approx892.5669$ ปลายเส้นเฉลี่ยคือ $(824,496)$ กับ $(-88,935)$ ค่า $x$ ติดลบเกิดจากการต่อเส้นเลยท่อนที่พบ OpenCV วาดเฉพาะส่วนที่อยู่ในภาพ

เมื่อได้ขอบครบสองด้าน `fillPoly` ระบายสีเขียวระหว่างขอบ แล้ว `addWeighted` ผสมภาพทีละช่องสี ให้ $u$ เป็นค่าช่องสีของชั้นที่ระบาย และ $v$ เป็นค่าช่องเดียวกันในภาพถนน (บทที่ 3)

$$v_{\rm out}=\operatorname{round}(0.22u+0.78v) \tag{A8.6}$$

ตัวอย่างช่องสีเขียวที่ $u=200$ และ $v=100$ ให้ $0.22(200)+0.78(100)=122$ ในโค้ด `line_terms` คำนวณค่าของแต่ละท่อน `average_model` เฉลี่ยเฉพาะกลุ่มขอบที่มีท่อน และ `endpoints` หาจุดปลายสำหรับวาด

```python
def average_model(segments):
    terms = [line_terms(segment) for segment in segments]
    m, b, L = np.array(terms).T
    return np.average(m, weights=L), np.average(b, weights=L)  # สูตร (A8.4)


def endpoints(model, y_top, y_bottom):
    m_avg, b_avg = model
    x_top = round((y_top - b_avg) / m_avg)  # สูตร (A8.5)
    x_bottom = round((y_bottom - b_avg) / m_avg)  # สูตร (A8.5)
    return (x_top, y_top), (x_bottom, y_bottom)
```

ฟังก์ชัน `draw_lanes` เก็บจุดปลายของเส้นเฉลี่ยแต่ละด้านไว้ใน `borders` เมื่อได้ครบทั้งสองด้านจึงระบายพื้นที่ระหว่างเส้น ส่วนท่อนกลางใช้พิกัดเดิมจาก Hough

```python
colors = {"left": (255, 160, 0), "right": (0, 220, 255), "center": (255, 0, 255),
          "steep": (0, 0, 255), "flat": (0, 0, 255)}

def draw_lanes(img, groups, y_top):
    canvas = img.copy()
    borders = {}
    for side in ("left", "right"):
        if groups[side]:
            model = average_model(groups[side])
            borders[side] = endpoints(model, y_top, img.shape[0] - 1)
    if len(borders) == 2:
        polygon = np.int32([borders["left"] + borders["right"][::-1]])
        cv2.fillPoly(canvas, polygon, (0, 200, 0))
        canvas = cv2.addWeighted(canvas, 0.22, img, 0.78, 0)  # สูตร (A8.6)
    for side, (top, bottom) in borders.items():
        cv2.line(canvas, top, bottom, colors[side], 7, cv2.LINE_AA)
    draw_segments(canvas, groups["center"], colors["center"], 5)
    return canvas

groups_day = group_segments(segments_day)
lanes_day = draw_lanes(day, groups_day, y_top)
```

![ท่อนที่แยกตามความชันและเส้นเฉลี่ยที่วาดทับถนนตรง](images/results/app8_hough_and_average.png)

ภาพซ้ายมีท่อนสีฟ้า {{app8.day_left_lines}} ท่อน สีเหลือง {{app8.day_right_lines}} ท่อน และสีม่วง {{app8.day_center_lines}} ท่อน ภาพขวาเส้นเฉลี่ยสีฟ้าและเหลืองมีความชัน {{app8.day_left_slope:.4f}} และ {{app8.day_right_slope:.4f}} ตามลำดับ ทั้งสองเส้นทอดตามขอบสีขาว ส่วนสีม่วงยังแยกเป็นท่อนตามเส้นประกลาง

### A8.5 สรุปผลลัพธ์เทียบกับแนวที่นับด้วยตา

เริ่มจากชี้เครื่องหมายบนภาพต้นฉบับ ขอบซ้ายหนึ่งแนว ขอบขวาหนึ่งแนว และเส้นประกลางที่นับรวมเป็นหนึ่งแนว ให้ $1+1+1=3$ แนว เมื่อตรวจภาพผล ให้นับหนึ่งคะแนนต่อแนวที่สีของกลุ่มนั้นวาดตามเครื่องหมาย สำหรับขอบสองข้างให้ดูเส้นเฉลี่ย สำหรับแนวกลางให้ดูตำแหน่งของท่อนสีม่วง

อ่าน `road_shadow.png` เป็น `shadow` แล้วสร้าง mask จากขนาดของภาพนี้ โดยใช้สัดส่วนกรอบและพารามิเตอร์เดิมทุกขั้น

```python
shadow_path = os.path.join(DATA_DIR, "road_shadow.png")
shadow = cv2.imread(shadow_path)
if shadow is None:
    raise FileNotFoundError(f"อ่านภาพไม่ได้ กรุณาตรวจสอบไฟล์ {shadow_path}")

edges_shadow = road_edges(shadow)
mask_shadow, poly_shadow, y_top_shadow = road_mask(edges_shadow.shape)
roi_shadow = cv2.bitwise_and(edges_shadow, mask_shadow)
shadow_roi_edge_px = int(np.count_nonzero(roi_shadow))
segments_shadow = hough_segments(roi_shadow)
groups_shadow = group_segments(segments_shadow)
lanes_shadow = draw_lanes(shadow, groups_shadow, y_top_shadow)
```

| ภาพ | แนวที่วาดตรง / แนวที่เห็นด้วยตา | เครื่องหมายที่วาดตรง |
|---|---|---|
| `road_day` | {{app8.day_matched_markings}} / {{app8.day_visible_markings}} | ขอบซ้าย ขอบขวา และเส้นประกลาง |
| `road_shadow` | {{app8.shadow_matched_markings}} / {{app8.shadow_visible_markings}} | ไม่มีแนวที่วาดตรง |

| ภาพ | พิกเซลขอบใน ROI | ท่อนทั้งหมด | ซ้าย | ขวา | กลาง | คัดออก |
|---|---:|---:|---:|---:|---:|---:|
| `road_day` | {{app8.day_roi_edge_px}} | {{app8.day_total_lines}} | {{app8.day_left_lines}} | {{app8.day_right_lines}} | {{app8.day_center_lines}} | {{app8.day_rejected_lines}} |
| `road_shadow` | {{app8.shadow_roi_edge_px}} | {{app8.shadow_total_lines}} | {{app8.shadow_left_lines}} | {{app8.shadow_right_lines}} | {{app8.shadow_center_lines}} | {{app8.shadow_rejected_lines}} |

บนถนนใต้เงาไม้ ท่อนที่คัดออกแบ่งเป็นกลุ่มชัน {{app8.shadow_rejected_steep}} ท่อน และกลุ่มเกือบนอน {{app8.shadow_rejected_flat}} ท่อน แม้มีท่อนผ่านเกณฑ์ซ้ายและขวา แต่เส้นเฉลี่ยทั้งสองพาดข้ามผิวถนน ส่วนกลุ่มกลางว่าง ตารางแรกจึงให้คะแนนตามตำแหน่งที่วาด ส่วนตารางที่สองบอกว่าท่อนผ่านเกณฑ์ใด

### A8.6 ผลของการตัดขั้นเลือก ROI

บนถนนตรง ลองเปลี่ยนเฉพาะภาพขอบที่ส่งให้ Hough จากขอบภายใน ROI เป็นขอบทั้งภาพ โดยคงพารามิเตอร์และสีที่ใช้วาดท่อนเหมือนเดิม ตัวอย่างการนับบนถนนตรง ใช้ {{app8.day_full_edge_px}} ลบ {{app8.day_roi_edge_px}} เพื่อหาจำนวนพิกเซลขอบที่ mask ตัดออก ส่วนจำนวนท่อนที่เพิ่มสุทธิหาได้โดยลบจำนวนท่อนใน ROI ออกจากจำนวนท่อนที่พบเมื่อใช้ขอบทั้งภาพ

```python
print(f"พิกเซลขอบที่ตัดออก = {day_full_edge_px - day_roi_edge_px}")
segments_no_roi = hough_segments(edges_day)
print(f"ภาพเต็ม {len(segments_no_roi)} ท่อน, ROI {len(segments_day)} ท่อน, "
      f"ผลต่าง {len(segments_no_roi) - len(segments_day)} ท่อน")
```

![ท่อนสีแดงที่ได้เมื่อใช้ขอบทั้งภาพเทียบกับขอบในพื้นที่ถนน](images/results/app8_ablation.png)

ภาพซ้ายพบ {{app8.day_no_roi_lines}} ท่อน ให้ดูแนวแดงพาดขอบฟ้าและกอหญ้าสองข้างทาง ภาพขวาพบ {{app8.day_total_lines}} ท่อน ส่วนที่ยังเห็นสีแดงอยู่ตามขอบถนนช่วงไกลและเส้นประกลาง การเทียบตำแหน่งจึงบอกได้ว่าท่อนที่เพิ่มขึ้นมาจากบริเวณใดบ้าง

### A8.7 กรณีที่วิธีนี้ล้มเหลวบนถนนใต้เงาไม้

เพื่อหาว่าขอบหายไปในขั้นใด ให้เทียบกรอบ ROI กับถนน แล้วเทียบสีของท่อนที่ Hough พบกับเครื่องหมายจริง สำหรับปริมาณขอบ ให้ $E_{\rm shadow}$ และ $E_{\rm day}$ เป็นจำนวนพิกเซลขอบใน ROI ของภาพใต้เงาไม้และภาพถนนตรงตามลำดับ อัตราส่วน $r=E_{\rm shadow}/E_{\rm day}$ บอกว่าภาพใต้เงาไม้มีพิกเซลขอบกี่เท่าของภาพถนนตรง

```python
right_slopes = [line_terms(segment)[0] for segment in groups_shadow["right"]]
steep_slopes = [line_terms(segment)[0] for segment in groups_shadow["steep"]]
for label, slopes in [("ขวา", right_slopes), ("ชันที่คัดออก", steep_slopes)]:
    print(f"ความชันกลุ่ม{label} ต่ำสุด {min(slopes):.4f} สูงสุด {max(slopes):.4f}")
```

![กรอบถนนใต้เงาไม้ ขอบในกรอบ ท่อนแยกตามสี และเส้นเฉลี่ยที่ตัดกัน](images/results/app8_hard_case_shadow.png)

ทั้งสี่แผงขยายบริเวณถนนเดียวกัน ภาพขอบด้านบนขวาขยายเส้นเพื่อให้มองเห็นบนจอ ในแผงล่างซ้าย ท่อนแดงคือท่อนที่ถูกคัดออกเพราะชันเกินเกณฑ์ขอบทางหรือเกือบแนวนอน

- **ขอบถนนใกล้กล้อง** ในภาพบนซ้าย เส้นขาวริมถนนใกล้กล้องทั้งสองด้านอยู่เลยด้านเอียงของกรอบสีเขียว ในภาพล่างซ้ายท่อนสีฟ้าที่เหลืออยู่ใกล้เส้นประกลาง เมื่อต่อเส้นสีฟ้าจึงพาดผิดแนวในภาพล่างขวา
- **เส้นประกลาง** ในภาพล่างซ้ายมีท่อนสีแดงตามแถบขาวที่เอียงเข้าหากล้อง กลุ่มชันที่คัดออกมี {{app8.shadow_rejected_steep}} ท่อน ความชันตั้งแต่ {{app8.shadow_steep_slope_min:.4f}} ถึง {{app8.shadow_steep_slope_max:.4f}} ทั้งช่วงอยู่นอกเกณฑ์ซ้ายและชันไม่พอเข้ากลุ่มกลาง จึงไม่มีท่อนสีม่วงบนเส้นประ
- **ขอบเงา** ภาพบนขวามีรอยขอบตามแถบเงาบนผิวถนน ท่อนตามขอบเงาที่มีความชัน {{app8.shadow_right_slope_min:.4f}} ถึง {{app8.shadow_right_slope_max:.4f}} ผ่านเกณฑ์ขวา เส้นเฉลี่ยสีเหลืองจึงตัดกับเส้นสีฟ้าในภาพล่างขวา

```python
edge_ratio = shadow_roi_edge_px / day_roi_edge_px
print(f"อัตราส่วนพิกเซลขอบใน ROI = {shadow_roi_edge_px}/{day_roi_edge_px} = {edge_ratio:.4f}")
```

![กราฟจำนวนพิกเซลขอบในพื้นที่ถนนและจำนวนท่อนของภาพทั้งสอง](images/results/app8_failure_comparison.png)

กราฟซ้ายให้ $r={{app8.shadow_roi_edge_px}}/{{app8.day_roi_edge_px}}\approx {{app8.shadow_edge_ratio:.4f}}$ กราฟขวาแท่งสีส้ม Steep และ Flat รวมกันเป็น Rejected โดยกลุ่มเกือบนอนมี {{app8.shadow_rejected_flat}} ท่อน เมื่อเทียบกราฟกับภาพ จะเห็นทั้งขอบถนนใกล้กล้องที่ถูกกรอบตัดออก และท่อนบนขอบเงาที่ผ่านเกณฑ์ของขอบขวา

### ฟังก์ชันของ OpenCV ที่ใช้ในบทนี้

| ฟังก์ชัน | ทำอะไร | พารามิเตอร์สำคัญ | ใช้ในหัวข้อ |
|---|---|---|---|
| `cv2.imread` | อ่านภาพถนนจากไฟล์ | ตำแหน่งไฟล์ | โจทย์และภาพต้นฉบับ, A8.5, ตัวอย่างเต็ม |
| `cv2.cvtColor` | สลับช่องสีเพื่อแสดงภาพ หรือแปลงเป็นระดับสีเทา | `COLOR_BGR2RGB`, `COLOR_BGR2GRAY` | A8.0 (แสดงภาพสีด้วย `show`), A8.1, A8.5, ตัวอย่างเต็ม |
| `cv2.GaussianBlur` | เฉลี่ยความสว่างโดยให้น้ำหนักมากที่จุดใกล้ศูนย์กลาง | ขนาด `(5, 5)`, ส่วนเบี่ยงเบนมาตรฐาน `1.4` | A8.1, A8.5, ตัวอย่างเต็ม |
| `cv2.Canny` | หาพิกเซลขอบ | เกณฑ์ล่าง `60` และบน `160` | A8.1, A8.5, ตัวอย่างเต็ม |
| `cv2.fillPoly` | ระบายพื้นที่ในกรอบถนนหรือระหว่างขอบเฉลี่ย | จุดยอด, ค่า `255` หรือสี BGR `(0, 200, 0)` | A8.2, A8.4, A8.5, ตัวอย่างเต็ม |
| `cv2.polylines` | วาดกรอบปิดหรือวาดท่อนกลางแบบเปิด | จุดยอด, ค่าปิดเส้น, สี, ความหนา | A8.2, A8.7, ตัวอย่างเต็ม |
| `cv2.bitwise_and` | เก็บพิกเซลขอบภายในกรอบ | ภาพขอบและ mask | A8.2, A8.5 |
| `cv2.dilate` | ขยายเส้นขาวบนภาพขอบสำหรับแสดงผล | kernel สี่เหลี่ยม `(5, 5)` | A8.2, A8.7 |
| `cv2.setRNGSeed` | กำหนดค่าเริ่มต้นของตัวสุ่มก่อนตรวจท่อน | ค่าเริ่มต้น `0` | A8.3, A8.5, A8.6, ตัวอย่างเต็ม |
| `cv2.HoughLinesP` | หาจุดปลายท่อนจากพิกเซลขอบ | `rho`, `theta`, `threshold`, `minLineLength`, `maxLineGap` | A8.3, A8.5, A8.6, ตัวอย่างเต็ม |
| `cv2.line` | ลากเส้นระหว่างจุดปลาย | จุดเริ่ม, จุดสิ้นสุด, สี, ความหนา | A8.3–A8.7, ตัวอย่างเต็ม |
| `cv2.addWeighted` | ผสมชั้นสีเขียวกับภาพถนน | น้ำหนัก `0.22` และ `0.78` ค่าที่บวกเพิ่ม `0` | A8.4, A8.5, ตัวอย่างเต็ม |

### ข้อผิดพลาดที่พบบ่อย

| อาการ | สาเหตุ | วิธีแก้ |
|---|---|---|
| กรอบ ROI อยู่ผิดตำแหน่ง | อ่านลำดับแถวและคอลัมน์สลับกับพิกัดจุด | อ่านขนาดเป็น $(h,w)$ และส่งจุดเป็น $(x,y)$ วาดกรอบทับภาพต้นฉบับเพื่อตรวจ |
| หารด้วยศูนย์เมื่อคำนวณความชัน | ท่อนตั้งมี $x_1=x_2$ | ตรวจท่อนตั้งก่อนหาร แล้วเก็บจุดปลายเดิมไว้ในกลุ่มกลาง |
| คำนวณเส้นเฉลี่ยไม่ได้ | Hough ไม่พบท่อน หรือกลุ่มขอบด้านนั้นว่าง | ข้ามการเฉลี่ยกลุ่มว่าง วาดเท่าที่พบ และระบายระหว่างขอบเมื่อได้เส้นทั้งสองด้าน |

### ตัวอย่างเต็ม: pipeline ทั้งหมดในฟังก์ชันเดียว

รันเซลล์นี้จากโฟลเดอร์ `notebooks` ฟังก์ชัน `lane_pipeline` รับตำแหน่งไฟล์ภาพและคืนภาพที่วาดเสร็จ เครื่องหมาย `&` ทำ AND ระดับบิตเหมือน `bitwise_and` ส่วน `zip` จับคู่กลุ่มขอบแต่ละด้านกับสีที่ใช้วาด

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt
DAY_PATH = "../images/data/road_day.png"
def lane_pipeline(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"อ่านภาพไม่ได้ กรุณาตรวจสอบไฟล์ {path}")
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.4), 60, 160)
    top = int(0.53 * h)
    poly = [(0, h - 1), (int(0.42 * w), top), (int(0.58 * w), top), (w - 1, h - 1)]
    mask = cv2.fillPoly(np.zeros_like(edges), np.int32([poly]), 255)
    cv2.setRNGSeed(0)
    lines = cv2.HoughLinesP(edges & mask, 1, np.pi / 180, 40, minLineLength=40, maxLineGap=60)
    canvas = img.copy()
    segments = [] if lines is None else lines.reshape(-1, 4)
    left, right, center = [], [], []
    for x1, y1, x2, y2 in segments:
        if x1 == x2 or abs(y2 - y1) > 4 * abs(x2 - x1):
            center.append(((x1, y1), (x2, y2)))
        else:
            m = (y2 - y1) / (x2 - x1)
            if 0.25 <= abs(m) <= 0.8:
                side = left if m < 0 else right
                side.append((m, y1 - m * x1, np.hypot(x2 - x1, y2 - y1)))
    borders = []
    for side, color in zip((left, right), ((255, 160, 0), (0, 220, 255))):
        if side:
            m, b, L = np.array(side).T
            m_avg, b_avg = np.average([m, b], axis=1, weights=L)
            ends = [(round((y - b_avg) / m_avg), y) for y in (top, h - 1)]
            borders.append((ends, color))
    if len(borders) == 2:
        cv2.fillPoly(canvas, np.int32([borders[0][0] + borders[1][0][::-1]]), (0, 200, 0))
        canvas = cv2.addWeighted(canvas, 0.22, img, 0.78, 0)
    for (start, end), color in borders:
        cv2.line(canvas, start, end, color, 7, cv2.LINE_AA)
    cv2.polylines(canvas, [np.int32(pair) for pair in center], False, (255, 0, 255), 5, cv2.LINE_AA)
    return canvas
result = lane_pipeline(DAY_PATH)
plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()
```

เมื่อรันด้วย `DAY_PATH` ที่กำหนด ภาพผลแสดงเส้นสีฟ้าตามขอบซ้าย เส้นสีเหลืองตามขอบขวา พื้นสีเขียวโปร่งระหว่างขอบ และท่อนสีม่วงตามเส้นประกลาง เหมือนภาพด้านขวาใน A8.4

### โจทย์ท้ายบท

1. บนภาพใต้เงาไม้ เลือกช่องความสว่าง $L^*$ ในระบบสี Lab หรือ $V$ ในระบบสี HSV (บทที่ 4) ใช้ CLAHE ซึ่งปรับความเปรียบต่างเฉพาะบริเวณและจำกัดการขยายความต่าง (บทที่ 5) ร่วมกับ `adaptiveThreshold` ซึ่งเลือกเกณฑ์จากบริเวณรอบพิกเซล (บทที่ 9) เพื่อสร้าง mask ของแถบขาวก่อนหาเส้น เปรียบเทียบจำนวนท่อนจากเงาและจำนวนแนวที่วาดตรงกับวิธีเดิม
2. ใช้ `getPerspectiveTransform` หาการแปลงจากจุดคู่กันสี่คู่ แล้วใช้ `warpPerspective` สร้างภาพถนนเสมือนมองจากด้านบน (บทที่ 6) แบ่งภาพเป็นแถบตามความสูง ใช้ Hough หาท่อนเส้นตรงทีละแถบ (บทที่ 14) แล้วตรวจว่าท่อนที่ต่อกันตามขอบถนนช่วงโค้งได้ดีเพียงใด

### (สำหรับผู้สอน) บันทึกตัวเลขผลการทดลอง

เซลล์สุดท้ายรวบรวมขนาดภาพ ผลนับแนวด้วยตา จำนวนพิกเซลขอบ จำนวนท่อน และค่าที่ใช้วิเคราะห์ความชันกับอัตราส่วนขอบ ปัดค่าทศนิยมเป็นสี่ตำแหน่งเมื่อรวบรวมผล แล้วใช้ `json.dump` บันทึกลง `../results/app8.json` เพื่อใช้ประกอบเอกสารรายวิชา

> **ลองรัน:** เปิด `notebooks/app8_lane_lines.ipynb` แล้วรันตั้งแต่ A8.0 ถึงเซลล์บันทึกตัวเลขผลการทดลองตามลำดับ
