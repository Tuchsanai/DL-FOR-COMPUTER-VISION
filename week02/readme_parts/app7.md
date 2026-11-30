## แอปพลิเคชัน 7 — วิเคราะห์ภาพฟุตบอล

> **โจทย์:** จากภาพ `football_teamplay.jpeg` จะแยกสนาม หาลูกบอล และนับผู้เล่นตามสีเสื้อได้อย่างไร และจะตรวจจากตำแหน่งในภาพได้อย่างไรว่าวงและกรอบที่วาดตรงกับวัตถุที่ต้องการ?

Notebook: [notebooks/app7_football.ipynb](notebooks/app7_football.ipynb) · สไลด์: {{deck.app7_link}}

**แผนที่ของบท** (จับคู่หัวข้อของเอกสารนี้กับหัวข้อในโน้ตบุ๊ก)

| หัวข้อ | หัวข้อในโน้ตบุ๊ก | สิ่งที่ได้เห็นเมื่อรัน | ฟังก์ชันหลัก |
|---|---|---|---|
| A7.0 เตรียมเครื่องมือ | `## A7.0 เตรียมเครื่องมือ` | เวอร์ชัน OpenCV และฟังก์ชันแสดงภาพ | `show`, `cv2.cvtColor` |
| A7.1 โจทย์และภาพต้นฉบับ | `## A7.1 โจทย์และภาพต้นฉบับ` | ภาพพร้อมแกนพิกัดและจำนวนผู้เล่นที่นับด้วยตา | `cv2.imread` |
| A7.2 ขั้นที่ 1 แยกพื้นที่สนาม | `## A7.2 ขั้นที่ 1 แยกพื้นที่สนาม` | พิกเซลสีเขียวก่อนและหลังจำกัดแถว และพื้นที่สนามที่เลือกได้ | `cv2.inRange`, `cv2.drawContours` |
| A7.3 ขั้นที่ 2 หาลูกฟุตบอล | `## A7.3 ขั้นที่ 2 หาลูกฟุตบอล` | ตำแหน่งวงกลมที่มีทั้งลายขาวและน้ำเงิน | `cv2.HoughCircles`, `cv2.circle` |
| A7.4 ขั้นที่ 3 นับกรอบตามสีเสื้อ | `## A7.4 ขั้นที่ 3 นับกรอบตามสีเสื้อ` | กรอบที่ผ่านเกณฑ์พื้นที่ของแต่ละสี | `cv2.contourArea`, `cv2.boundingRect` |
| A7.5 ผลลัพธ์และการประเมิน | `## A7.5 ผลลัพธ์และการประเมิน` | สนาม ลูกบอล และกรอบเสื้อซ้อนบนภาพเดียวกัน | `cv2.addWeighted` |
| A7.6 ผลของการตัดแต่ละขั้น | `## A7.6 ผลของการตัดแต่ละขั้น` | พื้นที่สนาม จำนวนวง และจำนวนกรอบเมื่อผ่อนเงื่อนไข | `cv2.connectedComponentsWithStats`, `find_circles`, `shirt_boxes` |
| A7.7 กรณีที่วิธีนี้ล้มเหลว | `## A7.7 กรณีที่วิธีนี้ล้มเหลว` | กรอบบนแขนและไหล่ รวมถึงพิกเซลเขียวอ่อนที่กระจายบนฉากหลัง | `area_at_point`, `cv2.countNonZero` |
| ข้อผิดพลาดที่พบบ่อย | `## ข้อผิดพลาดที่พบบ่อย` | ตรวจพิกัดวง ขอบแถบลำตัว และกรณีที่ไม่พบวง | — |
| ตัวอย่างเต็ม | `## ตัวอย่างเต็ม: pipeline ทั้งหมดในฟังก์ชันเดียว` | พื้นที่สนาม ตำแหน่งลูกบอล และจำนวนกรอบเสื้อแต่ละสี | `analyze_football` |
| โจทย์ท้ายบท | `## โจทย์ท้ายบท` | ทดลองลดกรอบบนแขนและเทียบกรอบกับโมเดลตรวจจับผู้เล่น | — |
| บันทึกสำหรับผู้สอน | `## (สำหรับผู้สอน) บันทึกตัวเลขผลการทดลอง` | ไฟล์ JSON ที่เก็บผลการทดลองของบท | `json.dump` |

### A7.0 เตรียมเครื่องมือ

รันจากโฟลเดอร์ `notebooks` โดยอ่านภาพจาก `IMAGE_DIR` บันทึกภาพผลใน `OUTPUT_DIR` และเขียนตัวเลขลง `RESULT_FILE` ฟังก์ชัน `show` จัดภาพเทียบกันและสลับช่องสี BGR เป็น RGB ก่อนแสดงภาพสี สำหรับภาพช่องเดียวใช้ `cmap` และ `vmax` กำหนดมาตราสี ระบุ `save` เพื่อบันทึกภาพ

```python
import os

import cv2
import numpy as np

IMAGE_DIR = "../../images"
OUTPUT_DIR = "../images/results"
RESULT_FILE = "../results/app7.json"
```

### A7.1 โจทย์และภาพต้นฉบับ

ภาพต้นฉบับเป็นจุดอ้างอิงทั้งสำหรับเลือกบริเวณค้นหาและตรวจตำแหน่งกรอบ จุดกำเนิด $(0,0)$ อยู่ที่พิกเซลซ้ายบน ค่า $x$ เพิ่มไปทางขวาและ $y$ เพิ่มลงล่าง
`cv2.imread` อ่านภาพ และ `shape[:2]` ให้ความสูง $H$ ตามด้วยความกว้าง $W$ จำนวนตำแหน่งพิกเซล $N$ จึงเป็น

$$N=H W \tag{A7.1}$$

ตัวอย่าง ภาพสูง 2 พิกเซล กว้าง 3 พิกเซล มี $2\times3=6$ ตำแหน่ง การมีหลายช่องสีต่อพิกเซลไม่เปลี่ยนจำนวนตำแหน่ง

```python
image_path = os.path.join(IMAGE_DIR, "football_teamplay.jpeg")
img = cv2.imread(image_path)
if img is None:
    raise FileNotFoundError(f"อ่านภาพจาก {image_path} ไม่สำเร็จ")
H, W = img.shape[:2]
N = H * W  # สูตร (A7.1)
```

ภาพจริงกว้าง {{app7.image_width}} พิกเซล สูง {{app7.image_height}} พิกเซล เมื่อดูภาพพร้อมแกนพิกัด จะเห็นต้นไม้อยู่เหนือสนาม และลูกบอลลายขาว–น้ำเงินอยู่ด้านหน้าผู้เล่น
นับผู้เล่นด้วยตาได้ {{app7.n_players_true}} คน เป็นเสื้อขาว {{app7.n_white_true}} คน เสื้อส้มอมชมพู (coral) {{app7.n_coral_true}} คน และเสื้อเขียวอ่อน {{app7.n_lime_true}} คน
ลำดับการประมวลผล (pipeline) จึงเริ่มจากแยกสนามด้วยสีและตำแหน่ง จากนั้นหาวงกลมในส่วนล่างและตรวจลายสีในวง สุดท้ายหาชิ้นสีในแถบลำตัวแล้วเทียบกรอบกับคนที่เห็น

### A7.2 ขั้นที่ 1 แยกพื้นที่สนาม

ทั้งต้นไม้และหญ้ามีพิกเซลสีเขียว จากแกนพิกัดในภาพจึงเลือกบริเวณที่จะประมวลผล (region of interest หรือ ROI) ตั้งแต่แถว $y={{app7.pitch_y_cut}}$ ลงไป
แปลงภาพเป็น HSV ซึ่งแยกโทนสี (Hue) ความอิ่มตัว (Saturation) และความสว่าง (Value) สำหรับภาพ 8 บิตของ OpenCV โทนสีมีค่า 0–179 อีกสองช่องมีค่า 0–255
`cv2.inRange` (บทที่ 4 หัวข้อ 4.4 และใช้ต่อในบทที่ 8) สร้างภาพเลือกพิกเซล (mask) โดยให้ค่า 255 เมื่อโทนสีอยู่ในช่วง 32–85 ความอิ่มตัวอย่างน้อย 45 และความสว่างอย่างน้อย 35 ตำแหน่งอื่นมีค่า 0 จากนั้นล้างแถวเหนือ ROI

การทำ closing คือขยายบริเวณสีขาวแล้วหดกลับด้วยหน้าต่างเพื่อนบ้าน (kernel) เดิม ในที่นี้ใช้วงรี $19\times19$ เพื่อเชื่อมช่องว่างแคบในพื้นหญ้า
ฟังก์ชัน `fill_largest` หาขอบของแต่ละชิ้น (contour) ด้วย `findContours` โดยเก็บเฉพาะขอบนอก เลือกขอบที่ล้อมพื้นที่มากที่สุด แล้วใช้ `drawContours` ระบายทึบเพื่อเติมรูภายใน ถ้าไม่มีขอบให้คืน mask ว่าง
ให้ $P$ เป็นจำนวนพิกเซลที่ `countNonZero` นับได้หลังเติมรู เทียบกับจำนวนพิกเซลทั้งภาพ $N$ จะได้ร้อยละพื้นที่สนาม $p$

$$p=100P/N \tag{A7.2}$$

ตัวอย่าง หากเลือก 3 จาก 5 พิกเซล จะได้ $100\times3/5=60\%$ เมื่อนำ mask ไปใช้กับ `bitwise_and` ภาพผลจะคงสีเดิมเฉพาะพิกเซลที่เลือก

```python
def fill_largest(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(filled, [largest], -1, 255, cv2.FILLED)
    return filled


pitch_y_cut = 380
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
green_raw = cv2.inRange(hsv, (32, 45, 35), (85, 255, 255))
green_roi = green_raw.copy()
green_roi[:pitch_y_cut] = 0
pitch_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
green_closed = cv2.morphologyEx(green_roi, cv2.MORPH_CLOSE, pitch_kernel)
pitch_mask = fill_largest(green_closed)
P = cv2.countNonZero(pitch_mask)
p = 100 * P / N  # สูตร (A7.2)
pitch_only = cv2.bitwise_and(img, img, mask=pitch_mask)
```

![การเลือกพิกเซลสีเขียว จำกัดแถว เติมรู และแสดงพื้นที่สนาม](images/results/app7_pitch_segmentation.png)

เทียบแผงบนซ้ายกับบนขวา พิกเซลสีขาวบนต้นไม้หายไปเมื่อล้างแถวเหนือสนาม ในแผงล่าง บริเวณที่ระบายทึบรวมตำแหน่งลูกบอลไว้ ส่วนขาที่ต่อกับขอบบนของสนามยังทำให้ขอบเว้าเข้าไป พื้นที่ที่เลือกได้มี {{app7.pitch_px}} พิกเซล คิดเป็น {{app7.pitch_pct:.4f}}% ของภาพ

### A7.3 ขั้นที่ 2 หาลูกฟุตบอล

ลูกบอลมีทั้งขอบโค้งและลายสองสี เริ่มจากแปลงภาพเป็นระดับเทา แล้วใช้ Gaussian blur ซึ่งเฉลี่ยค่าโดยให้น้ำหนักเพื่อนบ้านใกล้มากกว่าไกล ใช้ kernel $5\times5$ และส่วนเบี่ยงเบนมาตรฐาน 1.5 พิกเซลเพื่อลดรายละเอียดเล็ก ๆ ของหญ้า
ฟังก์ชัน `find_circles` ใช้ `HoughCircles` แบบ `HOUGH_GRADIENT` โหวตหาศูนย์กลางจากขอบและทิศที่ความสว่างเปลี่ยน ค้นบนภาพเทาที่เบลอแล้วตั้งแต่แถว $y_{\rm cut}={{app7.pitch_y_cut}}$ เพื่อเก็บลายบนลูกบอลไว้
ตั้ง `dp=1.2` ให้หนึ่งช่องของตารางคะแนนแทนระยะ 1.2 พิกเซลตามแต่ละแกน และ `minDist=30` ให้ศูนย์กลางห่างกันอย่างน้อย 30 พิกเซล ใช้ `param1=90` เป็นเกณฑ์บนของวิธีหาขอบ Canny และ `param2=32` เป็นเกณฑ์รับคะแนนศูนย์กลาง ค้นรัศมี 20–40 พิกเซล

ปัดศูนย์กลางและรัศมีเป็นจำนวนเต็ม ตำแหน่งแนวนอนและรัศมียังใช้กับภาพเต็มได้ ส่วน $y_{\rm roi}$ นับจากแถวแรกของภาพย่อย ต้องบวกจำนวนแถวที่ตัดออกก่อนอ่านสีจากภาพเต็ม

$$y=y_{\rm roi}+y_{\rm cut} \tag{A7.3}$$

ระบายวงทึบเพื่ออ่านเฉพาะพิกเซลในวงจากภาพ HSV ให้ $S$ เป็นความอิ่มตัว $V$ เป็นความสว่าง และ $H_{\rm hue}$ เป็นโทนสี พิกเซลขาวมี $S<50$ และ $V>140$ ส่วนพิกเซลน้ำเงินมี $95\le H_{\rm hue}\le125$ และ $S>80$
ถ้ามีพิกเซลสีที่สนใจ $k$ จุดจากทั้งหมด $n$ จุดในวง สัดส่วน $f$ ของสีนั้นคือ

$$f=k/n \tag{A7.4}$$

ตัวอย่าง ถ้า $y_{\rm roi}=10$ และตัดด้านบน 380 แถว จะได้ $y=390$ ถ้าใน 4 จุดมีสีขาว 1 จุด สัดส่วนขาวเท่ากับ $1/4=0.25$ ในโค้ด ค่าเฉลี่ยของเงื่อนไขนับค่าจริงเป็น 1 และค่าเท็จเป็น 0 รับวงเมื่อสัดส่วนขาวเกิน 0.20 และน้ำเงินเกิน 0.05 พร้อมกัน

```python
def find_circles(blurred, y_cut):
    detected = cv2.HoughCircles(
        blurred[y_cut:], cv2.HOUGH_GRADIENT, dp=1.2, minDist=30,
        param1=90, param2=32, minRadius=20, maxRadius=40,
    )
    circles = []
    if detected is not None:
        for x, y_roi, radius in np.rint(detected[0]).astype(int).tolist():
            y = y_roi + y_cut  # สูตร (A7.3)
            circles.append((x, y, radius))
    return circles
```

```python
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 1.5)
pitch_circles = find_circles(blurred, pitch_y_cut)
verified_balls = []
for x, y, radius in pitch_circles:
    disk = np.zeros_like(gray)
    cv2.circle(disk, (x, y), radius, 255, cv2.FILLED)
    hue, saturation, value = hsv[disk > 0].T
    white = (saturation < 50) & (value > 140)
    blue = (hue >= 95) & (hue <= 125) & (saturation > 80)
    f_white = float(white.mean())  # สูตร (A7.4)
    f_blue = float(blue.mean())  # สูตร (A7.4)
    if f_white > 0.20 and f_blue > 0.05:
        verified_balls.append((x, y, radius, f_white, f_blue))
```

![บริเวณค้นหาหลังเบลอและวงที่ผ่านเกณฑ์สีขาวกับน้ำเงิน](images/results/app7_ball_detection.png)

ภาพซ้ายแสดงแถบค้นหาในภาพระดับเทา ส่วนวงสีเหลืองด้านขวาล้อมลูกบอลบนสนาม วงที่ผ่านมี {{app7.ball_verified_count}} วง ศูนย์กลางในภาพเต็มอยู่ที่ $({{app7.ball_x}},{{app7.ball_y}})$ รัศมี {{app7.ball_r}} พิกเซล ภายในวงมีสัดส่วนขาว {{app7.ball_white_frac:.4f}} และน้ำเงิน {{app7.ball_blue_frac:.4f}} จึงผ่านทั้งสองเกณฑ์

### A7.4 ขั้นที่ 3 นับกรอบตามสีเสื้อ

จากภาพต้นฉบับ เลือกแถบลำตัว $190\le y<370$ ด้วย `mask[190:370]` ซึ่งรวมแถว 190 ถึง 369 เริ่มที่เสื้อขาวโดยเลือก $S\le45$ และ $V\ge185$
ฟังก์ชัน `clean_shirt` เก็บสีเฉพาะในแถบลำตัว แล้วทำ opening (หดแล้วขยาย) ด้วยวงรี $5\times5$ เพื่อลดชิ้นสีเล็ก ตามด้วย closing ด้วยวงรี $9\times9$ เพื่อเชื่อมช่องว่างในชิ้นสี

ฟังก์ชัน `shirt_boxes` ใช้ `contourArea` วัดพื้นที่รูปหลายเหลี่ยมที่ขอบนอกล้อมไว้ พื้นที่ $A_i$ ของชิ้นที่ $i$ จึงมีหน่วยเป็นพิกเซลกำลังสอง (px²) และอาจเป็นทศนิยม ใช้ `boundingRect` หากรอบสี่เหลี่ยมล้อมชิ้นที่ผ่านพื้นที่ขั้นต่ำ $A_{\min}$ จำนวนกรอบ $B$ นับหนึ่งต่อเงื่อนไขที่เป็นจริง

$$B=\sum_i [A_i\ge A_{\min}] \tag{A7.5}$$

ตัวอย่าง พื้นที่ 599, 600 และ 601 px² ที่เกณฑ์ 600 px² ให้ $B=0+1+1=2$ กรอบ ในโน้ตบุ๊ก ภาพ White candidates at 600 ใช้ `rectangle` วาดกรอบและ `putText` เขียนพื้นที่ของแต่ละชิ้นเหนือกรอบ เพื่อเทียบไหล่ที่โดนแดดกับเสื้อขาวข้างกัน

```python
torso_start, torso_stop = 190, 370
open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))


def clean_shirt(raw, start, stop):
    band = np.zeros_like(raw)
    band[start:stop] = raw[start:stop]
    opened = cv2.morphologyEx(band, cv2.MORPH_OPEN, open_kernel)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, close_kernel)


def shirt_boxes(mask, min_area):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area >= min_area:  # สูตร (A7.5) เก็บหนึ่งกรอบต่อเงื่อนไขที่จริง
            x, y, width, height = cv2.boundingRect(contour)
            boxes.append((x, y, width, height, area))
    return sorted(boxes)
```

```python
white_raw = cv2.inRange(hsv, (0, 0, 185), (179, 45, 255))
white_clean = clean_shirt(white_raw, torso_start, torso_stop)
white_600 = shirt_boxes(white_clean, 600)
```

ที่เกณฑ์ 600 px² ได้ {{app7.n_white_torso_600}} กรอบ เมื่อไล่จากด้านขวาของภาพ กรอบขวาสุดครอบไหล่ที่โดนแดด พื้นที่ {{app7.white_sunlit_shoulder_area:.1f}} px² ส่วนกรอบถัดไปครอบเสื้อขาว พื้นที่ {{app7.white_fourth_shirt_area:.1f}} px² จึงลองเกณฑ์ 900 px² ซึ่งอยู่ระหว่างพื้นที่สองชิ้นนี้

```python
white_boxes = shirt_boxes(white_clean, 900)
```

เกณฑ์ใหม่เหลือ {{app7.n_white_torso_900}} กรอบ ไหล่หลุดจากเกณฑ์แต่เสื้อขาวข้าง ๆ ยังอยู่ สำหรับ coral โทนสีแดงอยู่ที่ปลายทั้งสองด้านของมาตรา จึงใช้ `bitwise_or` รวมช่วง 0–18 กับ 165–179 โดยกำหนด $S\ge75$ และ $V\ge130$ ทั้งคู่ ใช้แถบลำตัวเดิมและคงเกณฑ์เริ่มต้น 600 px² สำหรับสีนี้

```python
coral_low = cv2.inRange(hsv, (0, 75, 130), (18, 255, 255))
coral_high = cv2.inRange(hsv, (165, 75, 130), (179, 255, 255))
coral_raw = cv2.bitwise_or(coral_low, coral_high)
coral_clean = clean_shirt(coral_raw, torso_start, torso_stop)
coral_boxes = shirt_boxes(coral_clean, 600)
```

![ชิ้นสีในแถบลำตัวและกรอบเสื้อขาวกับเสื้อส้มอมชมพู](images/results/app7_shirt_masks.png)

ทั้งสี่แผงขยายแถบลำตัว คอลัมน์ซ้ายเป็น mask หลังทำความสะอาด คอลัมน์ขวาแสดงกรอบที่ผ่านเกณฑ์ แถวบนมีกรอบสีฟ้าบนเสื้อขาว ส่วนแถวล่างมีกรอบสีส้ม {{app7.n_coral_torso_600}} กรอบ เทียบกับเสื้อ coral ที่นับด้วยตาได้ {{app7.n_coral_true}} คน

สำหรับเสื้อเขียวอ่อน เลือกโทนสี 30–42 ความอิ่มตัว 40–120 และความสว่าง 110–230 แล้วใช้แถบลำตัว การทำความสะอาด และเกณฑ์พื้นที่เดียวกับ coral

```python
lime_raw = cv2.inRange(hsv, (30, 40, 110), (42, 120, 230))
lime_clean = clean_shirt(lime_raw, torso_start, torso_stop)
lime_boxes = shirt_boxes(lime_clean, 600)
```

หลังทำความสะอาด ชิ้นสีเขียวอ่อนที่เหลือกระจายห่างกัน ได้ {{app7.n_lime_torso_600}} กรอบ จำนวนกรอบของแต่ละสีจึงต้องตรวจซ้ำว่าตรงกับเสื้อของใครในภาพ

### A7.5 ผลลัพธ์และการประเมิน

การซ้อนผลบนภาพเดิมทำให้ตรวจได้ทั้งจำนวนและตำแหน่ง ให้ `overlay` เป็นสำเนาภาพที่ทาสีเขียวเฉพาะสนาม และ `img` เป็นภาพต้นฉบับ
ฟังก์ชัน `tint_pitch` ใช้ `cv2.addWeighted` ผสมแต่ละช่องสีด้วยน้ำหนักชั้นสี $\alpha=0.18$ น้ำหนักต้นฉบับ $1-\alpha$ และค่าชดเชยศูนย์ สำหรับภาพ 8 บิต ผลจะปัดเป็นจำนวนเต็ม

$$\mathrm{blend}=\operatorname{round}\!\left(\alpha\,\mathrm{overlay}+(1-\alpha)\,\mathrm{img}\right) \tag{A7.6}$$

ตัวอย่าง ช่องสีเขียวของชั้นสีมีค่า 180 และต้นฉบับมีค่า 100 ค่าผสมคือ $0.18(180)+0.82(100)=114.4$ เมื่อปัดแล้วได้ 114

```python
def tint_pitch(img, mask, alpha):
    overlay = img.copy()
    overlay[mask > 0] = (0, 180, 0)
    blend = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)  # สูตร (A7.6)
    return blend
```

![สนามที่เลือกและภาพซ้อนสนาม ลูกบอล และกรอบเสื้อทุกสี](images/results/app7_final_summary.png)

ดูภาพซ้ายเพื่อเทียบขอบสนามกับสีเขียวที่ซ้อนบนภาพขวา วงสีเหลืองอยู่ที่ลูกบอล กรอบสีฟ้าล้อมเสื้อขาว ส่วนกรอบสีส้มปรากฏทั้งบนเสื้อและแขน

| งาน | ค่าอ้างอิงจากภาพ | ผลของโปรแกรม |
|---|---|---|
| พื้นที่สนาม | ไม่มี mask อ้างอิงรายพิกเซล | {{app7.pitch_pct:.4f}}% ของภาพ |
| ลูกบอล | เห็นลูกลายขาว–น้ำเงินบนสนาม | {{app7.ball_verified_count}} วง ตรงตำแหน่งลูกบอล |
| เสื้อขาว | {{app7.n_white_true}} คน | {{app7.n_white_torso_900}} กรอบ |
| เสื้อ coral | {{app7.n_coral_true}} คน | {{app7.n_coral_torso_600}} กรอบ |
| เสื้อเขียวอ่อน | {{app7.n_lime_true}} คน | {{app7.n_lime_torso_600}} กรอบ |

จำนวนลูกบอลและกรอบเสื้อขาวตรงกับที่นับด้วยตา ส่วน coral มีกรอบเกินและเสื้อเขียวอ่อนตกหล่น สำหรับสนาม ร้อยละในตารางวัดสัดส่วนพื้นที่ที่เลือก การประเมินความแม่นของขอบต้องมี mask อ้างอิง

### A7.6 ผลของการตัดแต่ละขั้น

การทดลองตัดเงื่อนไขออกทีละอย่าง (ablation) ช่วยแยกผลของตำแหน่งออกจากผลของสี สำหรับสนาม ให้สีเขียวจากทุกแถวผ่านเข้า closing แล้วใช้ `connectedComponentsWithStats` แบ่งกลุ่มพิกเซลที่ติดกัน
คอลัมน์ `CC_STAT_AREA` บอกจำนวนพิกเซลในแต่ละกลุ่ม ข้ามแถวพื้นหลังแล้ววัดกลุ่มใหญ่ที่สุดก่อนเติมรู จากนั้นวัด mask หลังเติมรูด้วยสูตร (A7.2)
สำหรับลูกบอล เริ่มจากข้ามการตรวจสีภายใน ROI เดิม แล้วจึงขยายบริเวณค้นหาเป็นภาพเต็ม สำหรับเสื้อ เปรียบเทียบแถบลำตัวกับภาพเต็มทีละสีที่เกณฑ์พื้นที่เดียวกัน

ถ้า $B_{\rm full}$ คือจำนวนกรอบบนภาพเต็ม และ $B_{\rm band}$ คือจำนวนกรอบในแถบลำตัว ผลต่างสุทธิคือ

$$\Delta=B_{\rm full}-B_{\rm band} \tag{A7.7}$$

ตัวอย่าง ถ้าในแถบมี 2 กรอบและภาพเต็มมี 5 กรอบ จะเพิ่มสุทธิ $5-2=3$ กรอบ

```python
closed_full = cv2.morphologyEx(green_raw, cv2.MORPH_CLOSE, pitch_kernel)
_, _, stats, _ = cv2.connectedComponentsWithStats(closed_full)
closed_pixels = int(max(stats[1:, cv2.CC_STAT_AREA], default=0))
filled_full = fill_largest(closed_full)
filled_pixels = cv2.countNonZero(filled_full)
closed_pct = 100 * closed_pixels / N  # สูตร (A7.2)
filled_pct = 100 * filled_pixels / N  # สูตร (A7.2)
```

```python
white_full = clean_shirt(white_raw, 0, H)
coral_full = clean_shirt(coral_raw, 0, H)
white_full_600 = shirt_boxes(white_full, 600)
white_full_900 = shirt_boxes(white_full, 900)
coral_full_600 = shirt_boxes(coral_full, 600)
for label, band_boxes, full_boxes in [
    ("White / 900", white_boxes, white_full_900),
    ("White / 600", white_600, white_full_600),
    ("Coral / 600", coral_boxes, coral_full_600),
]:
    B_full, B_band = len(full_boxes), len(band_boxes)
    delta = B_full - B_band  # สูตร (A7.7)
```

![ผลเมื่อใช้ทุกแถว ข้ามการตรวจสีลูกบอล และค้นเสื้อบนภาพเต็ม](images/results/app7_ablation_why.png)

แผงบนซ้ายมีสีสนามลามขึ้นไปบนต้นไม้ เมื่อใช้ทุกแถว กลุ่มใหญ่สุดหลัง closing มีพื้นที่ {{app7.pitch_no_roi_closed_pct:.4f}}% ของภาพ หลังเติมรูได้ {{app7.pitch_no_roi_pct:.4f}}% เทียบกับ {{app7.pitch_pct:.4f}}% เมื่อจำกัดแถวและเติมรูเหมือนเดิม
แผงบนขวามีวงกระจายบนหญ้า เมื่อใช้ ROI เดิม การข้ามเกณฑ์สีทำให้จำนวนวงเพิ่มจาก {{app7.ball_verified_count}} เป็น {{app7.ball_roi_hough_p32}} วง แผงล่างซ้ายขยายการค้นหาเป็นภาพเต็มโดยยังข้ามเกณฑ์สี พบ {{app7.ball_full_hough_p32}} วง
แผงล่างขวาใช้เกณฑ์ 600 px² และมีกรอบลงไปถึงกางเกงและถุงเท้า

| สีเสื้อและเกณฑ์พื้นที่ | กรอบในแถบลำตัว | กรอบบนภาพเต็ม |
|---|---:|---:|
| ขาว 900 px² | {{app7.n_white_torso_900}} | {{app7.n_white_full_900}} |
| ขาว 600 px² | {{app7.n_white_torso_600}} | {{app7.n_white_full_600}} |
| coral 600 px² | {{app7.n_coral_torso_600}} | {{app7.n_coral_full_600}} |

อ่านตารางตามแนวนอน แม้คงเกณฑ์พื้นที่ไว้ จำนวนกรอบก็เพิ่มขึ้นทุกแถวเมื่อเปิดให้ชิ้นสีนอกแถบลำตัวผ่านเข้ามา

### A7.7 กรณีที่วิธีนี้ล้มเหลว

เพื่อหาว่ากรอบเกินหรือตกหล่นตรงไหน ให้นำกรอบที่ตรวจเสร็จแล้วไปเทียบกับภาพต้นฉบับ ฟังก์ชัน `area_at_point` คืนพื้นที่ contour ของชิ้นที่มีกรอบครอบจุดที่ระบุด้วยตา จึงอ่านพื้นที่ของเสื้อ coral ไหล่สว่าง และเสื้อขาวข้างไหล่ได้
สำหรับคนขวาสุด วางกรอบอ้างอิงคร่าว ๆ รอบลำตัวที่ $800\le x<860$ และ $240\le y<370$ กรอบอาจรวมผิวหรือฉากหลังด้วย
ให้ $L_{\rm total}$ เป็นจำนวนพิกเซลที่เข้าเกณฑ์เขียวอ่อนในแถบลำตัวก่อนทำความสะอาด และ $L_{\rm inside}$ เป็นจำนวนที่อยู่ในกรอบอ้างอิง จำนวนที่อยู่นอกกรอบคือ

$$L_{\rm outside}=L_{\rm total}-L_{\rm inside} \tag{A7.8}$$

ตัวอย่าง ถ้าในแถบมี 10 พิกเซลที่ผ่านเกณฑ์สีและอยู่ในกรอบ 3 พิกเซล จะเหลือนอกกรอบ $10-3=7$ พิกเซล

```python
lime_band = lime_raw[torso_start:torso_stop]
lime_total = cv2.countNonZero(lime_band)
lime_inside = cv2.countNonZero(lime_raw[240:370, 800:860])
lime_outside = lime_total - lime_inside  # สูตร (A7.8)
lime_contours, _ = cv2.findContours(lime_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
lime_max_area = max((cv2.contourArea(contour) for contour in lime_contours), default=0.0)
```

![พิกเซลเขียวอ่อนก่อนและหลังทำความสะอาด และไหล่ที่ถูกนับเพิ่มเมื่อลดเกณฑ์เสื้อขาว](images/results/app7_failure_cases.png)

- **เสื้อ coral กับสีผิว** ย้อนดูแผงล่างขวาใน A7.4 กรอบบนเสื้อผู้เล่นตรงกลางครอบชิ้นสีปะการัง ชิ้นสีในกรอบวัดได้ {{app7.coral_main_blob_area:.1f}} px² ส่วนอีก {{app7.n_coral_arms}} กรอบอยู่บนแขน การนับกรอบทั้งหมดจึงทำให้นับคนเกิน
- **เสื้อเขียวอ่อนกับฉากหลัง** ภาพขยายแผงซ้ายระบายพิกเซลที่ผ่านเกณฑ์สีดิบเป็นสีเขียว เมื่อนับตลอดความกว้างแถบลำตัวมี {{app7.lime_raw_torso_px}} พิกเซล อยู่ในกรอบแดง {{app7.lime_on_shirt_px}} พิกเซล และอยู่นอกกรอบ {{app7.lime_off_shirt_px}} พิกเซล แผงกลางแสดง mask หลังทำความสะอาด ชิ้นใหญ่ที่สุดทั้งแถบมีพื้นที่ {{app7.lime_clean_max_area:.1f}} px² จึงไม่มีชิ้นใดถึง 600 px²
- **ไหล่สว่างกับเสื้อขาว** ในแผงขวาที่ทดลองลดเกณฑ์เสื้อขาวเป็น 600 px² ไหล่ของผู้เล่นขวาสุดมีพื้นที่ชิ้นสีขาว {{app7.white_sunlit_shoulder_area:.1f}} px² ส่วนชิ้นเสื้อขาวที่อยู่ติดกันทางซ้ายมีพื้นที่ {{app7.white_fourth_shirt_area:.1f}} px² เกณฑ์ 900 px² แยกสองชิ้นนี้ได้ในภาพนี้ หากระยะกล้องเปลี่ยน ทั้งพื้นที่เสื้อและตำแหน่งแถบลำตัวอาจเปลี่ยนตาม

### ฟังก์ชันของ OpenCV ที่ใช้ในบทนี้

| ฟังก์ชัน | ทำอะไร | พารามิเตอร์สำคัญ | ใช้ในหัวข้อ |
|---|---|---|---|
| `cv2.imread` | อ่านภาพสี | ที่อยู่ไฟล์ภาพ | A7.1 |
| `cv2.cvtColor` | แปลงระบบสีหรือสลับลำดับช่อง | `COLOR_BGR2RGB`, `COLOR_BGR2HSV`, `COLOR_BGR2GRAY` | A7.0–A7.3 |
| `cv2.inRange` | เลือกพิกเซลที่ทุกช่องอยู่ในช่วง | ขอบล่างและขอบบนของ HSV รวมค่าปลาย | A7.2, A7.4 |
| `cv2.getStructuringElement`, `cv2.morphologyEx` | สร้าง kernel และทำ opening หรือ closing | `MORPH_ELLIPSE`, ขนาด kernel, `MORPH_OPEN` หรือ `MORPH_CLOSE` | A7.2, A7.4, A7.6 |
| `cv2.findContours`, `cv2.contourArea` | หาขอบนอกและวัดพื้นที่ภายในขอบ | `RETR_EXTERNAL` เก็บขอบนอก ส่วน `CHAIN_APPROX_SIMPLE` ย่อช่วงเส้นตรง | A7.2, A7.4, A7.6, A7.7 |
| `cv2.drawContours` | ระบายบริเวณสนาม | รายการ contour ที่เลือก สี 255 และ `FILLED` | A7.2, A7.6 |
| `cv2.countNonZero` | นับตำแหน่งที่มีค่าต่างจากศูนย์ | mask หรือส่วนของ mask ที่ต้องการวัด | A7.2, A7.6, A7.7 |
| `cv2.bitwise_and`, `cv2.bitwise_or` | เก็บสีต้นฉบับเฉพาะสนาม หรือรวม mask ของ coral | `mask=pitch_mask` สำหรับสนาม หรือ mask ของโทนสีแดงทั้งสองช่วงสำหรับ coral | A7.2, A7.4 |
| `cv2.GaussianBlur`, `cv2.HoughCircles` | ลดรายละเอียดแล้วหาวงจากขอบ | ขนาด kernel, ส่วนเบี่ยงเบนมาตรฐาน, `HOUGH_GRADIENT`, เกณฑ์คะแนนและช่วงรัศมี | A7.3 ทำทั้งสองขั้น ส่วน A7.6 ใช้ `HoughCircles` กับภาพที่เบลอไว้ |
| `cv2.circle` | ระบายวงเพื่ออ่านสีหรือวาดเส้นรอบวง | ศูนย์กลาง รัศมี สี และความหนาหรือ `FILLED` | A7.3, A7.5, A7.6 |
| `cv2.boundingRect` | หากรอบล้อม contour | คืนมุมซ้ายบน ความกว้าง และความสูง | A7.4, A7.6 |
| `cv2.rectangle`, `cv2.putText` | วาดกรอบและเขียนพื้นที่หรือป้ายลูกบอล | มุมกรอบ หรือข้อความกับตำแหน่ง สีและความหนา | A7.4–A7.7 |
| `cv2.addWeighted` | ผสมชั้นสีสนามกับภาพต้นฉบับ | น้ำหนักสองภาพและค่าชดเชย 0 | A7.5, A7.6 |
| `cv2.connectedComponentsWithStats` | แยกกลุ่มพิกเซลที่ติดกันพร้อมวัดขนาด | mask หลัง closing และคอลัมน์ผล `CC_STAT_AREA` | A7.6 |

### ข้อผิดพลาดที่พบบ่อย

| อาการ | สาเหตุ | วิธีแก้ |
|---|---|---|
| วงที่พบตรงกับลูกบอลในภาพย่อย แต่อ่านสีเหนือบอลในภาพเต็ม | แถวแรกของ `blurred[y_cut:]` มีพิกัดภายในเป็นศูนย์ | บวก `y_cut` กลับก่อนวางวงบนภาพเต็มตามสูตร (A7.3) |
| ขอบแถบหรือกรอบคลาดไปหนึ่งพิกเซล | `mask[start:stop]` ไม่รวมแถว `stop` แต่มุมปลายของ `rectangle` อยู่ในกรอบ | ใช้แถวสุดท้าย `stop - 1` และวาดกรอบถึง `(x + width - 1, y + height - 1)` |
| อ่านวงไม่ได้เมื่อไม่มีผลตรวจ | `HoughCircles` คืน `None` เมื่อไม่พบวง | ตรวจ `is not None` ก่อนอ่านวง แล้ววนวาดเฉพาะรายการที่ผ่านเกณฑ์สี ซึ่งอาจว่างได้ |

### ตัวอย่างเต็ม: pipeline ทั้งหมดในฟังก์ชันเดียว

รันเซลล์นี้จากโฟลเดอร์ `notebooks` ได้โดยลำพัง เครื่องหมาย `|=` รวม mask ของ coral ทั้งสองช่วงเช่นเดียวกับ `bitwise_or` ฟังก์ชันคืนจำนวนพิกเซลสนาม รายการลูกบอลในรูป $(x,y,r)$ และจำนวนกรอบแต่ละสี

```python
import cv2
import numpy as np

IMAGE_PATH = "../../images/football_teamplay.jpeg"
def analyze_football(path, white_min_area=900, y_cut=380):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"อ่านภาพจาก {path} ไม่สำเร็จ")
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (32, 45, 35), (85, 255, 255))
    green[:y_cut] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    closed = cv2.morphologyEx(green, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pitch = np.zeros_like(green)
    if contours:
        cv2.drawContours(pitch, [max(contours, key=cv2.contourArea)], -1, 255, cv2.FILLED)
    blur = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 1.5)
    circles = cv2.HoughCircles(blur[y_cut:], cv2.HOUGH_GRADIENT, 1.2, 30,
                               param1=90, param2=32, minRadius=20, maxRadius=40)
    balls = []
    if circles is not None:
        for x, y_roi, radius in np.rint(circles[0]).astype(int).tolist():
            disk = np.zeros_like(green)
            cv2.circle(disk, (x, y_roi + y_cut), radius, 255, cv2.FILLED)
            hue, sat, val = hsv[disk > 0].T
            blue = (hue >= 95) & (hue <= 125) & (sat > 80)
            if ((sat < 50) & (val > 140)).mean() > 0.20 and blue.mean() > 0.05:
                balls.append((x, y_roi + y_cut, radius))
    white = cv2.inRange(hsv, (0, 0, 185), (179, 45, 255))
    coral = cv2.inRange(hsv, (0, 75, 130), (18, 255, 255))
    coral |= cv2.inRange(hsv, (165, 75, 130), (179, 255, 255))
    lime = cv2.inRange(hsv, (30, 40, 110), (42, 120, 230))
    counts = {}
    for name, mask, minimum in [("white", white, white_min_area),
                                ("coral", coral, 600), ("lime", lime, 600)]:
        mask[:190] = 0
        mask[370:] = 0
        for operation, size in [(cv2.MORPH_OPEN, 5), (cv2.MORPH_CLOSE, 9)]:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            mask = cv2.morphologyEx(mask, operation, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        counts[name] = sum(cv2.contourArea(contour) >= minimum for contour in contours)
    return {"pitch_pixels": cv2.countNonZero(pitch), "balls": balls, "shirt_counts": counts}
print(analyze_football(IMAGE_PATH))
```

ผลเมื่อรันด้วยค่าเริ่มต้น

```text
{'pitch_pixels': {{app7.pitch_px}}, 'balls': [({{app7.ball_x}}, {{app7.ball_y}}, {{app7.ball_r}})], 'shirt_counts': {'white': {{app7.n_white_torso_900}}, 'coral': {{app7.n_coral_torso_600}}, 'lime': {{app7.n_lime_torso_600}}}}
```

ลองเปลี่ยน `white_min_area` เป็น 600 แล้วเทียบจำนวนกรอบเสื้อขาวกับผลใน A7.4

### โจทย์ท้ายบท

1. ใช้ระบบสี YCrCb ซึ่งแยกความสว่าง Y ออกจากองค์ประกอบสี Cr และ Cb (บทที่ 4) สร้าง mask สีผิวแล้วลบออกจาก mask ของ coral เทียบภาพก่อนและหลังว่ากรอบบนแขนหายไปกี่กรอบ และกรอบที่อยู่บนเสื้อยังเหลือหรือไม่
2. นำภาพเดียวกันไปใช้กับโมเดลตรวจจับวัตถุในสัปดาห์ถัดไป เทียบตำแหน่งกรอบผู้เล่น โดยเฉพาะคนที่ยืนซ้อนกันหรือเสื้ออยู่ในเงา ระบุจากภาพว่ากรอบใดตรงกับคน กรอบใดเกิน และคนใดตกหล่น

### (สำหรับผู้สอน) บันทึกตัวเลขผลการทดลอง

เซลล์สุดท้ายรวบรวมผลจากการประมวลผลและการตรวจตำแหน่งด้วยตา เลือกพิกัด รัศมี และสัดส่วนสีของลูกบอลจากวงที่ผ่านเกณฑ์ ปัดค่าทศนิยมเป็น 4 ตำแหน่งก่อนเขียนลง `../results/app7.json` สำหรับ README และสไลด์

> **ลองรัน:** เปิด `notebooks/app7_football.ipynb` แล้วรันหัวข้อ A7.0 ถึง A7.7 ตามลำดับ จากนั้นรันตัวอย่างเต็มและเทียบผลกับตาราง A7.5
