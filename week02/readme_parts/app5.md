## แอปพลิเคชัน 5 — นับลูกบอลบนกระดานเกมแยกตามสี

> **โจทย์:** จากภาพหน้าจอ `game0.jpg` จะหาตำแหน่งลูกบอลบนกระดานด้านบนและนับแยกตามสีได้อย่างไร โดยไม่นับลูกที่ตัวปล่อยและวัตถุด้านล่าง?

Notebook: [notebooks/app5_bubble_counter.ipynb](notebooks/app5_bubble_counter.ipynb) · สไลด์: {{deck.app5_link}}

**แผนที่ของบท**

| หัวข้อ | หัวข้อในโน้ตบุ๊ก | สิ่งที่ได้เห็นเมื่อรัน | ฟังก์ชันหลัก |
|---|---|---|---|
| A5.0 เปิดภาพ | `## A5.0 เตรียมเครื่องมือ` | ภาพต้นฉบับพร้อมแกนพิกัดและขนาดภาพ | `cv2.imread` |
| ลำดับงาน | `## ภาพรวมของ pipeline` | เส้นทางจากภาพกระดานไปถึงจำนวนลูกแต่ละสี | — |
| A5.1 เลือกกระดาน | `## A5.1 ขั้นที่ 1 ตัดกระดานและลดสัญญาณรบกวน` | กรอบพื้นที่นับและภาพระดับเทาก่อน–หลังเบลอ | `cv2.GaussianBlur` |
| A5.2 หาตำแหน่ง | `## A5.2 ขั้นที่ 2 หาตำแหน่งลูกบอลด้วย HoughCircles` | วงที่ตรวจพบและบริเวณอ่านสีภายในแต่ละวง | `cv2.HoughCircles` |
| A5.3 อ่านสี | `## A5.3 ขั้นที่ 3 อ่านสีภายในลูกบอล` | ค่าโทนสีหนึ่งค่าต่อลูก | `cv2.cvtColor` |
| A5.4 จัดกลุ่มสี | `## A5.4 ขั้นที่ 4 จัดกลุ่มบนวงล้อสี` | ตำแหน่งบนวงล้อและกราฟแจกแจงโทนสี | `cv2.kmeans` |
| A5.5 ตรวจผลนับ | `## A5.5 ผลลัพธ์การจำแนกและนับจำนวน` | ป้ายบนภาพและจำนวนรายสีเทียบกับการนับด้วยตา | `np.count_nonzero` |
| A5.6 ทดลองเปลี่ยนเงื่อนไข | `## A5.6 ผลของการตัดขั้นและความไวของการหาวงกลม` | จำนวนวงเมื่อปรับวิธีตรวจ และจำนวนป้ายที่เปลี่ยนเมื่อปรับวิธีอ่านหรือจัดกลุ่มสี | `detect_circles` |
| A5.7 ตรวจกรณีล้มเหลว | `## A5.7 กรณีที่วิธีนี้ล้มเหลว` | ตำแหน่งที่พลาดบนภาพมืดและสมาชิกเมื่อเปลี่ยนจำนวนกลุ่ม | `match_centers` |
| ข้อผิดพลาดที่พบบ่อย | `## ข้อผิดพลาดที่พบบ่อย` | วิธีตรวจพิกัด สี และป้ายกำกับ | — |
| ตัวอย่างเต็ม | `## ตัวอย่างเต็ม: pipeline ทั้งหมดในฟังก์ชันเดียว` | จำนวนลูกแต่ละสีจากไฟล์ภาพ | `count_bubbles` |
| โจทย์ท้ายบท | `## โจทย์ท้ายบท` | โจทย์เรียงลูกตามแถวและหาสีของลูกที่จะยิง | — |
| บันทึกสำหรับผู้สอน | `## (สำหรับผู้สอน) บันทึกตัวเลขผลการทดลอง` | ไฟล์ค่าผลการทดลอง | `json.dump` |

### A5.0 เตรียมเครื่องมือ

รันจากโฟลเดอร์ `notebooks` โดยอ่านภาพจาก `IMAGE_DIR` บันทึกภาพผลใน `OUTPUT_DIR` และเขียนตัวเลขลง `RESULT_FILE` ฟังก์ชัน `show` จัดภาพเทียบกันและสลับช่องสี BGR เป็น RGB ก่อนแสดงภาพสี สำหรับภาพช่องเดียวใช้ `cmap` และ `vmax` กำหนดมาตราสี ระบุ `save` เพื่อบันทึกภาพ

```python
import os

import cv2
import numpy as np

IMAGE_DIR = "../../images"
image_path = os.path.join(IMAGE_DIR, "game0.jpg")
img = cv2.imread(image_path)
if img is None:
    raise FileNotFoundError(f"อ่านไฟล์ภาพไม่ได้ที่ {image_path}")

h, w = img.shape[:2]
```

ภาพต้นฉบับในโน้ตบุ๊กกว้าง {{app5.image_width}} พิกเซล สูง {{app5.image_height}} พิกเซล ไล่สายตาจากแถวลูกบอลสีเหลืองแถวล่างสุดลงไปจะเห็นจุดเล็ง ลูกที่ตัวปล่อย และไอคอนรูปตา ตำแหน่งของแถวสีเหลืองจึงช่วยกำหนดว่าจะตัดกระดานตรงไหน

### ภาพรวมของ pipeline

pipeline คือลำดับงานที่ใช้ผลจากขั้นก่อนหน้าเป็นข้อมูลให้ขั้นถัดไป

1. ตัดส่วนกระดาน เก็บภาพสีไว้ แล้วทำภาพระดับเทาให้เรียบเพื่อหาขอบ
2. หาวงกลมจากขอบลูกบอล เก็บพิกัดศูนย์กลางและรัศมี
3. ใช้พิกัดและรัศมีเลือกพิกเซลด้านในของแต่ละลูก แล้วหาสีตัวแทน
4. จัดกลุ่มลูกที่มีโทนสีใกล้กัน ตั้งชื่อสีของกลุ่ม แล้วนับสมาชิก

### A5.1 ขั้นที่ 1 ตัดกระดานและลดสัญญาณรบกวน

เลือกพื้นที่สนใจ (region of interest หรือ ROI) ให้ครอบคลุมทุกคอลัมน์และสิ้นสุดใต้แถวลูกบอลล่างสุด การตัดด้วย `img[:roi_y_end, :]` เริ่มที่แถวศูนย์และหยุดก่อนแถว $y_{\rm end}$ ตามหลักการตัดอาร์เรย์ในบทที่ 3 ดังนั้นแถวสุดท้ายที่เก็บคือ

$$y_{\rm last}=y_{\rm end}-1 \tag{A5.1}$$

ตัวอย่าง เมื่อกำหนดขอบที่ 820 จะเก็บถึงแถว $820-1=819$ สร้างสำเนาภาพสีไว้อ่านสี แล้วแปลงอีกภาพเป็นความสว่างช่องเดียวด้วย `cvtColor` ตามบทที่ 4 ฟังก์ชัน `GaussianBlur` เฉลี่ยพิกเซลในหน้าต่าง $5\times5$ โดยให้น้ำหนักใกล้จุดกลางมากกว่า ใช้ส่วนเบี่ยงเบนมาตรฐาน 1.5 พิกเซลตามบทที่ 10

```python
roi_y_end = 820
y_last = roi_y_end - 1  # สูตร (A5.1)
roi = img[:roi_y_end, :].copy()
gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
blur_roi = cv2.GaussianBlur(gray_roi, (5, 5), 1.5)
```

![กรอบกระดานและภาพระดับเทาก่อนและหลังเบลอ](images/results/app5_roi_and_blur.png)

ขอบล่างของกรอบสีเขียวในภาพซ้ายอยู่ใต้แถวสีเหลืองและยังครอบจุดเล็งเล็ก ๆ ส่วนตัวปล่อยอยู่ด้านนอก ภาพกลางและภาพขวากว้าง {{app5.image_width}} พิกเซล สูง {{app5.roi_y_end}} พิกเซลเท่ากัน ในภาพขวารายละเอียดบนผิวลูกบอลนุ่มลง แต่ยังเห็นขอบระหว่างลูกที่ชิดกัน จึงใช้ภาพนี้หาตำแหน่งแล้วกลับมาอ่านสีที่พิกัดเดียวกันใน ROI สี

### A5.2 ขั้นที่ 2 หาตำแหน่งลูกบอลด้วย HoughCircles

`HoughCircles` แบบ `HOUGH_GRADIENT` ใช้ทิศทางที่ความสว่างเพิ่มเร็วที่สุดตรงขอบ (gradient) เพื่อให้คะแนนตำแหน่งที่อาจเป็นศูนย์กลาง แล้วประมาณรัศมีตามบทที่ 14 ขอบหลายส่วนของลูกที่ชิดกันจึงช่วยระบุวงเดียวกันได้

| พารามิเตอร์ | ความหมายในการตรวจภาพนี้ |
|---|---|
| `dp=1.2` | อัตราส่วนความละเอียดของภาพต่อตารางสะสมคะแนน ตารางจึงหยาบกว่าภาพเล็กน้อย |
| `minDist=55` | ระยะขั้นต่ำระหว่างศูนย์กลางเป็นพิกเซล ช่วยลดการพบหลายวงบนลูกเดียวกัน |
| `param1=80` | เกณฑ์สูงของวิธีหาขอบ Canny ภายในฟังก์ชัน |
| `param2=30` | เกณฑ์คะแนนสำหรับยอมรับศูนย์กลาง |
| `minRadius=28`, `maxRadius=46` | ช่วงรัศมีเป็นพิกเซลที่ครอบคลุมลูกบนกระดาน และกันจุดเล็งขนาดเล็กออก |

แต่ละวงมีศูนย์กลาง $(x,y)$ และรัศมี $r$ ปัดทั้งสามค่าเป็นจำนวนเต็มเพื่อวาดวงด้วย `circle` แล้วเลือกวงที่ $r\geq39$ มาตรวจด้วยตา วงเหล่านี้ยังอยู่ในผลนับ สำหรับการอ่านสี ใช้ mask หรือภาพช่องเดียวที่ระบุตำแหน่งที่เลือก กำหนดค่า 255 ภายในวงชั้นในและ 0 ภายนอก รัศมีชั้นในคือ

$$r_{\rm inner}=\max(1,\lfloor0.65r\rfloor) \tag{A5.2}$$

ตัวอย่าง เมื่อ $r=35$ พิกเซล จะได้ $0.65\times35=22.75$ จึงเก็บสีในรัศมี 22 พิกเซล ฟังก์ชัน `bitwise_and` ใช้ mask คัดลอกเฉพาะพิกเซลที่เลือกมาแสดงตามบทที่ 8

```python
def detect_circles(blurred, min_dist=55, param1=80, param2=30):
    found = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=min_dist,
                             param1=param1, param2=param2, minRadius=28, maxRadius=46)
    if found is None:
        return np.empty((0, 3), dtype=int)
    return np.round(found[0]).astype(int)

def inner_radius(r):
    return max(1, int(0.65 * r))  # สูตร (A5.2)

circles_int = detect_circles(blur_roi)
n_total = len(circles_int)
```

![วงกลมที่ตรวจพบและพื้นที่เก็บตัวอย่างสีด้านใน](images/results/app5_hough_circles.png)

ทั้งสองภาพขยายส่วนเดียวกันที่มุมบนซ้ายของกระดาน ภาพซ้ายแสดงศูนย์กลางสีแดงและเส้นรอบวงสีเขียว ภาพขวาแสดงเฉพาะแผ่นสีด้านในบนพื้นดำ เมื่อวัดทั้งกระดานตรวจได้ {{app5.n_total}} วง รัศมีเฉลี่ย {{app5.radius_mean:.4f}} พิกเซล อยู่ระหว่าง {{app5.radius_min}} ถึง {{app5.radius_max}} พิกเซล วงที่ผ่านเกณฑ์สำหรับตรวจด้วยตามี {{app5.n_oversized_circles}} วง เมื่อเรียงจากใหญ่ไปเล็กมีรัศมี {{app5.radius_max}} และ {{app5.radius_second_oversized}} พิกเซลตามลำดับ

### A5.3 ขั้นที่ 3 อ่านสีภายในลูกบอล

ขอบและแสงสะท้อนมีสีต่างจากเนื้อลูกบอล จึงเฉลี่ยช่องสี BGR เฉพาะพิกเซลในวงชั้นในก่อนแปลงเป็น HSV ตามบทที่ 4 ระบบ HSV แยกโทนสี (Hue, $H$) ความอิ่มสี (Saturation, $S$) และความสว่าง (Value, $V$) ในภาพจำนวนเต็ม 8 บิตของ OpenCV ค่า $S,V$ อยู่ในช่วง 0–255 ส่วน $H$ วนจาก 179 กลับไป 0 เช่น สีแดงที่ $H=1$ และ $179$ ถ้าเฉลี่ยค่า Hue โดยตรงจะได้ $(1+179)/2=90$ ซึ่งอยู่ในช่วงสีฟ้าอมเขียว (Cyan) ของกระดานนี้

ให้ $p_j$ เป็นค่า BGR ของพิกเซลที่ $j$ และ $m$ เป็นจำนวนพิกเซลที่เลือก ค่าเฉลี่ยรายช่องคือ

$$\overline{p}=\frac{1}{m}\sum_{j=1}^{m}p_j \tag{A5.3}$$

ตัวอย่าง พิกเซล $(0,10,200)$ กับ $(0,30,240)$ ให้ค่าเฉลี่ย $(0,20,220)$ คำสั่ง `mean(axis=0)` เฉลี่ยแต่ละช่องตามแนวแถว จากนั้นตัดเศษเป็นจำนวนเต็ม 8 บิต แล้วจัดเป็นภาพหนึ่งพิกเซลขนาด `(1, 1, 3)` เพื่อส่งให้ `cvtColor` หลังแปลงสี ดัชนี `[0, 0]` อ่านสามช่องของพิกเซลนั้น

```python
hsv_means = []
for x, y, r in circles_int:
    mask = np.zeros_like(gray_roi)
    cv2.circle(mask, (x, y), inner_radius(r), 255, -1)
    pixels = roi[mask > 0]
    mean_pixel = pixels.mean(axis=0)  # สูตร (A5.3): ค่าเฉลี่ย BGR แยกช่อง
    bgr_pixel = mean_pixel.astype(np.uint8).reshape(1, 1, 3)
    hsv_pixel = cv2.cvtColor(bgr_pixel, cv2.COLOR_BGR2HSV)[0, 0]
    hsv_means.append(hsv_pixel)

hsv_means = np.array(hsv_means)
H = hsv_means[:, 0]
```

ได้ค่า Hue หนึ่งค่าต่อลูกจากทั้งหมด {{app5.n_total}} ลูก รายการค่าที่ไม่ซ้ำมีทั้งค่าที่อยู่ติดกันและค่าที่อยู่ใกล้ปลายสเกล การนับแต่ละค่าที่ต่างกันเป็นคนละสีจะแยกเฉดที่ใกล้กันเกินไป

### A5.4 ขั้นที่ 4 จัดกลุ่มบนวงล้อสี

เพื่อให้สีแดงคนละด้านของรอยต่ออยู่ใกล้กัน ให้แทน Hue ด้วยจุด $u$ บนวงกลมรัศมีหนึ่ง มุม $\theta$ หน่วยเรเดียนหมุนครบ $2\pi$ เมื่อ Hue ครบ 180 หน่วย

$$\theta=\frac{2\pi H}{180},\qquad u=(\cos\theta,\sin\theta) \tag{A5.4}$$

K-Means จัดแต่ละจุดเข้ากลุ่มที่ศูนย์กลางอยู่ใกล้ที่สุด แล้วปรับศูนย์กลางเป็นค่าเฉลี่ยของสมาชิกตามบทที่ 15 เมื่อได้ศูนย์กลาง $(c_x,c_y)$ ใช้ $\operatorname{atan2}$ หามุมจากทิศของศูนย์กลาง แล้วหารเอาเศษด้วย $2\pi$ เพื่อแปลงมุมในรอบบวกกลับเป็น Hue ของกลุ่ม ($H_c$)

$$H_c=\frac{180}{2\pi}\bigl(\operatorname{atan2}(c_y,c_x)\bmod 2\pi\bigr) \tag{A5.5}$$

ตัวอย่าง $H=2$ กับ $178$ ให้จุดประมาณ $(0.9976,0.0698)$ กับ $(0.9976,-0.0698)$ ซึ่งอยู่ใกล้กันทางขวาของวงล้อ ถ้าศูนย์กลางอยู่ที่ $(0,-1)$ จะได้มุม $-\pi/2$ เมื่อปรับเป็น $3\pi/2$ จะได้ $H_c=135$

กำหนด $K=6$ ตามสีที่เห็นบนกระดาน ส่งจุดชนิด `float32` หนึ่งจุดต่อแถวให้ `kmeans` ใช้ `KMEANS_PP_CENTERS` กระจายจุดเริ่มต้นและ `setRNGSeed(0)` ให้รันซ้ำได้ ทดลอง 10 ครั้ง เลือกผลที่มีผลรวมระยะห่างกำลังสองภายในกลุ่มต่ำสุด แต่ละครั้งหยุดเมื่อศูนย์กลางขยับไม่เกิน $10^{-4}$ หรือครบ 100 รอบ

ฟังก์ชัน `hue_to_name` ตั้งชื่อจาก $H_c$ โดยรวมขอบซ้ายและไม่รวมขอบขวา ช่วง $[0,12)$ และ $[165,180)$ คือ Red ส่วน $[12,40)$, $[40,80)$, $[80,100)$, $[100,130)$ และ $[130,165)$ คือ Yellow, Green, Cyan, Blue และ Purple ตามลำดับ สมาชิกแต่ละลูกได้ชื่อสีตามกลุ่มของตน ในกราฟวงล้อ จุดที่พิกัดเดียวกันจะซ้อนกัน ส่วน histogram นับจำนวนลูกในแต่ละช่วง Hue

```python
def on_color_wheel(H):
    theta = 2 * np.pi * H.astype(float) / 180  # สูตร (A5.4)
    u = np.column_stack((np.cos(theta), np.sin(theta)))  # สูตร (A5.4)
    return u.astype(np.float32)

def center_hue(cx, cy):
    angle = np.arctan2(float(cy), float(cx)) % (2 * np.pi)
    return 180 * angle / (2 * np.pi)  # สูตร (A5.5)

def hue_to_name(Hc):
    if Hc < 12 or Hc >= 165:
        return "Red"
    if Hc < 40:
        return "Yellow"
    if Hc < 80:
        return "Green"
    if Hc < 100:
        return "Cyan"
    if Hc < 130:
        return "Blue"
    return "Purple"

def group_colors(points, K):
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)
    cv2.setRNGSeed(0)
    _, labels, centers = cv2.kmeans(points, K, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
    return labels.ravel(), centers

points = on_color_wheel(H)
labels, centers = group_colors(points, 6)
center_hues = [center_hue(cx, cy) for cx, cy in centers]
group_names = [hue_to_name(Hc) for Hc in center_hues]
bubble_names = np.array(group_names)[labels]
```

![ตำแหน่งโทนสีบนวงกลมและจำนวนลูกในแต่ละช่วงโทนสี](images/results/app5_hsv_clusters.png)

บนวงล้อด้านซ้าย จุดที่มี Hue เท่ากันซ้อนกัน สีแดงอยู่ใกล้แกนนอนด้านขวา ส่วน Cyan กับ Blue อยู่ใกล้กันทางซ้าย ความสูงของแท่งในภาพขวาบอกจำนวนลูก แท่ง Cyan อยู่ทางซ้ายของ Blue และแท่ง Red อยู่ปลายขวาของสเกล

### A5.5 ผลลัพธ์การจำแนกและนับจำนวน

ตรวจจำนวนรายสีโดยอ่านภาพต้นฉบับทีละแถว จากซ้ายไปขวาและจากบนลงล่าง จดอักษรตัวแรกของชื่อสีแทนลูกแต่ละลูก เช่น Y แทน Yellow และ C แทน Cyan ลูกที่มีตัวคูณนับเป็นหนึ่งลูกตามสีพื้น บันทึกรายแถวนี้เป็นข้อมูลอ้างอิงที่ใช้ตรวจผลของโปรแกรม

ตัวอย่างการนับด้วยมือ เมื่อจับแถวสั้นกับแถวยาวเป็นคู่ จะได้ $6(12+13)=150$ ลูก เปรียบเทียบรายสีโดยให้ $n_{\rm program}$ เป็นจำนวนที่โปรแกรมนับได้ และ $n_{\rm eye}$ เป็นจำนวนอักษรของสีนั้นที่จดจากภาพ ในโค้ด `color_bgr` เก็บชื่อสีกับค่า BGR ที่ใช้วาด และ `count_nonzero` นับลูกที่มีป้ายตรงกับชื่อสีนั้น

$$\Delta=n_{\rm program}-n_{\rm eye} \tag{A5.6}$$

```python
color_bgr = {"Yellow": (0, 220, 255), "Red": (40, 40, 255), "Blue": (255, 110, 30),
             "Purple": (220, 60, 220), "Green": (40, 210, 40), "Cyan": (235, 220, 40)}

visual_rows = [
    "YBBCBBPCGRRG", "GPYBYGBYYBRRG", "GRBPYBCRPRPB", "PPBBBGGGPGYYP",
    "GRYCRRRGYPYB", "GYBRPYCPRYRPY", "RRBYPYPYRRCY", "BGCPYBYBPYBBB",
    "GCRBCCGBBGCC", "YPRYRBPYYYGCC", "RRRRRRRRRRRR", "YYYYYYYYYYYYY",
]
visual_record = "".join(visual_rows)
counts = {}
for name in color_bgr:
    counts[name] = int(np.count_nonzero(bubble_names == name))

for name, n_program in counts.items():
    n_eye = visual_record.count(name[0])
    delta = n_program - n_eye  # สูตร (A5.6)
```

ใช้ `circle` วาดเส้นรอบลูก และ `putText` เขียนอักษรชื่อสีที่ตำแหน่งของลูกตามบทที่ 7 กราฟแท่งแสดงจำนวนจากโปรแกรม และตารางในโน้ตบุ๊กเทียบกับบันทึกที่อ่านด้วยตา

![อักษรชื่อสีบนลูกบอลและกราฟจำนวนลูกแต่ละสี](images/results/app5_final_count.png)

ดูป้าย Y บนลูกที่มีตัวคูณ x2 และ x3 ในภาพซ้าย ทั้งคู่ถูกนับตามสีพื้น กราฟขวาเรียงจาก Yellow ที่มีแท่งยาวที่สุดลงไปถึง Cyan ที่มีแท่งสั้นที่สุด

| สี | จำนวนจากโปรแกรม (ลูก) | เทียบกับการนับด้วยตา |
|---|---:|---|
| Yellow | {{app5.n_yellow}} | ตรงกัน |
| Red | {{app5.n_red}} | ตรงกัน |
| Blue | {{app5.n_blue}} | ตรงกัน |
| Purple | {{app5.n_purple}} | ตรงกัน |
| Green | {{app5.n_green}} | ตรงกัน |
| Cyan | {{app5.n_cyan}} | ตรงกัน |
| **รวม** | **{{app5.n_total}}** | **ตรงกัน** |

จำนวนจากทั้งสองวิธีตรงกันทุกรายสี ส่วนภาพติดป้ายใช้ตรวจว่าชื่อสีอยู่บนลูกที่ตำแหน่งใด

### A5.6 ผลของการตัดขั้นและความไวของการหาวงกลม

เปลี่ยนพื้นที่ค้นหา การเบลอ ระยะขั้นต่ำระหว่างศูนย์กลาง และเกณฑ์คะแนน โดยเทียบจำนวนวงกับยอดที่นับด้วยตาตามสูตร (A5.6) ตัวอย่าง ถ้าพบ 5 วงในภาพที่มี 4 ลูก ผลต่างคือ $5-4=+1$ ตัวเลขนี้บอกผลต่างสุทธิ การระบุว่าวงใดเกินหรือขาดต้องดูตำแหน่งบนภาพด้วย

```python
gray_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur_full = cv2.GaussianBlur(gray_full, (5, 5), 1.5)
full_circles = detect_circles(blur_full)
outside = full_circles[full_circles[:, 1] >= roi_y_end]

no_blur = detect_circles(gray_roi)
short_distance = detect_circles(blur_roi, min_dist=25)
low_vote = detect_circles(blur_roi, param2=12)
both_low = detect_circles(blur_roi, min_dist=25, param2=12)
high_vote = detect_circles(blur_roi, param2=75)
```

| เงื่อนไข | จำนวนวงที่พบ |
|---|---:|
| วิธีเต็ม | {{app5.n_total}} |
| ใช้ภาพเต็มรวมบริเวณใต้กระดาน | {{app5.n_fail_no_roi}} |
| ข้ามการเบลอ | {{app5.n_without_blur}} |
| ลดเฉพาะ `minDist` เป็น 25 | {{app5.n_fail_mindist25_only}} |
| ลดเฉพาะ `param2` เป็น 12 | {{app5.n_fail_param2_12_only}} |
| ลดทั้ง `minDist` เป็น 25 และ `param2` เป็น 12 | {{app5.n_fail_low_param2}} |
| เพิ่มเฉพาะ `param2` เป็น 75 | {{app5.n_fail_high_param2}} |

![ผลของพื้นที่ค้นหา ระยะระหว่างศูนย์กลาง และเกณฑ์คะแนนต่อวงที่ตรวจพบ](images/results/app5_ablation.png)

ภาพซ้ายขยายใต้กระดาน วงเหลืองแสดงวงที่ตรวจพบ วงแดงเน้นตำแหน่งนอกพื้นที่นับที่ลูกตรงตัวปล่อยและที่ไอคอนรูปตา การข้ามการเบลอหรือลดระยะขั้นต่ำอย่างเดียวให้ยอดเท่าเดิม การลดเกณฑ์คะแนนอย่างเดียวทำให้ยอดเกิน {{app5.n_extra_param2_12_only}} วง ภาพกลางใช้สีแดงวาดทุกวงที่ผ่านเกณฑ์ที่ผ่อนลง จึงเห็นหลายวงซ้อนบนลูกเดียว ภาพขวาขยายบริเวณเดียวกัน วงเขียวแสดงวงที่ผ่านเกณฑ์คะแนนที่สูงขึ้น ยอดต่ำกว่าวิธีเต็ม {{app5.n_missed_high_param2}} วง

สำหรับการอ่านและจัดกลุ่มสี ให้คงตำแหน่งเดิมแล้วเทียบชื่อสีบนลูกเดียวกัน กรณีแรกอ่านพิกเซลกลางแล้วจัดกลุ่มตามเดิม กรณีที่สองใช้สีเฉลี่ยตามเดิมแล้วตั้งชื่อตามช่วง Hue โดยตรง

```python
center_pixels = roi[circles_int[:, 1], circles_int[:, 0]]
center_strip = center_pixels.reshape(-1, 1, 3)
center_H = cv2.cvtColor(center_strip, cv2.COLOR_BGR2HSV)[:, 0, 0]
pixel_labels, pixel_centers = group_colors(on_color_wheel(center_H), 6)
pixel_names = [hue_to_name(center_hue(cx, cy)) for cx, cy in pixel_centers]
names_without_mean = np.array(pixel_names)[pixel_labels]
names_without_groups = np.array([hue_to_name(value) for value in H])
changed_without_mean = int(np.count_nonzero(names_without_mean != bubble_names))
changed_without_groups = int(np.count_nonzero(names_without_groups != bubble_names))
```

การใช้พิกเซลกลางทำให้ป้ายเปลี่ยน {{app5.n_changed_center_pixel}} ลูก และการตั้งชื่อจาก Hue โดยตรงทำให้ป้ายเปลี่ยน {{app5.n_changed_direct_hue}} ลูก จาก {{app5.n_total}} ลูกในภาพนี้

### A5.7 กรณีที่วิธีนี้ล้มเหลว

**เมื่อกระดานมืดลง** ใช้ `convertScaleAbs` คูณค่าพิกเซล $p$ แต่ละช่องด้วย $\alpha=0.40$ โดยไม่มีพจน์บวก ค่าหลังปัดเป็นจำนวนเต็มคือ $p_{\rm dark}=\operatorname{round}(0.40p)$ เช่น 200 เหลือ 80 ความต่างของความสว่างที่ขอบลดลง จึงทดสอบทั้งการลดเกณฑ์คะแนนและการลดเกณฑ์ขอบตามสัดส่วน $80\times0.40=32$

ใช้ศูนย์กลาง $(x,y)$ จากภาพเดิมเป็นจุดอ้างอิง ให้ $(x_j,y_j)$ เป็นศูนย์กลางที่พบในภาพมืด และ $d_{\min}$ เป็นระยะไปยังจุดที่ใกล้ที่สุด

$$d_{\min}=\min_j\sqrt{(x_j-x)^2+(y_j-y)^2} \tag{A5.7}$$

จับคู่เมื่อ $d_{\min}<15$ พิกเซล เกณฑ์นี้เผื่อศูนย์กลางขยับจากเดิม โดยศูนย์กลางอ้างอิงห่างกันอย่างน้อย 55 พิกเซล เช่น จาก $(120,100)$ ถึงจุดใกล้สุด $(122,101)$ ห่าง $\sqrt{2^2+1^2}\approx2.24$ พิกเซล จึงจับคู่ได้ ถ้าไม่พบวงเลยให้ถือว่าพลาดทุกลูก ลูกที่กู้คืนคือลูกที่เคยพลาดด้วยเกณฑ์เดิมแล้วกลับมาจับคู่ได้หลังปรับเกณฑ์

```python
def match_centers(reference, detected):
    matched = np.zeros(len(reference), dtype=bool)
    if len(detected) == 0:
        return matched
    for i, (x, y, r) in enumerate(reference):
        dx = detected[:, 0] - x
        dy = detected[:, 1] - y
        d_min = np.hypot(dx, dy).min()  # สูตร (A5.7)
        matched[i] = d_min < 15
    return matched

alpha = 0.40
example_dark = cv2.convertScaleAbs(np.array([[200]], dtype=np.uint8), alpha=alpha)
scaled_param1 = round(80 * alpha)
print(f"Pixel 200 -> {example_dark[0, 0]} | scaled param1 = {scaled_param1}")
print(f"Example distance = {np.hypot(122 - 120, 101 - 100):.2f} px")
dark_roi = cv2.convertScaleAbs(roi, alpha=alpha)
dark_gray = cv2.cvtColor(dark_roi, cv2.COLOR_BGR2GRAY)
dark_blur = cv2.GaussianBlur(dark_gray, (5, 5), 1.5)
dark_base = detect_circles(dark_blur)
dark_low_vote = detect_circles(dark_blur, param2=12)
dark_scaled_edge = detect_circles(dark_blur, param1=scaled_param1)
base_matches = match_centers(circles_int, dark_base)
vote_matches = match_centers(circles_int, dark_low_vote)
edge_matches = match_centers(circles_int, dark_scaled_edge)
```

| เกณฑ์ขอบ `param1` | เกณฑ์คะแนน `param2` | วงที่พบในภาพมืด |
|---:|---:|---:|
| 80 | 30 | {{app5.n_fail_dark04}} |
| 80 | 12 | {{app5.n_fail_dark04_p2_12}} |
| 32 | 30 | {{app5.n_fail_dark04_p1_32}} |

ในแต่ละเงื่อนไข จำนวนตำแหน่งที่จับคู่ได้เท่ากับจำนวนวงที่พบ เมื่อใช้เกณฑ์เดิม พลาด {{app5.n_fail_dark04_missed}} ลูก แบ่งเป็น Red {{app5.n_dark_missed_red}} ลูก Purple {{app5.n_dark_missed_purple}} ลูก และ Blue {{app5.n_dark_missed_blue}} ลูก การลดเฉพาะเกณฑ์คะแนนกู้คืนได้ {{app5.n_fail_dark04_p2_12_recovered}} ลูก ส่วนการลดเฉพาะเกณฑ์ขอบตามสัดส่วนความสว่างทำให้จับคู่ได้ครบ

**เมื่อกำหนดจำนวนกลุ่มต่างไป** กลับมาใช้ภาพสว่างและจุดสีชุดเดิม ทดลอง $K=5$ และ $K=7$ แล้วใช้ `group_composition` แจกแจงสมาชิกแต่ละกลุ่มตามชื่อสีจาก $K=6$

```python
def group_composition(test_labels, K):
    composition = []
    for group in range(K):
        names, sizes = np.unique(bubble_names[test_labels == group], return_counts=True)
        members = dict(zip(names.tolist(), sizes.tolist()))
        composition.append(members)
        print(f"K = {K}, group {group}: {members}")
    return composition

labels_five, _ = group_colors(points, 5)
five_groups = group_composition(labels_five, 5)
labels_seven, _ = group_colors(points, 7)
seven_groups = group_composition(labels_seven, 7)
```

![ผลบนกระดานมืด กลุ่มสีที่รวมกัน และกลุ่มย่อยของสีเหลือง](images/results/app5_failure_cases.png)

ภาพซ้ายมีลูกหลายตำแหน่งที่ไม่มีวงล้อมบนกระดานมืด ภาพกลางเน้นกลุ่มที่รวม Blue {{app5.n_blue}} ลูกกับ Cyan {{app5.n_cyan}} ลูก รวม {{app5.n_fail_k5_merged}} ลูกเมื่อกำหนดห้ากลุ่ม ภาพขวาแสดงว่าเมื่อกำหนดเจ็ดกลุ่ม สีเหลืองแยกเป็นกลุ่มใหญ่และกลุ่มย่อยขนาด {{app5.n_fail_k7_split}} ลูก วงสีแดงของกลุ่มย่อยตรงกับลูก x2 และ x3 ทั้งคู่มี Hue เท่ากัน การจัดกลุ่มใช้ข้อมูลสี ส่วนข้อความตัวคูณอ่านได้จากภาพ

### ฟังก์ชันของ OpenCV ที่ใช้ในบทนี้

| ฟังก์ชัน | ทำอะไร | พารามิเตอร์สำคัญ | ใช้ในหัวข้อ |
|---|---|---|---|
| `cv2.imread` | อ่านไฟล์ภาพสีเป็น BGR | พาธของภาพ | A5.0 |
| `cv2.cvtColor` | สลับลำดับช่องสีหรือแปลงระบบสี | `COLOR_BGR2RGB`, `COLOR_BGR2GRAY`, `COLOR_BGR2HSV` | A5.0, A5.1, A5.3, A5.5–A5.7 |
| `cv2.GaussianBlur` | ทำภาพระดับเทาให้เรียบ | ขนาดหน้าต่าง `(5, 5)` และส่วนเบี่ยงเบนมาตรฐาน `1.5` | A5.1, A5.6, A5.7 |
| `cv2.rectangle` | วาดกรอบพื้นที่นับ | มุมซ้ายบนและมุมขวาล่าง | A5.1 |
| `cv2.putText` | เขียนอักษรกำกับลูก | ข้อความ ตำแหน่ง แบบอักษร สี และความหนา | A5.5 |
| `cv2.HoughCircles` | หาศูนย์กลางและรัศมี | `dp`, `minDist`, `param1`, `param2`, `minRadius`, `maxRadius` | A5.2, A5.6, A5.7 |
| `cv2.circle` | วาดเส้นรอบวงหรือระบายพื้นที่อ่านสี | ศูนย์กลาง รัศมี สี และความหนา (`-1` ระบายเต็มวง) | A5.2, A5.3, A5.5–A5.7 |
| `cv2.bitwise_and` | คัดลอกภาพสีเฉพาะพิกเซลที่เลือก | ภาพต้นฉบับทั้งสองอาร์กิวเมนต์ และ `mask` | A5.2 |
| `cv2.setRNGSeed` | กำหนดค่าเริ่มต้นของตัวสุ่ม | `0` ก่อนจัดกลุ่ม | A5.4, A5.6, A5.7 |
| `cv2.kmeans` | จัดกลุ่มจุดสีและคืนศูนย์กลาง | จุดชนิด `float32`, จำนวนกลุ่ม เกณฑ์หยุด จำนวนครั้ง และวิธีเลือกจุดเริ่มต้น | A5.4, A5.6, A5.7 |
| `cv2.convertScaleAbs` | ลดความสว่างของแต่ละช่อง | `alpha=0.40` | A5.7 |

### ข้อผิดพลาดที่พบบ่อย

| อาการ | สาเหตุ | วิธีแก้ |
|---|---|---|
| กรอบหรือวงอยู่ผิดตำแหน่ง | สลับแถวกับคอลัมน์ | ตรวจแกนใน A5.0 อ่านอาร์เรย์ด้วย `img[y, x]` และส่งพิกัดวาดเป็น `(x, y)` |
| สีแดงกับสีน้ำเงินสลับกันบนภาพ | ส่งภาพ BGR ให้ Matplotlib | เก็บ BGR ไว้คำนวณ และแปลงเป็น RGB ตอนแสดงภาพสี |
| จำนวนวงตรงกับยอดนับ แต่บางลูกไม่มีป้าย | วงซ้ำบนลูกหนึ่งอาจชดเชยวงที่พลาดบนอีกลูก | ตรวจภาพติดป้ายหรือจับคู่ศูนย์กลางกับตำแหน่งอ้างอิง |
| สีเดียวกันได้หมายเลขกลุ่มต่างกันเมื่อเปลี่ยนการทดลอง | หมายเลขขึ้นกับการจัดกลุ่มในครั้งนั้น | เทียบชื่อสีจากมุมของศูนย์กลางหรือเทียบสมาชิกแต่ละกลุ่ม |

### ตัวอย่างเต็ม: pipeline ทั้งหมดในฟังก์ชันเดียว

รันเซลล์นี้จากโฟลเดอร์ `notebooks` ได้โดยตรง ฟังก์ชัน `count_bubbles` รับพาธภาพและคืนจำนวนรายสี การตั้งชื่อใช้ `searchsorted` นับจุดแบ่งที่น้อยกว่าหรือเท่ากับ Hue ของศูนย์กลาง แล้วใช้จำนวนนั้นเลือกชื่อสีตามช่วงใน A5.4

```python
import os
import cv2
import numpy as np

IMAGE_DIR = "../../images"

def count_bubbles(image_path, roi_y_end=820):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"อ่านไฟล์ภาพไม่ได้ที่ {image_path}")
    roi = img[:roi_y_end, :]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.5)
    found = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=55,
                             param1=80, param2=30, minRadius=28, maxRadius=46)
    if found is None or len(found[0]) < 6:
        raise ValueError("ต้องตรวจพบอย่างน้อยหกวงจึงจะจัดกลุ่มตามที่กำหนดได้")
    circles = np.round(found[0]).astype(int)
    hues = []
    for x, y, r in circles:
        mask = np.zeros_like(gray)
        cv2.circle(mask, (x, y), max(1, int(0.65 * r)), 255, -1)
        mean_bgr = roi[mask > 0].mean(axis=0)
        pixel = mean_bgr.astype(np.uint8).reshape(1, 1, 3)
        hues.append(cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0, 0, 0])
    theta = 2 * np.pi * np.array(hues, dtype=float) / 180
    points = np.column_stack((np.cos(theta), np.sin(theta))).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)
    cv2.setRNGSeed(0)
    _, labels, centers = cv2.kmeans(points, 6, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
    bounds = [12, 40, 80, 100, 130, 165]
    names = ["Red", "Yellow", "Green", "Cyan", "Blue", "Purple", "Red"]
    counts = dict.fromkeys(names, 0)
    for group, (cx, cy) in enumerate(centers):
        angle = np.arctan2(float(cy), float(cx)) % (2 * np.pi)
        Hc = 180 * angle / (2 * np.pi)
        name = names[np.searchsorted(bounds, Hc, side="right")]
        counts[name] += int(np.count_nonzero(labels == group))
    return counts

full_counts = count_bubbles(os.path.join(IMAGE_DIR, "game0.jpg"))
print(full_counts)
print("Total:", sum(full_counts.values()))
```

ผลที่ได้เมื่อรันกับ `game0.jpg`

```text
{'Red': {{app5.n_red}}, 'Yellow': {{app5.n_yellow}}, 'Green': {{app5.n_green}}, 'Cyan': {{app5.n_cyan}}, 'Blue': {{app5.n_blue}}, 'Purple': {{app5.n_purple}}}
Total: {{app5.n_total}}
```

### โจทย์ท้ายบท

1. ใช้ศูนย์กลางที่ตรวจพบแยกลูกเป็นแถวตาม $y$ แล้วเรียงตาม $x$ จากน้อยไปมากในแต่ละแถว เมื่อแทนลูกด้วยอักษรชื่อสี ลำดับที่ได้ตรงกับบันทึกรายแถวใน A5.5 หรือไม่?
2. เลือก ROI ใหม่สำหรับตัวปล่อยและแถวลูกสำรอง ตรวจขนาดลูกในภาพก่อนกำหนดช่วงรัศมี แล้วระบุสีของลูกที่จะยิงถัดไป

### (สำหรับผู้สอน) บันทึกตัวเลขผลการทดลอง

เซลล์สุดท้ายเขียนค่าที่ใช้ใน README และสไลด์ลงใน `../results/app5.json` ด้วย `json.dump` จำนวนลูกที่พลาดบนภาพมืดมาจากการจับคู่ศูนย์กลาง ส่วนผลต่างจำนวนวงเมื่อปรับเกณฑ์คะแนนใช้จำนวนวงของวิธีเต็มเป็นฐาน

> **ลองรัน:** เปิด `notebooks/app5_bubble_counter.ipynb` แล้วรันตั้งแต่ A5.0 ถึงหัวข้อบันทึกตัวเลขผลการทดลองตามลำดับ
