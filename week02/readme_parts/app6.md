## แอปพลิเคชัน 6 — นับนิ้วมือ

> **โจทย์:** ต้องการแยกบริเวณมือออกจากพื้นหลัง หาเส้นขอบของมือ แล้วนับจำนวนนิ้วมือที่กางออกด้วย `convexityDefects` พร้อมเปรียบเทียบระหว่างภาพลายเส้นมือที่กางนิ้วชัดเจน (`hand.jpg`) และภาพถ่ายมือจริง (`hand00.jpg`)

Notebook: [notebooks/app6_finger_count.ipynb](notebooks/app6_finger_count.ipynb)

เทคนิคนอกบทที่ 1-17 ที่แอปนี้เพิ่ม: การคำนวณและคัดกรองมุมร่องนิ้ว (γ < 90°) ที่จุดเว้าลึกสุดด้วยกฎของโคไซน์ (Law of Cosines)

### A6.1 Pipeline

1. **แยกบริเวณมือเป็น Mask (แยกตามชนิดภาพ):**
   - **1ก. ภาพถ่ายมือจริง `hand00.jpg` (บทที่ 2, 4, 8, 12 และ 13):** อ่านภาพด้วย `cv2.imread` แปลงภาพถ่ายเป็น YCrCb คัดช่วงสีผิวที่นิยมใช้ในงานวิจัย (`Cr` 133–173, `Cb` 77–127) ด้วย `cv2.inRange` สร้าง element ด้วย `cv2.getStructuringElement` แล้วใช้ `cv2.morphologyEx` (`MORPH_CLOSE` และ `MORPH_OPEN`) ลดจุดรบกวน ตัดเฉพาะส่วนผิวด้วย `cv2.bitwise_and` และตรวจนับรูที่เหลือใน mask ด้วย `cv2.findContours` โหมด `RETR_CCOMP` (จัด contour เป็น 2 ชั้น คือขอบนอกกับขอบรูภายใน) ร่วมกับ `CHAIN_APPROX_SIMPLE` (บีบอัดจุดขอบตามแนวเส้นตรงให้เหลือเฉพาะจุดปลาย) และวัดพื้นที่ด้วย `cv2.contourArea` (บทที่ 13)
   - **1ข. ภาพลายเส้น `hand.jpg` (บทที่ 4, 9 และ 13):** แปลงเป็น Grayscale ด้วย `cv2.cvtColor` (บทที่ 4) ทำ threshold แบบ `THRESH_BINARY_INV` ที่ค่า `200` (บทที่ 9) แล้ววาด contour ภายนอกด้วย `cv2.drawContours(..., thickness=-1)` เพื่อสร้าง mask ทึบของรูปมือและนับพิกเซลขาวด้วย `cv2.countNonZero` (บทที่ 12 และ 13)
2. **หา Contour ใหญ่สุด (บทที่ 13):** ค้นหา contour ภายนอกด้วย `cv2.findContours` (`RETR_EXTERNAL` คืนเฉพาะเส้นขอบนอกสุด, `CHAIN_APPROX_SIMPLE` เก็บเฉพาะจุดปลายของช่วงเส้นตรง) แล้วเลือก contour ที่มีพื้นที่ `cv2.contourArea` มากที่สุด
3. **คำนวณ Convex Hull และ Convexity Defects (บทที่ 13):** หาเปลือกนูนด้วย `cv2.convexHull` และจุดเว้าระหว่างเปลือกนูนกับเส้นขอบมือด้วย `cv2.convexityDefects`
4. **กรองจุดเว้าและนับนิ้ว (บทที่ 7 และ 13 ร่วมกับทฤษฎีเสริมของแอปนี้):** ใช้เกณฑ์ความลึก (`depth = d / 256.0 > 20` พิกเซล) และสูตร `จำนวนร่องนิ้ว + 1` จากบทที่ 13 ร่วมกับเกณฑ์คัดกรองมุมแหลม $\gamma < 90^\circ$ จากกฎของโคไซน์ (ทฤษฎีเสริมนอกบทที่ 1–17) บนจุด `start`, `end`, `far` ที่คืนค่ามาจาก `cv2.convexityDefects` (หมายเหตุ: เกณฑ์ความลึกเป็นพิกเซลสัมบูรณ์จึงขึ้นกับขนาดภาพ ควรปรับเป็นสัดส่วนความสูงกรอบล้อมเมื่อใช้งานจริง) แล้ววาดผลด้วย `cv2.line`, `cv2.circle` และ `cv2.putText` (บทที่ 7)

### A6.2 ทีละขั้น

ขั้นที่ 1ก แปลงภาพ `hand00.jpg` เป็นระบบสี YCrCb ด้วย `cv2.cvtColor(..., cv2.COLOR_BGR2YCrCb)` และคัดช่วงสีผิว `Y ∈ [0, 255]`, `Cr ∈ [133, 173]`, `Cb ∈ [77, 127]` ด้วย `cv2.inRange` (ใช้ช่วงจากงานวิจัยของ Chai และ Ngan, 1999 ซึ่งต้องปรับตามโทนผิวและแสง ไม่ใช่ค่ามาตรฐานตายตัวของ OpenCV) จากนั้นสร้าง structuring element รูปวงรี (`cv2.MORPH_ELLIPSE`, เข้ากับส่วนโค้งของนิ้วและฝ่ามือ) ขนาด `(7, 7)` พิกเซล (ใหญ่พออุดรูเล็กและลบจุดรบกวนในภาพนี้โดยไม่เชื่อมร่องนิ้วที่แยกกัน) แล้วทำความสะอาดด้วย `cv2.morphologyEx` แบบ Closing (`MORPH_CLOSE` — dilation ตามด้วย erosion) และ Opening (`MORPH_OPEN` — erosion ตามด้วย dilation) ขั้นตอนนี้ใช้เวลาเฉลี่ย `{{app6.ycrcb_pipeline_ms:.2f}}` มิลลิวินาที และแยกพิกเซลผิวได้ `{{app6.hand00_ycrcb_skin_px}}` พิกเซล เทียบกับช่วง HSV `[0, 30, 60]` ถึง `[20, 150, 255]` ที่แยกได้ `{{app6.hand00_hsv_skin_px}}` พิกเซล (HSV ขาดหายบริเวณเงามืดบนฝ่ามือและข้อมือมากกว่า)

```python
ycrcb = cv2.cvtColor(hand00, cv2.COLOR_BGR2YCrCb)
mask_ycrcb_raw = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127]))
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
mask_ycrcb_clean = cv2.morphologyEx(mask_ycrcb_raw, cv2.MORPH_CLOSE, kernel)
mask_ycrcb_clean = cv2.morphologyEx(mask_ycrcb_clean, cv2.MORPH_OPEN, kernel)
```

![การแยกสีผิวด้วยระบบ YCrCb เทียบกับ HSV และ morphology](images/results/app6_skin_segmentation.png)

ผลลัพธ์แสดงให้เห็นว่า YCrCb แยกบริเวณมือและแขนทั้งสองข้างออกจากพื้นหลังสีเทาได้ค่อนข้างครบ และการทำ closing ตามด้วย opening ขนาด `7x7` ลบจุดรบกวนเล็กได้ เมื่อตรวจนับรูด้วย `cv2.findContours` โหมด `RETR_CCOMP` ร่วมกับ `CHAIN_APPROX_SIMPLE` (โดย `RETR_CCOMP` จัด contour เป็น 2 ชั้น ขอบของรูภายในจะมี `hierarchy[0][i][3]` ไม่เท่ากับ `-1` และ `CHAIN_APPROX_SIMPLE` เก็บเฉพาะจุดปลายของช่วงเส้นตรง) พบว่าพบรูทั้งหมด `{{app6.hand00_hole_count}}` รู ในจำนวนนี้ `{{app6.hand00_large_hole_count}}` รูใหญ่คือช่องระหว่างนิ้วของมือล่างที่ปลายนิ้วแตะข้อมืออีกข้างจนกลายเป็นรูปิด และอีก `{{app6.hand00_small_hole_count}}` รูเล็กอยู่บริเวณข้อมือและปลายนิ้ว

ขั้นที่ 1ข–3 บนภาพลายเส้น `hand.jpg` ใช้ `cv2.threshold` ด้วยเกณฑ์ `200`, `maxval=255` และโหมด `THRESH_BINARY_INV` (เปลี่ยนพื้นหลังขาว `> 200` เป็นดำ `0` และลายเส้นมือสีเข้ม `<= 200` เป็นขาว `255` โดยเลือก `200` เพื่อเก็บขอบ anti-aliasing ของลายเส้นไว้ครบ) แล้วหา contour ด้วย `RETR_EXTERNAL` (คืนเฉพาะเส้นขอบนอกสุด) และ `CHAIN_APPROX_SIMPLE` (เก็บเฉพาะจุดปลายของช่วงตรง) จากนั้นระบายทึบด้วย `cv2.drawContours(..., -1, 255, -1)` (`contourIdx=-1`, สี `255`, `thickness=-1` ได้จำนวนพิกเซลสีขาวใน mask จาก `cv2.countNonZero` เท่ากับ `{{app6.hand_mask_px}}` พิกเซล และมีพื้นที่ภายในเส้นขอบ contour จาก `cv2.contourArea` เท่ากับ `{{app6.hand_area_px:.0f}}` ตารางพิกเซล) แล้วคำนวณเปลือกนูนด้วย `cv2.convexHull(cnt, returnPoints=False)` (`returnPoints=False` เพื่อคืนดัชนีจุดบน `cnt` สำหรับส่งให้ `cv2.convexityDefects`) จะได้จุดเว้าดิบทั้งหมด `{{app6.hand_raw_defects}}` จุด (มีร่องนิ้วจริง `{{app6.hand_valid_defects}}` จุด ส่วนที่เหลือเป็นรอยหยักตื้นบริเวณขอบปลายนิ้วและข้อมือ) หากไม่กรองจุดเว้าดิบเหล่านี้เลยจะนับผิดพลาดเป็น `{{app6.hand_fail_unfiltered_fingers}}` นิ้ว เพราะรอยหยักตื้นๆ เหล่านั้นถูกนับรวมด้วย

```python
_, thresh_hand = cv2.threshold(gray_hand, 200, 255, cv2.THRESH_BINARY_INV)
cnts_raw, _ = cv2.findContours(thresh_hand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
hand_mask = np.zeros_like(gray_hand)
cv2.drawContours(hand_mask, [max(cnts_raw, key=cv2.contourArea)], -1, 255, -1)

cnts, _ = cv2.findContours(hand_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cnt = max(cnts, key=cv2.contourArea)
hull_idx = cv2.convexHull(cnt, returnPoints=False)
defects = cv2.convexityDefects(cnt, hull_idx)
```

![การหา contour ใหญ่สุด เปลือกนูน และจุดเว้าดิบ](images/results/app6_contour_and_hull.png)

ขั้นที่ 4 กรองจุดเว้าด้วยความลึกและมุม: สำหรับแต่ละแถว `(s, e, f, d)` ที่คืนค่าจาก `cv2.convexityDefects(cnt, hull_idx)` (บทที่ 13) จะได้ดัชนีจุดบน `cnt` สามจุดคือ `start = cnt[s, 0]` (จุดเริ่มบนเปลือกนูน/ปลายนิ้ว 1), `end = cnt[e, 0]` (จุดสิ้นสุดบนเปลือกนูน/ปลายนิ้ว 2), `far = cnt[f, 0]` (จุดเว้าลึกสุดในร่องนิ้ว) และความลึกแบบ fixed-point `d` โดยความลึกจริงในหน่วยพิกเซลคือ `depth = d / 256.0` (บทที่ 13, ใช้เกณฑ์ `depth > 20` เพื่อตัดรอยหยักตื้นรอบขอบนิ้ว)

#### ทฤษฎีเสริมของแอปพลิเคชันนี้

การคำนวณและคัดกรองมุมร่องนิ้ว $\gamma$ ที่จุดเว้าลึกสุด (`far`) ด้วยกฎของโคไซน์ (Law of Cosines) เป็นเรขาคณิตเสริมที่ **ไม่ได้อยู่ในบทที่ 1–17** (บทที่ 13 สอน `cv2.convexityDefects` การแปลงความลึก `d / 256.0` และสูตร `จำนวนร่องนิ้ว + 1` โดยคัดกรองเฉพาะความลึก แต่ไม่ได้สอนการกรองมุมด้วยกฎของโคไซน์):
- **นิยามและเหตุผลที่ต้องใช้:** บนเส้นขอบมือและข้อมือ ส่วนเว้าโค้งด้านข้างฝ่ามือหรือข้อมืออาจมีระยะตั้งฉากจากคอร์ดของเปลือกนูนลึกเกินเกณฑ์ความลึก (`depth > 20` พิกเซล) ได้เช่นเดียวกับร่องนิ้ว หากกรองด้วยความลึกเพียงอย่างเดียวจะนับส่วนเว้าที่ข้อมือเป็นร่องนิ้วด้วย เนื่องจากร่องระหว่างนิ้วมือสองนิ้วที่กางออกจะทำมุมแหลม ($\gamma < 90^\circ$) ในขณะที่ส่วนเว้ากว้างบริเวณข้อมือหรือสันมือจะทำมุมป้าน ($\gamma \ge 90^\circ$) จึงต้องคำนวณมุม $\gamma$ ที่จุด `far` เพื่อคัดเฉพาะร่องนิ้วจริง
- **สูตรและสัญลักษณ์:** ให้จุดสามเหลี่ยมของจุดเว้าหนึ่งชุดคือ $\mathbf{p}_s = \text{start} = (x_s, y_s)$, $\mathbf{p}_e = \text{end} = (x_e, y_e)$ และ $\mathbf{p}_f = \text{far} = (x_f, y_f)$ นิยามความยาวด้านทั้งสามของรูปสามเหลี่ยมด้วยระยะทางยุคลิด (`np.linalg.norm`):
  - $a = \|\mathbf{p}_e - \mathbf{p}_s\|_2 = \sqrt{(x_e - x_s)^2 + (y_e - y_s)^2}$ คือความยาวด้านตรงข้ามมุมที่จุด `far` (ระยะห่างระหว่างปลายนิ้วสองข้าง)
  - $b = \|\mathbf{p}_f - \mathbf{p}_s\|_2 = \sqrt{(x_f - x_s)^2 + (y_f - y_s)^2}$ คือระยะจากก้นร่องนิ้ว `far` ไปยังปลายนิ้ว `start`
  - $c = \|\mathbf{p}_e - \mathbf{p}_f\|_2 = \sqrt{(x_e - x_f)^2 + (y_e - y_f)^2}$ คือระยะจากก้นร่องนิ้ว `far` ไปยังปลายนิ้ว `end`

  จากกฎของโคไซน์สำหรับมุม $\gamma$ ที่จุดยอด `far`: $a^2 = b^2 + c^2 - 2bc\cos\gamma$ ย้ายข้างเพื่อหามุม $\gamma$ (ในหน่วยองศา):
  $$\cos\gamma = \frac{b^2 + c^2 - a^2}{2bc}, \qquad \gamma = \frac{180^\circ}{\pi}\arccos\!\left(\operatorname{clip}\!\left(\frac{b^2 + c^2 - a^2}{2bc}, -1, 1\right)\right)$$
  โดย $\operatorname{clip}(\cdot, -1, 1)$ (`np.clip`) จำกัดค่าให้อยู่ในช่วง $[-1, 1]$ เพื่อป้องกันความคลาดเคลื่อนของทศนิยมก่อนเข้า `math.acos` และคัดเลือกเฉพาะจุดเว้าที่ $\gamma < 90^\circ$ ร่วมกับ $\text{depth} > 20$ พิกเซล
- **ตัวอย่างตัวเลข:** สมมติจุดเว้าหนึ่งมี `start = (100, 50)`, `end = (140, 50)`, `far = (120, 150)` และ `d = 25600` จะได้ $a = 40.0$, $b = c = \sqrt{20^2 + 100^2} = \sqrt{10400} \approx 101.98$, $\cos\gamma = \frac{10400 + 10400 - 1600}{2(10400)} = \frac{19200}{20800} \approx 0.9231$ หรือ $\gamma \approx 22.6^\circ < 90^\circ$ และ `depth = 25600 / 256.0 = 100.0 > 20` พิกเซล จึงผ่านเกณฑ์ทั้งมุมและความลึกเป็นร่องนิ้วจริง

ขั้นตอน contour และ convexity defects ใช้เวลาเฉลี่ย `{{app6.convexity_pipeline_ms:.2f}}` มิลลิวินาที

### A6.3 ผลลัพธ์

![ผลลัพธ์การนับนิ้วบนภาพ hand.jpg](images/results/app6_finger_count_result.png)

| ภาพทดสอบ | จำนวนนิ้วที่มองเห็นจริง (นับด้วยตา) | พื้นที่ Contour (พิกเซล²) | จุดเว้าดิบ | จุดเว้าที่ผ่านเกณฑ์ | ช่วงมุมที่ผ่าน (องศา) | ช่วงความลึก (พิกเซล) | จำนวนนิ้วที่นับได้ |
|---|---|---|---|---|---|---|---|
| `hand.jpg` (ลายเส้น) | 5 | `{{app6.hand_area_px:.1f}}` | `{{app6.hand_raw_defects}}` | `{{app6.hand_valid_defects}}` | `{{app6.hand_min_defect_angle_deg:.1f}}`–`{{app6.hand_max_defect_angle_deg:.1f}}` | `{{app6.hand_min_defect_depth_px:.1f}}`–`{{app6.hand_max_defect_depth_px:.1f}}` | `{{app6.hand_fingers_est}}` |
| `hand00.jpg` (ภาพถ่าย 2 มือ) | มือล่าง 4 นิ้ว + มือบน 5 นิ้ว (นิ้วซ้อนและแตะกัน) | `{{app6.hand00_contour_area_px:.1f}}` | `{{app6.hand00_raw_defects}}` | `{{app6.hand00_valid_defects}}` | – | – | `{{app6.hand00_fingers_est}}` |

บนภาพ `hand.jpg` วิธีนี้พบจุดเว้าที่ผ่านเกณฑ์ `{{app6.hand_valid_defects}}` จุด จึงนับนิ้วมือได้ `{{app6.hand_fingers_est}}` นิ้วตรงตามความจริง ทั้งนี้วิธีนี้ออกแบบมาสำหรับ **มือข้างเดียวที่กางนิ้วบนพื้นหลังเรียบ** ขั้นแยกสีผิว YCrCb ได้ mask ที่ดีบน `hand00.jpg` แต่ในชุดภาพของบทเรียนไม่มีภาพถ่ายมือจริงข้างเดียวที่กางนิ้วแยกกัน จึงยังไม่มีกรณีที่ pipeline เต็ม (YCrCb → contour → convexity defects) นับนิ้วบนภาพถ่ายจริงได้ถูกต้อง

#### ผลของการตัดแต่ละขั้น

หากตัดขั้นกรองจุดเว้าด้วยมุมและความลึกออกแล้วนำจุดเว้าดิบทั้งหมดจาก `cv2.convexityDefects` มาคำนวณทันที (ดังภาพแผงขวาของ `app6_contour_and_hull.png`) จุดเว้าดิบทั้งหมด `{{app6.hand_raw_defects}}` จุด (มีร่องนิ้วจริงเพียง `{{app6.hand_valid_defects}}` จุด ส่วนที่เหลือเป็นรอยหยักตื้นตามขอบปลายนิ้วและข้อมือ) จะถูกนับรวมเป็นร่องนิ้วทั้งหมด ทำให้ประเมินผิดเป็น `{{app6.hand_fail_unfiltered_fingers}}` นิ้วแทนที่จะเป็น `{{app6.hand_fingers_est}}` นิ้ว

### A6.4 กรณีที่วิธีนี้ล้มเหลว

![กรณีที่การนับนิ้วมือล้มเหลว](images/results/app6_failure_cases.png)

1. **มือสองข้างซ้อนทับและแตะกันจนเกิดรูปิด (`hand00.jpg`):** แม้ YCrCb จะแยกสีผิวได้ แต่ปลายนิ้วที่เหยียดตรงของมือล่างไปแตะข้อมือของมือบน ทำให้ช่องระหว่างนิ้วกลายเป็น **รูปิดภายใน mask** (เส้นขอบสีเหลืองในภาพ โดยรูปิดทั้ง `{{app6.hand00_hole_count}}` รูยังคงอยู่ใน `mask_ycrcb_clean` ดังเห็นในภาพ `app6_skin_segmentation.png`) เมื่อขั้นที่ 2 เรียก `cv2.findContours` ด้วยโหมด `RETR_EXTERNAL` ฟังก์ชันจะ **ไม่แก้ไขหรือถม mask** แต่จะ **คืนเฉพาะเส้นขอบนอกสุด** ของกลุ่มมือและละเลยเส้นขอบของรูภายใน ส่งผลให้ (ก) `cv2.convexHull` และ `cv2.convexityDefects` คำนวณเฉพาะบนเส้นขอบนอกสุด จึงมองไม่เห็นร่องนิ้วที่กลายเป็นรูภายใน และ (ข) `cv2.contourArea` ของเส้นขอบนอกสุดคำนวณพื้นที่ทั้งหมดที่ถูกล้อมรอบด้วยขอบนอก (จึงรวมบริเวณรูภายในเข้าไปด้วย ทำให้พื้นที่ contour `{{app6.hand00_contour_area_px:.1f}}` ตารางพิกเซลมีค่ามากกว่าจำนวนพิกเซลสีขาวใน mask `{{app6.hand00_ycrcb_skin_px}}` พิกเซล) อีกทั้งแขนทั้งสองข้างยาวชนขอบล่างของภาพ ทำให้เปลือกนูนคลุมรวมแขนไปด้วย เหลือจุดเว้าบนขอบนอกที่ลึกเกิน `20` พิกเซลเพียง `{{app6.hand00_deep_defects_over_20px}}` จุดที่มีมุมกว้าง `{{app6.hand00_min_deep_angle_deg:.1f}}`–`{{app6.hand00_max_deep_angle_deg:.1f}}` องศา (เกิน `90` องศาทั้งหมด) จึงผ่านเกณฑ์ `{{app6.hand00_valid_defects}}` จุด และนับได้เพียง `{{app6.hand00_fingers_est}}` นิ้ว
2. **ความกำกวมระหว่าง `0` นิ้ว (กำปั้น) กับ `1` นิ้ว:** สูตร `จำนวนร่องนิ้ว + 1` ไม่สามารถตอบ `0` นิ้วได้ เมื่อทดสอบกับ mask สังเคราะห์ที่วาดด้วยบทที่ 7 ทั้งรูปกำปั้น (`0` นิ้ว) และรูปชู `1` นิ้ว ต่างไม่มีร่องนิ้วผ่านเกณฑ์ จึงนับได้ `{{app6.fail_zero_finger_est}}` และ `{{app6.fail_one_finger_est}}` นิ้วเท่ากัน

### A6.5 ลองทำต่อ

1. แยกกรณี `0` นิ้ว (กำปั้น) ออกจาก `1` นิ้ว (ชูนิ้วชี้) ซึ่งต่างมีจำนวนร่องนิ้วเท่ากับ `0` โดยใช้อัตราส่วนพื้นที่มือต่อพื้นที่เปลือกนูน (`solidity`) และสัดส่วนความสูงต่อความกว้างของ `boundingRect`
2. ทดลองใช้ distance transform และ watershed (บทที่ 15) บน mask สีผิวของ `hand00.jpg` เพื่อแยกมือทั้งสองข้างออกจากกันก่อนคำนวณ contour ของแต่ละมือ
