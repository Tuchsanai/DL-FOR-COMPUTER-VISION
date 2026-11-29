## แอปพลิเคชัน 3 — ดึงข้อความ "ฝนทั่งให้เป็นเข็ม" ออกจากภาพพื้นหลัง

> **โจทย์:** แยกข้อความภาษาไทยสีขาว `"ฝนทั่งให้เป็นเข็ม"` ออกจากภาพถ่าย `thai_text1.jpg` ที่มีพื้นหลังซับซ้อน จัดกลุ่มตัวอักษรพร้อมสระและวรรณยุกต์ให้อยู่ในกรอบบรรทัดเดียวกัน และแปลงผลลัพธ์เป็นตัวอักษรสีดำบนพื้นขาว

Notebook: [notebooks/app3_thai_text.ipynb](notebooks/app3_thai_text.ipynb)

เทคนิคนอกบทที่ 1-17 ที่แอปนี้เพิ่ม: ไม่มี (ใช้เฉพาะเทคนิคจากบทที่ 2, 3, 4, 5, 7, 8, 9, 11, 12 และ 13)

### A3.1 Pipeline

เนื่องจากตัวอักษรภาษาไทยมีสระบน-ล่างและวรรณยุกต์ขนาดเล็กซึ่งเสี่ยงต่อการถูกลบหากทำ morphological opening ตั้งแต่ต้น Pipeline นี้จึงสลับลำดับจากการทำ morphology ก่อน เป็น **กรองจุดรบกวนด้วย Connected Components ก่อน แล้วจึงเชื่อมบรรทัดด้วย Morphology Closing** โดยแบ่งเป็น 4 ขั้นตอนดังนี้

1. **อ่านภาพ วิเคราะห์ Histogram และ Thresholding (บทที่ 2, 4, 5 และ 9):** อ่านภาพด้วย `cv2.imread` แปลงภาพเป็น Grayscale ด้วย `cv2.cvtColor` วิเคราะห์การกระจายความสว่างด้วย `cv2.calcHist` แล้วแยกตัวอักษรสีขาวสว่างด้วย `cv2.threshold` แบบ `THRESH_BINARY` ค่าคงที่ (`235`, `maxval=255`) พร้อมเปรียบเทียบกับ `THRESH_OTSU`
2. **กรองสิ่งรบกวนด้วย Connected Components (บทที่ 13):** ใช้ `cv2.connectedComponentsWithStats` วัดขนาดและตำแหน่งของแต่ละชิ้นส่วน เพื่อคัดทิ้งขอบสีขาวด้านขวาของภาพ (`x + bw >= w_img - 1`) ชิ้นส่วนที่สูงตั้งแต่ `150` พิกเซลขึ้นไป และจุดรบกวนขนาดเล็กกว่า `20` พิกเซล โดยไม่ทำลายวรรณยุกต์และเครื่องหมายคำพูดขนาดเล็ก
3. **รวมตัวอักษรเป็นกรอบบรรทัดด้วย Morphology (บทที่ 12 และ 13):** ใช้ `cv2.getStructuringElement` และ `cv2.morphologyEx` แบบ Closing (`MORPH_CLOSE`) ด้วย kernel สี่เหลี่ยมผืนผ้าแนวนอน (`MORPH_RECT`) ขนาด `(25, 11)` เพื่อเชื่อมตัวอักษร สระบน และวรรณยุกต์ให้เป็นบล็อกบรรทัดเดียว แล้วหา contour ด้วย `cv2.findContours` (`RETR_EXTERNAL`, `CHAIN_APPROX_SIMPLE`) และเลือก contour ที่มีพื้นที่มากที่สุดด้วย `cv2.contourArea` (บทที่ 13)
4. **ตัดพื้นที่ข้อความ กลับสี และวาดผลลัพธ์ (บทที่ 3, 7, 8 และ 13):** หาขอบเขตด้วย `cv2.findContours` และ `cv2.boundingRect` (บทที่ 13) วาดกรอบและป้ายชื่อด้วย `cv2.rectangle` และ `cv2.putText` (บทที่ 7) ตัดภาพด้วย array slicing (บทที่ 3) และกลับสี mask ด้วย `cv2.bitwise_and` กับ `cv2.bitwise_not` (บทที่ 8) เพื่อสร้างตัวอักษรสีดำบนพื้นขาว

### A3.2 ทีละขั้น

#### ขั้นที่ 1 — วิเคราะห์ Histogram และเปรียบเทียบ Otsu กับ Threshold ค่าคงที่

ภาพ `thai_text1.jpg` มีขนาด `{{app3.image_width}} x {{app3.image_height}}` พิกเซล เมื่อคำนวณ histogram ทั้งภาพเทียบกับแถบข้อความ (`[460:530, 140:540]`) ด้วย `cv2.calcHist` จะพบว่าเปอร์เซ็นไทล์ที่ 95 ของแถบข้อความอยู่ที่ระดับความสว่าง `{{app3.text_roi_p95:.1f}}` ในขณะที่ `THRESH_OTSU` เลือกค่า $T$ ที่ทำให้ความแปรปรวนระหว่างกลุ่มมากที่สุดได้ `{{app3.otsu_threshold}}` ซึ่งแยกพื้นหลังสว่างด้านบนออกจากส่วนมืด ทำให้ได้พิกเซลสีขาวถึง `{{app3.otsu_white_px}}` พิกเซล ส่วนการใช้ค่าคงที่ `T = {{app3.fixed_threshold}}` ซึ่งตั้งไว้ที่เชิงด้านซ้ายของยอดด้านขวาใน histogram (ต่ำกว่ายอดพอให้รวมขอบตัวอักษรที่เบลอ) แยกข้อความออกมาได้ `{{app3.fixed_white_px}}` พิกเซล

![เปรียบเทียบ Histogram และผลลัพธ์ระหว่าง Otsu กับ Fixed Threshold T=235](images/results/app3_threshold_compare.png)

#### ขั้นที่ 2 — คัดกรองชิ้นส่วนด้วย Connected Components

mask จาก `T = {{app3.fixed_threshold}}` (`cv2.threshold` แบบ `THRESH_BINARY` ที่ `maxval=255`) มีชิ้นส่วนทั้งหมด `{{app3.raw_components}}` ชิ้น รวมถึงขอบภาพสีขาวทางด้านขวาและจุดสว่างเล็กน้อยบนพื้นหลัง เมื่อใช้ `cv2.connectedComponentsWithStats` คัดเลือกชิ้นส่วนตาม 3 เงื่อนไขสำหรับภาพขนาด `{{app3.image_width}} x {{app3.image_height}}` คือ พื้นที่ `area >= 20` (เพื่อตัดจุดรบกวนเล็กๆ แต่ยังรักษาวรรณยุกต์และเครื่องหมายคำพูดขนาดเล็กสุดไว้ได้), ความสูง `bh < 150` (เพื่อตัดก้อนพื้นหลังขนาดใหญ่ที่สูงตั้งแต่ `150` พิกเซลขึ้นไปออก โดยตัวอักษรบรรทัดเดียวมีความสูงกรอบบรรทัดเพียง `{{app3.line_bbox_h}}` พิกเซล) และ `(x + bw) < (w_img - 1)` (ตัดขอบขาวที่ชิดคอลัมน์ขวาสุดของภาพ) จะเหลือชิ้นส่วนตัวอักษร สระ วรรณยุกต์ และเครื่องหมายคำพูดครบทั้ง `{{app3.kept_glyph_components}}` ชิ้น (พื้นที่ตั้งแต่ `{{app3.min_glyph_area}}` ถึง `{{app3.max_glyph_area}}` พิกเซล) รวม `{{app3.clean_text_px}}` พิกเซล

จากนั้นจึงรวมชิ้นส่วนที่เหลือด้วย Closing ในขั้นถัดไป (ผลของการลองใช้ `MORPH_OPEN` `5x5` แทนการกรองด้วย component แสดงไว้ในหัวข้อ **ผลของการตัดแต่ละขั้น**)

```python
n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_235)
clean_mask = np.zeros_like(mask_235)
for i in range(1, n_labels):
    x, y, bw, bh, area = stats[i]
    if area >= 20 and bh < 150 and (x + bw) < (w_img - 1):
        clean_mask[labels == i] = 255
```

![การแยกและคัดกรอง connected components บน thai_text1.jpg](images/results/app3_components_clean.png)

#### ขั้นที่ 3 — จัดกลุ่มเป็นกรอบบรรทัดด้วย Morphology

ใช้ Closing (`MORPH_CLOSE` คือ dilation แล้วตามด้วย erosion) ด้วย kernel สี่เหลี่ยมผืนผ้าแนวนอน (`cv2.MORPH_RECT`) ขนาด `(25, 11)` พิกเซล (ความกว้าง `25` พิกเซลเพื่อเชื่อมช่องว่างแนวนอนระหว่างตัวอักษร และความสูง `11` พิกเซลเพื่อเชื่อมสระบน-ล่างและวรรณยุกต์เข้ากับพยัญชนะโดยไม่เชื่อมติดกับข้อความบรรทัดล่าง) เชื่อมชิ้นส่วนทั้ง `{{app3.kept_glyph_components}}` ชิ้นเข้าด้วยกัน แล้วหา contour ภายนอกด้วย `cv2.findContours` (`RETR_EXTERNAL`, `CHAIN_APPROX_SIMPLE`) และเลือกก้อนที่มีพื้นที่มากที่สุดด้วย `cv2.contourArea` (บทที่ 13) จนรวมเป็นบล็อกบรรทัดเดียว (`{{app3.line_block_count}}` contour) ที่มีกรอบล้อมอยู่ที่ตำแหน่ง `(x={{app3.line_bbox_x}}, y={{app3.line_bbox_y}}, w={{app3.line_bbox_w}}, h={{app3.line_bbox_h}})`

```python
line_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 11))
line_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, line_kernel)
```

![การรวมตัวอักษรเป็นบล็อกบรรทัดเดียวและกรอบล้อมข้อความ](images/results/app3_line_grouping.png)

#### ขั้นที่ 4 — ตัดข้อความและแปลงเป็นตัวดำบนพื้นขาว

ตัดภาพตามกรอบบรรทัดพร้อมขอบเผื่อ `8` พิกเซล ได้ภาพขนาด `{{app3.crop_width}} x {{app3.crop_height}}` พิกเซล แล้วสร้างทั้งภาพข้อความบนพื้นดำด้วย `cv2.bitwise_and` และภาพตัวอักษรสีดำบนพื้นขาวด้วย `cv2.bitwise_not` โดยใช้เวลาประมวลผลรวมเฉลี่ย `{{app3.pipeline_time_ms:.2f}}` มิลลิวินาทีต่อภาพ (จาก 30 รอบ)

![ภาพข้อความที่ตัดแล้วทั้งแบบพื้นดำและตัวดำบนพื้นขาว](images/results/app3_extracted_text.png)

#### ผลของการตัดแต่ละขั้น

หากใช้ `MORPH_OPEN` (erosion แล้วตามด้วย dilation, บทที่ 12) ด้วย kernel `5x5` บน `mask_235` โดยตรง **แทน** การคัดกรองด้วย connected components จะเหลือเพียง `{{app3.failure_open5_comps}}` ชิ้น (`{{app3.failure_open5_px}}` พิกเซล) โดยเส้นพยัญชนะ สระ และวรรณยุกต์ใน ROI ถูกกัดกร่อนจนเหลือเพียง `{{app3.failure_open5_roi_px}}` พิกเซล ขณะที่ขอบสีขาวด้านขวาของภาพกว้าง `{{app3.right_border_width_px}}` พิกเซลยังคงเหลืออยู่ทั้งหมด (`{{app3.failure_open5_border_px}}` พิกเซล) เพราะแถบนี้ติดขอบภาพด้านขวา และใน OpenCV ค่าเริ่มต้นของ `borderValue` สำหรับ erosion เท่ากับ $+\infty$ จึงถือว่าพิกเซลนอกภาพเป็นสีขาว (บทที่ 12) จึงแสดงให้เห็นว่าทั้งการคงเส้นตัวอักษรขนาดเล็กและการกำจัดขอบภาพจำเป็นต้องใช้ Connected Components ก่อน Closing (แผงขยายในภาพแสดงแถบขอบขวาที่ยังคงอยู่ชัดเจน)

![ผลของการใช้ MORPH_OPEN 5x5 แทนการคัดกรองด้วย Connected Components](images/results/app3_ablation.png)

### A3.3 ผลลัพธ์

| ขั้นตอน / ตัวชี้วัด | ค่าที่วัดได้ |
|---|---|
| พิกเซลสีขาวจาก Otsu (`T={{app3.otsu_threshold}}`) | {{app3.otsu_white_px}} พิกเซล |
| พิกเซลสีขาวจาก Threshold ค่าคงที่ (`T={{app3.fixed_threshold}}`) | {{app3.fixed_white_px}} พิกเซล |
| จำนวนชิ้นส่วนก่อนและหลังคัดกรอง | {{app3.raw_components}} เหลือ {{app3.kept_glyph_components}} ชิ้น |
| พื้นที่พิกเซลข้อความสะอาด | {{app3.clean_text_px}} พิกเซล |
| กรอบบรรทัดที่ตรวจจับได้ (`x, y, w, h`) | ({{app3.line_bbox_x}}, {{app3.line_bbox_y}}, {{app3.line_bbox_w}}, {{app3.line_bbox_h}}) |
| เวลาเฉลี่ยรวมทั้ง Pipeline (30 รอบ) | {{app3.pipeline_time_ms:.2f}} มิลลิวินาที |

### A3.4 กรณีที่วิธีนี้ล้มเหลว

จุดอ่อนสำคัญของ pipeline นี้คือการใช้ค่า threshold คงที่ `T = {{app3.fixed_threshold}}` ซึ่งเปราะต่อการเปลี่ยนแปลงของความสว่างและแสงในภาพ

1. **ภาพมืดลง 10% ข้อความหายทั้งหมด:** เมื่อลดความสว่างภาพด้วย `cv2.convertScaleAbs(gray, alpha=0.95, beta=0)` (บทที่ 3, คำนวณตามสูตร $\text{dst} = \text{saturate}(|\alpha \cdot \text{src} + \beta|)$ โดยกำหนด `beta=0`) พิกเซลตัวอักษรใน ROI (`[460:530, 140:540]`) ลดจาก `{{app3.fail_base_roi_px}}` เหลือ `{{app3.fail_dark05_text_px}}` พิกเซล และเมื่อลดลงเพียง 10% (`alpha=0.90`) ค่าความสว่างสูงสุดที่เป็นไปได้จะเหลือ $255 \times 0.90 \approx 230 < 235$ ข้อความจึงหายหมดเหลือ `{{app3.fail_dark10_text_px}}` พิกเซล ทำให้หา contour บรรทัดไม่ได้ วิธีแก้ไขคือใช้ `THRESH_OTSU` เฉพาะภายใน ROI ของข้อความ หรือใช้ `cv2.adaptiveThreshold` (บทที่ 9)
2. **ภาพสว่างขึ้น 25% Pipeline เต็มเลือกกรอบผิดตำแหน่ง:** เมื่อเพิ่มความสว่างด้วย `cv2.convertScaleAbs(gray, alpha=1.25, beta=0)` (บทที่ 3) แล้วรัน pipeline เต็มทุกขั้นตอน ก้อนพื้นหลังสีเทาอ่อนที่หลุดโฟกัสทางซ้ายของภาพ (ใต้ถุงมือและด้านซ้ายของแท่งเหล็ก) จะมีค่าเกิน `235` และไม่ถูกตัดออกเพราะสาเหตุร่วมกัน 3 ประการ คือ ก้อนนี้ติดขอบซ้ายของภาพ (`x = 0`) ขณะที่เงื่อนไขกรองตรวจตัดเฉพาะขอบขวา, มีความสูง `{{app3.fail_bright25_bbox_h}}` พิกเซลซึ่งต่ำกว่าเกณฑ์ `150` พิกเซล จึงผ่านเกณฑ์ component (`{{app3.fail_bright25_kept_comps}}` ชิ้น, `{{app3.fail_bright25_clean_px}}` พิกเซล, `{{app3.fail_bright25_blocks}}` บล็อก) และหลัง Closing มีพื้นที่ contour `{{app3.fail_bright25_false_area:.1f}}` ตารางพิกเซล ซึ่งใหญ่กว่าบล็อกบรรทัดข้อความจริงที่มีพื้นที่ `{{app3.fail_bright25_text_area:.1f}}` ตารางพิกเซล ทำให้ `cv2.contourArea` เลือกกรอบผิดไปที่ตำแหน่ง `(x={{app3.fail_bright25_bbox_x}}, y={{app3.fail_bright25_bbox_y}}, w={{app3.fail_bright25_bbox_w}}, h={{app3.fail_bright25_bbox_h}})` แทนข้อความ `"ฝนทั่งให้เป็นเข็ม"` ทั้งนี้ผลขึ้นกับค่า `alpha` เช่นเมื่อรันเปรียบเทียบที่ `alpha = 1.30` ก้อนพื้นหลังที่ชิดขอบซ้าย (`x = 0`) จะเชื่อมรวมกับบริเวณสว่างด้านบนจนมีความสูง `{{app3.fail_bright30_left_comp_h}}` พิกเซล (`>= 150`) จึงถูกเกณฑ์ความสูงตัดทิ้งไป และ pipeline กลับมาเลือกกรอบบรรทัดข้อความที่ `(x={{app3.fail_bright30_bbox_x}}, y={{app3.fail_bright30_bbox_y}}, w={{app3.fail_bright30_bbox_w}}, h={{app3.fail_bright30_bbox_h}})` ได้อีกครั้ง

![กรณีล้มเหลวของ threshold ค่าคงที่เมื่อความสว่างภาพเปลี่ยนไป](images/results/app3_failure_cases.png)

### A3.5 ลองทำต่อ

1. ทดลองแยกตัวอักษรในภาพ `word.jpg` (ภาพตัวอักษรเข้มบนพื้นขาวขนาด `{{app3.word_width}}x{{app3.word_height}}` พิกเซล) และ `test_noise.jpg` โดยต้องเปลี่ยนจาก `THRESH_BINARY` เป็น `THRESH_BINARY_INV` (แบบค่าคงที่) หรือ `THRESH_BINARY_INV + THRESH_OTSU` และปรับลดเกณฑ์พื้นที่ของ component ให้สอดคล้องกับขนาดภาพที่เล็กลง รวมถึงเพิ่มการกรองสัญญาณรบกวนแบบเกลือและพริกไทยด้วย `cv2.medianBlur` (บทที่ 10) ก่อนทำ Threshold
2. ทดลองดึงข้อความบรรทัดล่าง `"สอนให้ทำความเพียรพยายามอย่างแรงกล้าจนสำเร็จผล"` โดยจำกัด ROI เฉพาะแถว `535–590` ก่อนใช้ `THRESH_BINARY_INV` ที่ค่า `85` (หรือเทียบกับ `cv2.MORPH_BLACKHAT` จากบทที่ 12) แล้วตรวจสอบว่าเมื่อจำกัด ROI แล้วสามารถแยกตัวอักษรทั้งบรรทัดได้สะอาดหรือไม่
