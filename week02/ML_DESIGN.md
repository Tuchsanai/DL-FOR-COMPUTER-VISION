# แบบร่าง: machine learning ในแลบ OpenCV (week02–03)

เอกสารออกแบบสำหรับผู้สอน · ไม่ใช่บทเรียน · เขียนเมื่อ 25 พ.ย. 2026 ก่อนสร้างแลบ

**สถานะ ณ 26 พ.ย. 2026:** LAB 1–3 สร้างและรันพรอมต์จริงครบแล้ว ตารางในเอกสารนี้คือแผนตั้งต้น ไม่ใช่รายการของสิ่งที่อยู่ในแลบ · เทคนิคที่ยังไม่ได้ทำ: LAB 1 — superpixel + GrabCut, label spreading, colour transfer, NMF, ประมาณสีของแสงด้วย regression · LAB 2 — sparse dictionary learning, plug-and-play ADMM · LAB 3 — จำแนกท่ามือ, โครงกระดูกของมือ, เรียนแผนที่ระยะถึงจุดกลางวัตถุ · รายการที่ทำจริงดูได้จากหน้าดัชนีของแต่ละ LAB

## ข้อกำหนดที่ใช้กับทุกแลบ

- **ใช้ scikit-learn เท่านั้น** สำหรับส่วน machine learning · ยังไม่ใช้ deep learning (ไม่มี PyTorch ไม่มี CNN ไม่ใช้ `MLPClassifier`) · ใช้ OpenCV, NumPy, SciPy และ scikit-image ร่วมได้
- **ทฤษฎีมาก่อนและแยกโฟลเดอร์**: ทุกเทคนิคที่แลบใช้ต้องมีหัวข้อใน `01_theory/` ก่อน
- **ทุกขั้นจบด้วยตัวเลข** เทียบกับเฉลยที่แน่นอน (สร้างด้วยสคริปต์ หรือนับแล้วยืนยัน)
- **แก้ปัญหาให้จบในขั้นที่มีพรอมต์** โจทย์ท้าทายท้ายแลบเป็นโจทย์ใหม่ที่ยากขึ้น ไม่ใช่งานที่ค้างจากขั้นก่อน
- **ข้อมูลฝึกกับข้อมูลทดสอบต้องแยกกัน**: ฝึกจากภาพอื่นหรือภาพสังเคราะห์ แล้วทดสอบกับภาพของแลบ
- รันบน CPU ได้ในไม่กี่นาที และตรึง seed

## โครงของแต่ละแลบ

```text
labN_xxx/
  README.md        หน้าดัชนี: ลำดับ ทฤษฎี → notebook → แลบ
  01_theory/       README.md (ทฤษฎี) · theory.ipynb · image/ · tools/
  02_lab/          README.md (ขั้นตอนและผลจริง) · PROMPTS.md · code_reference/ · results/ · data/ · challenge/ · tools/
```

เนื้อหาในแลบแบ่งเป็นภาค A (วิธีดั้งเดิม แก้ปัญหาให้จบ) ภาค B (machine learning) และภาค C (ฝึกโมเดลจากข้อมูลสังเคราะห์ แล้วทดสอบกับภาพจริง) ตามด้วยโจทย์ท้าทาย

## ทฤษฎี machine learning ที่ต้องมี

| กลุ่ม | หัวข้อ | แลบที่ใช้ |
|---|---|---|
| พื้นฐาน | feature กับ label · train / validation / test · data leakage · overfitting · cross-validation | 1, 2, 3 |
| การวัดผล | confusion matrix · precision / recall / F1 · เส้น PR และ ROC · IoU · PSNR / SSIM · ΔE | 1, 2, 3 |
| Clustering | k-means · Gaussian mixture กับ EM · BIC เลือกจำนวนกลุ่ม · DBSCAN · mean shift | 1, 3 |
| Classification | kNN · logistic regression · SVM กับ kernel · decision tree · random forest · gradient boosting | 1, 2, 3 |
| Regression | least squares · ridge · polynomial · Gaussian process (ค่าเฉลี่ยและความไม่แน่นอน) | 1, 2 |
| ความน่าจะเป็น | Mahalanobis distance · posterior · สถิติบนวงกลม (von Mises) | 1 |
| ลดมิติ | PCA · LDA · t-SNE | 1, 2, 3 |
| ตรวจจับสิ่งผิดปกติ | Isolation Forest · one-class SVM · GMM likelihood · ระยะ kNN | 1, 3 |
| การเลือกค่า | grid search · random search · Bayesian optimisation ด้วย Gaussian process · active learning | 1, 2 |
| การประมาณที่ทนค่าผิดปกติ | RANSAC · Hough voting | 3, 4, 6 |
| ข้อมูลสังเคราะห์ | domain randomisation · ช่องว่างระหว่างภาพสังเคราะห์กับภาพจริง | 1, 2, 3 |

## LAB 1 · สี

| # | เทคนิค | ใช้แก้ปัญหาอะไร | วัดผลด้วย |
|---|---|---|---|
| 1 | Gaussian process regression | ประมาณแผนที่แสงและความไม่แน่นอน แล้วหารออกเพื่อลบเงา | จำนวนลูกบอลบนภาพมีเงา เทียบกับ polynomial และ Gaussian blur |
| 2 | Gaussian mixture + BIC + Mahalanobis | ให้โมเดลเลือกจำนวนสีเอง และให้ความน่าจะเป็นรายพิกเซล | จุดที่ต่างจาก k-means: แสงสะท้อน เงา ลูกโป่งฟ้ากับผนัง |
| 3 | ตัวจำแนกพิกเซลจากจุดตัวอย่าง (kNN, SVM, random forest, gradient boosting, GP classifier) | แยกสีจากจุดไม่กี่จุด พร้อมแผนที่ความไม่แน่นอนและ active learning | cross-validation และความแม่นยำที่เพิ่มหลังเติมจุด |
| 4 | Superpixel (SLIC) + GrabCut หรือ random walker | แยกลูกโป่งสีเดียวกันที่ซ้อนกัน ให้ได้ mask ครบ 7 ลูก | จำนวนและพื้นที่ของ mask |
| 5 | von Mises mixture | จัดกลุ่ม Hue ที่เป็นวงกลม | สีแดงสองปลายแกนอยู่กลุ่มเดียว |
| 6 | ปรับเทียบสีด้วย regression (เมทริกซ์ 3×3, polynomial, GP) | แก้สีของแสงจากแผ่นเทียบสีในฉาก | ΔE (CIEDE2000) บนช่องสีที่ไม่ได้ใช้ฝึก |
| 7 | Colour transfer (สถิติใน Lab, optimal transport) | ย้ายโทนสีระหว่างภาพ | ระยะห่างของ histogram |
| 8 | ตรวจจับสีผิดปกติ (Mahalanobis, GMM likelihood) | หาชิ้นที่สีเพี้ยนในถาด | เส้น ROC หรือ F1 |
| 9 | PCA ของสี + แผ่นจุดแบบทดสอบตาบอดสี | เลือกแกนสีที่ทำให้ตัวเลขที่ซ่อนอยู่ปรากฏ | คอนทราสต์ของตัวเลขในแต่ละแกน |
| C1 | ฝึกจากภาพสังเคราะห์ ทดสอบกับภาพจริง (random forest, gradient boosting) | นับลูกบอล 150 ลูกบนภาพจริงและภาพแสงเปลี่ยน โดยโมเดลไม่เคยเห็นภาพจริง | จำนวนรายสีบน 4 ภาพ และเทียบกับโมเดลที่ฝึกโดยไม่สุ่มแสง |
| C2 | LDA / PCA / log-chromaticity | หาการแปลงสีที่ไม่ขึ้นกับแสง | k-means บนปริภูมิใหม่นับภาพแสงเปลี่ยนได้ถูก |

## LAB 2 · การกรองภาพและ noise

| # | เทคนิค | ใช้แก้ปัญหาอะไร | วัดผลด้วย |
|---|---|---|---|
| 1 | เรียน kernel จากข้อมูล (least squares, ridge) | หา kernel เชิงเส้นที่ลด noise ได้ดีที่สุดจากคู่ภาพ noise กับภาพต้นฉบับ | PSNR / SSIM เทียบ box และ Gaussian · ภาพของ kernel ที่เรียนได้ |
| 2 | ตัวลด noise แบบไม่เชิงเส้นที่เรียนเอง (random forest, gradient boosting, patch PCA, dictionary) | ทำนายพิกเซลสะอาดจากบริเวณรอบข้าง | เทียบ bilateral และ non-local means · ทดสอบกับระดับ noise ที่ไม่ได้ฝึก |
| 3 | "หมอ noise": ตัวจำแนกชนิดและตัวประมาณความแรง | บอกว่าภาพเสียแบบไหน แล้วเลือกตัวกรองเอง | confusion matrix · PSNR ของภาพที่กู้อัตโนมัติ |
| 4 | Bayesian optimisation ด้วย Gaussian process | หาค่าของ bilateral หรือ non-local means ด้วยจำนวนครั้งที่น้อย | PSNR ที่ได้เทียบ grid และ random search ที่จำนวนครั้งเท่ากัน |
| 5 | ประมาณ PSF แล้ว deconvolution (Wiener, Richardson–Lucy) | กู้ภาพเบลอที่ไม่รู้ความแรงของการเบลอ | PSNR / SSIM ก่อนและหลัง |
| 6 | ตัวหาขอบที่เรียนเอง (logistic regression, random forest) | หาขอบบนภาพที่มี noise | precision / recall / F1 เทียบ Sobel |

ข้อ 1 เป็นสะพานไปสู่ CNN โดยตรง: convolution layer คือ kernel ที่โมเดลเรียนเอง

## LAB 3 · threshold ขอบ และรูปทรง

| # | เทคนิค | ใช้แก้ปัญหาอะไร | วัดผลด้วย |
|---|---|---|---|
| 1 | Otsu เทียบ k-means / GMM บน histogram แล้วฝึกตัวแบ่งขาวดำ (random forest, gradient boosting) | แบ่งหน้ากระดาษที่แสงไม่สม่ำเสมอ โดยฝึกจากหน้าสังเคราะห์ที่ข้อความและแสงต่างออกไป | IoU เทียบ adaptive threshold, Sauvola, Niblack |
| 2 | จำแนกรูปทรง (Hu moments, Fourier descriptors + kNN / SVM / random forest) | แทนกฎนับมุมที่พังเมื่อเส้นขอบมี noise | confusion matrix บนชุดทดสอบและบนภาพจริง |
| 3 | OCR ขนาดเล็ก (HOG + SVM) | อ่านบรรทัดตัวเลขและอักษรอังกฤษของหน้ากระดาษ | ความแม่นยำรายตัวอักษรเทียบข้อความจริง |
| 4 | GMM + BIC บนรัศมีเหรียญ · RANSAC หาวงกลม | ให้โมเดลบอกเองว่ามีเหรียญกี่ขนาด | จำนวนกลุ่ม (3) และจำนวนเหรียญรายขนาด (8 / 8 / 7) |
| 5 | ตรวจจับรอยร้าวเป็นสิ่งผิดปกติ (Isolation Forest, one-class SVM, GMM, kNN) | หารอยร้าวโดยเรียนจากผิวปกติ | เส้น PR และ F1 เทียบ Canny บนชุดที่มีเฉลย |
| 6 | DBSCAN จัดกลุ่มตัวอักษร | แยกบรรทัดและคำของหน้ากระดาษ | จำนวนบรรทัด (8) และจำนวนคำ |
| 7 | จำแนกท่ามือจาก feature ของ contour | นับนิ้วด้วยโมเดลแทนกฎ | ความแม่นยำบนภาพที่ยืนยัน label แล้ว (ทำถ้าหาข้อมูลได้) |

## LAB 4–8 (ยังไม่เริ่ม)

| แลบ | ไอเดีย |
|---|---|
| 4 เรขาคณิตและสแกนเอกสาร | RANSAC หา homography เทียบ least squares เมื่อมีจุดผิด · ตัวจำแนก "มุมกระดาษ" จาก feature ของ contour · regression ประมาณมุมเอียงของข้อความ |
| 5 อ่านเวอร์เนียร์ดิจิทัล | ตัวจำแนกตัวเลข 7-segment (HOG + SVM) ฝึกจากตัวเลขที่ render เอง · GMM แยกจอ LCD จากตัวเครื่อง · ความไม่แน่นอนของค่าที่อ่านได้ |
| 6 feature matching | kNN กับ ratio test เป็นการค้นหาเพื่อนบ้านที่ใกล้ที่สุด · bag of visual words (k-means บน descriptor) + SVM จำแนกภาพ · RANSAC กับจำนวนรอบที่ต้องใช้ |
| 7 กล้องและการวัด | calibration เป็น nonlinear least squares · GP regression แก้ความผิดพลาดของการวัดที่เหลือ · วิเคราะห์ความไม่แน่นอนของขนาดที่วัด |
| 8 วิดีโอ | GMM ต่อพิกเซลของ MOG2 · Kalman filter ติดตามวัตถุ · Hungarian algorithm จับคู่วัตถุข้ามเฟรม · จำแนกการเคลื่อนไหวจาก feature ของ optical flow |

## ไอเดียเสริมจากการระดมความคิดกับ gyolo (คัดเฉพาะที่ไม่ใช้ deep learning)

| แลบ | เทคนิค | ใช้แก้ปัญหาอะไร | วัดผลด้วย |
|---|---|---|---|
| 1 | Split conformal prediction | ให้ตัวจำแนกสีตอบเป็น "เซตของคำตอบ" เมื่อไม่แน่ใจ พร้อมการรับประกันความครอบคลุม | ความครอบคลุมจริงเทียบ 1 − α และขนาดเซตเฉลี่ย |
| 1 | NMF แยกสีของวัตถุออกจากแสงสะท้อน | ลูกบอลมันวาวที่มีจุดขาว | ความคลาดเคลื่อนบนข้อมูลที่รู้สัดส่วนการผสม |
| 1 | Label spreading บนกราฟของ superpixel | แยกวัตถุจากจุดตัวอย่าง 1 จุดต่อสี | mIoU เทียบจำนวนจุดตัวอย่าง |
| 1 | ประมาณสีของแสงด้วย ridge regression | white balance ที่เรียนจากข้อมูล | มุมคลาดเคลื่อนของแสง (องศา) เทียบ gray-world |
| 2 | Noise2Self ด้วย ridge regression | ลด noise โดยฝึกจากภาพที่มี noise เท่านั้น ไม่ใช้ภาพสะอาด | PSNR / SSIM และกรณีที่ทฤษฎีพัง (noise ที่มีสหสัมพันธ์) |
| 2 | Sparse dictionary learning | ลด noise และเติมพิกเซลที่หาย | PSNR / SSIM และภาพของ atom ที่เรียนได้ |
| 2 | Plug-and-play ADMM | กู้ภาพเบลอที่มี noise โดยใช้ตัวลด noise เป็น prior | PSNR / SSIM เทียบ Wiener |
| 3 | Fourier descriptors ที่มองเห็นได้ | สร้างรูปทรงกลับจาก harmonic 1, 2, 4, 8, 16 ตัว | macro-F1 เทียบ Hu moments เมื่อหมุนและเส้นขอบมี noise |
| 3 | โครงกระดูก (skeleton) ของมือ | นับนิ้วเมื่อนิ้วชิดกัน | ความแม่นยำเทียบ convexity defects |
| 3 | เรียนแผนที่ระยะถึงจุดกลางวัตถุ (gradient boosting) | นับวัตถุที่ซ้อนเกยกัน | Count MAE และ F1 เทียบ distance transform |

ข้อควรระวังที่ gyolo ชี้และผมเห็นด้วย ซึ่งจะใส่ในทฤษฎีของทุกแลบ
- ห้ามแบ่ง train กับ test ระดับพิกเซลจากภาพเดียวกัน เพราะพิกเซลข้างกันแทบซ้ำกัน ได้คะแนนสูงเกินจริง
- Gaussian process, kernel SVM และวิธีบนกราฟ ต้องรันบนจุดที่สุ่มลงหรือบน superpixel ไม่ใช่ทุกพิกเซล
- ปัญหาที่คลาสไม่สมดุล (รอยร้าว ขอบ) ห้ามวัดด้วย pixel accuracy อย่างเดียว

ไอเดียของ gyolo ที่ไม่รับ: differentiable morphology และ CNN ขนาดเล็ก เพราะต้องใช้ PyTorch

## ความเสี่ยงที่รู้แล้ว

- แลบยาวขึ้นมาก LAB 1 อาจใช้เวลาเกิน 1 คาบ ควรกำหนดว่าขั้นไหนทำในคาบและขั้นไหนเป็นงานนอกคาบ
- Gaussian process ช้าเมื่อจุดฝึกเกินหลักพัน ต้องสุ่มจุดลง
- โมเดลที่ฝึกจากภาพสังเคราะห์อาจไม่ถึงเป้าบนภาพจริง ถ้าไม่ถึงจะรายงานตัวเลขตามจริง
- ภาพจาก image gen ใช้ได้เฉพาะเมื่อยืนยันเฉลยได้ด้วยการตรวจและด้วยโค้ดเฉลย
