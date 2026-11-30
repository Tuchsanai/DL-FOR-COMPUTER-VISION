# Week 03 · จากภาพ OpenCV สู่โครงข่ายที่เรียนรู้ได้

**06048303 Deep Learning for Computer Vision**

ใน Week 02 เราเลือกตัวกรอง Sobel เพื่อหาขอบ และใช้ฮิสโตแกรมเลือกจุดตัดเพื่อแยกตัวอักษรออกจากกระดาษ สัปดาห์นี้เราจะลองกลับโจทย์ เมื่อมีภาพและคำตอบตัวอย่าง เราจะวัดความผิดของผลลัพธ์อย่างไร และจะรู้ได้อย่างไรว่าควรเพิ่มหรือลดน้ำหนักแต่ละตัว เริ่มจากเส้นตรงที่ตรวจอนุพันธ์ด้วยมือได้ แล้วนำหลักเดียวกันไปฝึกโครงข่ายให้จำแนกเสื้อผ้าและใบถั่ว เมื่อจบสัปดาห์ ผู้เรียนจะตามภาพหนึ่งภาพได้ตั้งแต่การจัดแกนสีจนถึงการเปิดดูตัวอย่างที่โมเดลทายผิด

## สไลด์ HTML

| เปิดสไลด์ตั้งแต่ต้น | จำนวนหน้า | เปิดตรงหัวข้อ |
|---|---:|---|
| [ชุดที่ 1 · Gradients & Networks](week03_Part1_Gradients_Networks_Slides.html) | 62 | Gradient Descent และเครื่องมือ optimization [ชุด 1 · หน้า 2](week03_Part1_Gradients_Networks_Slides.html#2) · จาก nn.Linear สู่โครงข่ายและปัญหาเมื่อเพิ่มชั้น [ชุด 1 · หน้า 30](week03_Part1_Gradients_Networks_Slides.html#30) |
| [ชุดที่ 2 · Data, Training & CNN](week03_Part2_Data_CNN_Slides.html) | 79 | ข้อมูล [ชุด 2 · หน้า 5](week03_Part2_Data_CNN_Slides.html#5) · การฝึกและวัดผล [ชุด 2 · หน้า 29](week03_Part2_Data_CNN_Slides.html#29) · CNN [ชุด 2 · หน้า 48](week03_Part2_Data_CNN_Slides.html#48) · การบ้าน [ชุด 2 · หน้า 73](week03_Part2_Data_CNN_Slides.html#73) |
| [ชุดที่ 3 · Hugging Face](week03_Part3_HuggingFace_Slides.html) | 36 | เดินดูหน้าเว็บ สมัครและ token เรียกโมเดลด้วย `pipeline` และโมเดลขนาดใดที่ GPU รันไหว คู่กับ [คู่มือ Hugging Face](huggingface/README.md) |
| **รวม** | **177** | |

## แผนที่ไฟล์ใน week03/

ที่ระดับบนสุดมี `README.md` สำหรับอ่านบทเรียน สไลด์ HTML สามชุดในตารางด้านบน และสามโฟลเดอร์คือ `notebooks/` สำหรับลงมือทดลอง `huggingface/` สำหรับทำความรู้จัก Hugging Face โดยเฉพาะ กับ `images/` สำหรับภาพประกอบสไลด์ ภาพหน้าจอ Hub และกราฟผลรันตามลำดับใน `slides/`, `hf/` และ `results/` ภายในโฟลเดอร์ภาพ

| โน้ตบุ๊ก | สิ่งที่จะตรวจด้วยตัวเอง |
|---|---|
| [01 · Gradient Descent และเครื่องมือ optimization ของ PyTorch](notebooks/01_gradient_descent_and_pytorch.ipynb) | เทียบ gradient ที่คิดมือกับค่าที่ PyTorch ส่งกลับ แล้วประกอบ Dataset, DataLoader, optimizer และ GPU เป็นโปรแกรมฝึกเต็มรูป |
| [02 · จาก nn.Linear ตัวเดียวสู่ Neural Network และ Layer Degradation](notebooks/02_neural_network_and_degradation.ipynb) | เทียบสมการของ $o_1,o_2,o_3$ กับผลของชั้น ต่อชั้นด้วย activation ฝึกระบบเต็มสองชุด และติดตามขนาด gradient จากชั้นท้ายถึงชั้นแรก |
| [03 · Hugging Face Hub และ DataLoader](notebooks/03_huggingface_hub_and_dataloader.ipynb) | จับคู่ภาพกับชื่อคลาส แล้วตรวจแกนและช่วงค่าของแบตช์ |
| [04 · Training Loop และการประเมิน](notebooks/04_training_loop_and_evaluation.ipynb) | แยกชุดฝึกจากชุดวัดผล อ่านภาพที่ทายผิด และตรวจโมเดลที่โหลดกลับ |
| [05 · CNN และ Feature Maps](notebooks/05_cnn_basics_and_feature_maps.ipynb) | เทียบขอบจากสองไลบรารี แล้วเปิดดูผลตอบสนองของตัวกรองที่เรียนเอง |
| [06 · การบ้าน](notebooks/06_homework.ipynb) | เติมส่วนที่เว้นไว้และรันเซลล์ตรวจของแต่ละข้อ |
| [06 · เฉลยการบ้าน](notebooks/06_homework_solution.ipynb) | เทียบวิธีคิดและผลเมื่อทำฉบับฝึกหัดเสร็จ |
| [เสริม · ลองเล่น Hugging Face](huggingface/hf_playground.ipynb) | ค้นโมเดลบน Hub เรียก ViT, CLIP, YOLOS และ Whisper ด้วย `pipeline` แล้ววัดว่าโมเดลขนาดใดที่ GPU รันไหว อ่านคู่กับ [คู่มือ Hugging Face](huggingface/README.md) |

อ่านแนวคิดของแต่ละบทก่อนเปิดเซลล์ตัวอย่าง แล้วรันโน้ตบุ๊กจากบนลงล่างโดยใช้ `notebooks/` เป็นโฟลเดอร์ทำงาน รันบทที่ 4 ก่อนบทที่ 5 เพราะบทที่ 5 อ่านคะแนนทดสอบของ MLP ที่บทที่ 4 บันทึกไว้

---

## บทที่ 1 — Gradient Descent และเครื่องมือ optimization ของ PyTorch

บทนี้ตอบคำถามเดียว **จะหาค่าพารามิเตอร์ที่ทำให้โมเดลผิดน้อยที่สุดได้อย่างไร และแต่ละบรรทัดของ Python ทำหน้าที่ส่วนไหนของการหานั้น** เราใช้โจทย์เดียวตลอดทั้งบท คือฟิตเส้นตรง $\hat{y}=mx+b$ กับจุด 20 จุด แล้วเปลี่ยนเฉพาะเครื่องมือ เริ่มจากคิดมือและ NumPy ต่อด้วยเครื่องมือของ PyTorch ทีละชิ้น และจบด้วยโปรแกรมฝึกเต็มรูปที่มี `Dataset`, `DataLoader`, mini-batch และ GPU

![ไปป์ไลน์ของการ optimize: ข้อมูล โมเดล loss gradient และการอัปเดต วนเป็นลูป](images/slides/g01_optimization_pipeline.jpg)

**หัวข้อของบทนี้ตรงกับโน้ตบุ๊ก** [01_gradient_descent_and_pytorch.ipynb](notebooks/01_gradient_descent_and_pytorch.ipynb) เมื่ออ่านหรือสอนจบหัวข้อใด ให้เปิดไปรันหัวข้อของโน้ตบุ๊กในแถวเดียวกัน

| หัวข้อใน 1.1 | หัวข้อในโน้ตบุ๊ก 01 |
|---|---|
| ข้อมูล โมเดล และพารามิเตอร์ | A1 |
| Squared error และ MSE | A2 |
| loss เป็นฟังก์ชันของพารามิเตอร์ | A3 |
| Gradient บอกทิศและความชัน | A4 |
| สูตรอัปเดตและ learning rate | A5 และ A7 |
| จากสูตรสู่ลูป NumPy | A6 |
| เครื่องมือของ PyTorch: autograd | B1 |
| เครื่องมือของ PyTorch: optimizer และลูปฝึกห้าบรรทัด | B2 |
| เครื่องมือของ PyTorch: `nn.Linear` และ `nn.MSELoss` | B3 |
| Dataset, DataLoader และ mini-batch | C1 และ C2 |
| ย้ายการคำนวณไป GPU | C3 |
| โปรแกรมฝึกเต็มรูปมีหกช่อง | C4 และ C5 |

### 1.1 แนวคิด

#### ข้อมูล โมเดล และพารามิเตอร์

ข้อมูลคือคู่ $(x_i,y_i)$ จำนวน $N$ คู่ โมเดลคือสูตรที่มี **พารามิเตอร์** ซึ่งเราปรับได้ สำหรับเส้นตรง $\hat{y}_i=mx_i+b$ พารามิเตอร์คือความชัน $m$ และจุดตัดแกน $b$ การฝึกโมเดลคือการหาค่าของสองตัวนี้จากข้อมูล

บนกราฟ ค่าจริง $y_i$ คือความสูงของจุดข้อมูล ส่วนคำทำนาย $\hat{y}_i$ คือความสูงของจุดบนเส้นที่ $x_i$ เดียวกัน ทั้งสองค่าอยู่บนเส้นแนวตั้งเดียวกันเสมอ ภาพด้านล่างใช้ข้อมูล 20 จุดของบทนี้กับเส้นตัวอย่าง $m=0.2,\ b=-0.8$ ซึ่งยังไม่ใช่เส้นที่ดีที่สุด ที่ $x_i=1.37$ ค่าจริงคือ $-0.26$ และคำทำนายคือ $-0.53$

![จุดข้อมูลจริง เส้นโมเดลตัวอย่าง และตำแหน่งของ y_i กับ y_hat_i ที่ x เดียวกัน](images/results/ch01_model_line.png)

#### Squared error และ MSE

ที่จุดหนึ่งจุด ความผิดพลาดคือ **ค่าทำนายลบค่าจริง** $\text{error}_i=\hat{y}_i-y_i$ เส้นอยู่เหนือจุดได้ค่าบวก เส้นอยู่ใต้จุดได้ค่าลบ ถ้านำ error มาบวกกันตรง ๆ ค่าบวกกับค่าลบจะหักล้างกัน เช่น $+2$ กับ $-2$ รวมได้ศูนย์ทั้งที่ทายพลาดทั้งสองจุด

**Squared error** คือ error ยกกำลังสอง $(\hat{y}_i-y_i)^2$ ผลที่ได้ไม่ติดลบ และจุดที่พลาดไกลถูกลงโทษหนักกว่า พลาด 2 ได้ 4 แต่พลาด 4 ได้ 16 ในภาพ squared error ของแต่ละจุดคือพื้นที่ของสี่เหลี่ยมจัตุรัสที่มีด้านยาวเท่า error

![squared error ของแต่ละจุดเป็นพื้นที่สี่เหลี่ยมจัตุรัส และ MSE เป็นค่าเฉลี่ยของพื้นที่](images/slides/g02_squared_error.jpg)

**Mean Squared Error (MSE)** คือค่าเฉลี่ยของ squared error ทุกจุด เป็นตัวเลขตัวเดียวที่บอกว่าเส้นนี้แย่แค่ไหน เราเรียกตัวเลขนี้ว่า **loss**

$$
\mathrm{MSE}=\frac{1}{N}\sum_{i=1}^{N}(\hat{y}_i-y_i)^2
$$

กราฟจริงของเส้นตัวอย่างเดิมแสดงทั้งสองขั้น ภาพซ้ายคือ error ของทุกจุด สีแดงคือ error บวกและสีน้ำเงินคือ error ลบ ภาพขวาคือ squared error ที่วาดเป็นสี่เหลี่ยมจัตุรัส (วาดเว้นทีละสามจุดเพื่อไม่ให้ทับกัน) เส้นนี้มี error บวก 12 จุดและลบ 8 จุด ค่าเฉลี่ยของ error คือ +0.2049 ซึ่งบวกกับลบหักล้างกันไปบางส่วน ส่วน MSE คือ 0.2068

![ซ้ายคือ error ของทุกจุดแยกสีตามเครื่องหมาย ขวาคือ squared error เป็นพื้นที่สี่เหลี่ยมจัตุรัส](images/results/ch01_error_squared.png)

#### loss เป็นฟังก์ชันของพารามิเตอร์

ข้อมูลถูกตรึงไว้ สิ่งเดียวที่เปลี่ยนได้คือ $m$ และ $b$ MSE จึงเป็นฟังก์ชันของสองตัวนี้ และการฝึกคือการหาคู่ที่ทำให้ค่านี้ต่ำที่สุด

$$
L(m,b)=\frac{1}{N}\sum_{i=1}^{N}\bigl((mx_i+b)-y_i\bigr)^2,\qquad
(m^*,b^*)=\operatorname*{arg\,min}_{m,b}L(m,b)
$$

เมื่อวาด $L$ เหนือระนาบ $(m,b)$ จะได้ผิวรูปชามที่มีก้นเดียว สำหรับเส้นตรงเราหาก้นชามได้ตรง ๆ ด้วยการดิฟแล้วจับเท่ากับศูนย์ แต่โครงข่ายที่มีน้ำหนักนับล้านไม่มีสูตรสำเร็จแบบนั้น เราจึงต้องเดินลงเนินทีละก้าว วิธีนี้เรียกว่า **Gradient Descent**

#### Gradient บอกทิศและความชัน

**Gradient** คือความชันของ loss เมื่อขยับพารามิเตอร์ทีละตัว มีหนึ่งค่าต่อหนึ่งพารามิเตอร์ $\nabla L=\left(\frac{\partial L}{\partial m},\frac{\partial L}{\partial b}\right)$ อ่าน $\frac{\partial L}{\partial m}$ ว่า “ถ้าเพิ่ม $m$ เล็กน้อยโดยตรึง $b$ ไว้ loss จะเปลี่ยนเร็วแค่ไหน”

| เครื่องหมายของ $\partial L/\partial m$ | ความหมาย | ต้องทำอะไรกับ $m$ |
|---|---|---|
| บวก | เพิ่ม $m$ แล้ว loss เพิ่ม | ลด $m$ |
| ลบ | เพิ่ม $m$ แล้ว loss ลด | เพิ่ม $m$ |
| ศูนย์ | อยู่ที่ก้นชามตามแกนนี้ (สำหรับผิวรูปชามของเส้นตรง) | ไม่ต้องขยับ |

![เครื่องหมายของความชันบอกทิศที่ต้องขยับพารามิเตอร์](images/slides/g03_gradient_direction.jpg)

**ดิฟ MSE ทีละขั้น** เริ่มจาก loss ที่เขียนเต็ม ซึ่งเป็น **ผลรวมของ error ยกกำลังสอง** ของทุกจุด หารด้วย $N$

$$
L(m,b)=\frac{1}{N}\sum_{i=1}^{N}\bigl(\underbrace{mx_i+b-y_i}_{\text{error}_i}\bigr)^2
$$

ใช้กฎสามข้อ ข้อแรก อนุพันธ์ของผลรวมเท่ากับผลรวมของอนุพันธ์ เครื่องหมาย $\sum$ และค่าคงที่ $\frac{1}{N}$ จึงอยู่ที่เดิม เราดิฟทีละพจน์ ข้อสอง **สูตรดิฟกำลังสอง** $\dfrac{d}{du}u^2=2u$ ข้อสาม **กฎลูกโซ่** เมื่อ $u$ เป็นฟังก์ชันของ $m$ ต้องคูณด้วยอนุพันธ์ของ $u$ อีกชั้น

$$
\begin{aligned}
\frac{\partial L}{\partial m}
&=\frac{1}{N}\sum_{i=1}^{N}\frac{\partial}{\partial m}\bigl(mx_i+b-y_i\bigr)^2
&&\text{ดิฟทีละพจน์ในผลรวม}\\
&=\frac{1}{N}\sum_{i=1}^{N}2\bigl(mx_i+b-y_i\bigr)\cdot\frac{\partial}{\partial m}\bigl(mx_i+b-y_i\bigr)
&&\text{ดิฟกำลังสอง แล้วคูณอนุพันธ์ชั้นใน}\\
&=\frac{1}{N}\sum_{i=1}^{N}2\bigl(mx_i+b-y_i\bigr)\cdot x_i
&&\text{ชั้นในดิฟเทียบ } m \text{ ได้ } x_i\\
&=\frac{2}{N}\sum_{i=1}^{N}(\hat{y}_i-y_i)\,x_i
&&\text{แทน } mx_i+b=\hat{y}_i
\end{aligned}
$$

การดิฟเทียบกับ $b$ เหมือนกันทุกขั้น ต่างกันขั้นเดียวคืออนุพันธ์ของชั้นใน $\frac{\partial}{\partial b}(mx_i+b-y_i)=1$ จึงไม่มีตัวคูณ $x_i$

$$
\frac{\partial L}{\partial b}=\frac{1}{N}\sum_{i=1}^{N}2\bigl(mx_i+b-y_i\bigr)\cdot 1=\frac{2}{N}\sum_{i=1}^{N}(\hat{y}_i-y_i)
$$

อ่านผลลัพธ์ $\frac{\partial L}{\partial m}$ คือค่าเฉลี่ยของ “error คูณอินพุต” คูณสอง ส่วน $\frac{\partial L}{\partial b}$ คือค่าเฉลี่ยของ error คูณสอง

ตรวจสูตรได้โดยไม่ต้องเชื่อการดิฟ ขยับ $m$ ไปข้างละ $h$ เล็ก ๆ แล้ววัดความชันจริง $\frac{L(m+h,b)-L(m-h,b)}{2h}$ ค่าที่ได้ต้องใกล้กับสูตร

#### สูตรอัปเดตและ learning rate

สามแถวในตารางข้างบนเขียนรวมเป็นสูตรเดียวได้ คือ **เดินสวนทางกับ gradient** ด้วยก้าวขนาด $\eta$ (learning rate)

$$
m\leftarrow m-\eta\,\frac{\partial L}{\partial m},\qquad
b\leftarrow b-\eta\,\frac{\partial L}{\partial b}
$$

gradient บอกทิศและบอกว่าชันแค่ไหน ส่วน $\eta$ กำหนดว่าจะเชื่อความชันนั้นไปไกลเท่าใด เมื่อใกล้ก้นชาม gradient เล็กลง ก้าวจึงสั้นลงเองแม้ $\eta$ เท่าเดิม ถ้า $\eta$ ใหญ่เกินไป ก้าวจะข้ามก้นชามไปอยู่ฝั่งตรงข้ามที่สูงกว่าเดิม และ loss จะเพิ่มขึ้นทุกก้าว

![ระยะก้าวบนผิวของ loss เมื่อใช้ learning rate ต่างกัน](images/slides/g10_lr_regimes.jpg)

ลองหนึ่งก้าวด้วยมือกับสองจุด $(1,2)$ และ $(2,4)$ เริ่มที่ $m=0,\ b=0$ และ $\eta=0.1$

| ขั้น | แทนค่า |
|---|---|
| 1 ทำนาย | $\hat{y}=(0,\ 0)$ |
| 2 วัด error และ loss | $\hat{y}-y=(-2,\ -4)$ ได้ $\mathrm{MSE}=\frac{4+16}{2}=10$ |
| 3 หา gradient ($\frac{2}{N}=1$) | $\frac{\partial L}{\partial m}=(-2)(1)+(-4)(2)=-10$ และ $\frac{\partial L}{\partial b}=(-2)+(-4)=-6$ |
| 4 อัปเดต | $m=0-0.1(-10)=1.0$ และ $b=0-0.1(-6)=0.6$ |
| ตรวจ | ทายใหม่ได้ $(1.6,\ 2.6)$ พลาด $(-0.4,\ -1.4)$ ได้ $\mathrm{MSE}=\frac{0.16+1.96}{2}=1.06$ |

#### จากสูตรสู่ลูป NumPy

การฝึกคือการทำสี่ขั้นนี้ซ้ำ แต่ละบรรทัดของโค้ดตรงกับสูตรหนึ่งสูตร

| ขั้น | สูตร | NumPy |
|---|---|---|
| 1 ทำนาย | $\hat{y}_i=mx_i+b$ | `y_hat = m * x + b` |
| 2 วัดความผิด | $\hat{y}_i-y_i$ | `error = y_hat - y` |
| 3 หา gradient | $\frac{2}{N}\sum(\hat{y}_i-y_i)x_i$ และ $\frac{2}{N}\sum(\hat{y}_i-y_i)$ | `2 * np.mean(error * x)` และ `2 * np.mean(error)` |
| 4 อัปเดต | $m\leftarrow m-\eta\,\partial L/\partial m$ | `m = m - lr * dL_dm` |

#### เครื่องมือของ PyTorch รับงานแต่ละขั้น

กับสองพารามิเตอร์ เราดิฟมือและเขียนสูตรอัปเดตเองได้ โมเดลภาพมีพารามิเตอร์นับล้าน PyTorch จึงมีเครื่องมือมารับงานแต่ละขั้น โดยลำดับขั้นยังเหมือนเดิมทุกประการ

| งานในลูป | ทำเองด้วย NumPy | เครื่องมือของ PyTorch |
|---|---|---|
| เก็บตัวเลข | `np.ndarray` | `torch.Tensor` ซึ่งย้ายไป GPU ได้ |
| หา gradient | ดิฟมือแล้วเขียนสูตร | `loss.backward()` (autograd) |
| อัปเดตพารามิเตอร์ | `m = m - lr * dL_dm` | `optimizer.step()` |
| โมเดล | `m * x + b` | `nn.Linear` หรือคลาส `nn.Module` |
| loss | `np.mean(error ** 2)` | `nn.MSELoss()` |
| ป้อนข้อมูล | ส่งทั้งอาร์เรย์ | `Dataset` และ `DataLoader` |

**Autograd แทนการดิฟมือ** NumPy เก็บทศนิยมเป็น `float64` ส่วนชั้นของ PyTorch ใช้ `float32` จึงระบุ `dtype=torch.float32` ตอนแปลงข้อมูล Tensor ที่ตั้ง `requires_grad=True` คือพารามิเตอร์ PyTorch จดบันทึกทุกการคำนวณที่ใช้มัน เมื่อเรียก `loss.backward()` PyTorch ย้อนกลับตามบันทึกนั้นด้วยกฎลูกโซ่ แล้วเก็บผลไว้ที่ `.grad` ของพารามิเตอร์แต่ละตัว `m.grad` จึงเท่ากับ $\partial L/\partial m$ กฎลูกโซ่ใช้ได้ไม่ว่าจะผ่านกี่ทอด เช่น นิวรอนที่มีฟังก์ชัน sigmoid $\sigma(z)=\frac{1}{1+e^{-z}}$ คั่น ซึ่งมีอนุพันธ์ $a(1-a)$ เมื่อ $z=wx+b,\ a=\sigma(z),\ L=(a-y)^2$ จะได้ $\partial L/\partial w=2(a-y)\cdot a(1-a)\cdot x$ โดยเราไม่ต้องบอกสูตรนี้กับ PyTorch

![กราฟการคำนวณ: forward เดินหน้า และ backward ย้อนความชันกลับ](images/slides/g11_autograd_graph.jpg)

`backward()` **บวก** gradient ใหม่เข้ากับค่าที่ค้างอยู่ใน `.grad` ไม่ได้เขียนทับ จึงต้องล้างก่อนคำนวณรอบใหม่ทุกครั้ง การคำนวณที่ไม่ได้ใช้ฝึก เช่น การแก้ค่าพารามิเตอร์เองหรือการวัดผล ไม่ควรถูกจดบันทึก เราครอบด้วย `torch.no_grad()` หรือ `torch.inference_mode()` เพื่อปิดการจดบันทึกชั่วคราว และใช้ `.item()` ดึงเลขตัวเดียวออกจาก Tensor มาพิมพ์

**Optimizer แทนสูตรอัปเดต** autograd ให้ gradient แต่ไม่ได้ขยับพารามิเตอร์ Optimizer คืออ็อบเจกต์ที่อ่าน `.grad` แล้วปรับค่าพารามิเตอร์ทุกตัวที่เราส่งให้ตอนสร้าง

| เมธอด | สิ่งที่ทำ | เทียบกับสูตร |
|---|---|---|
| `torch.optim.SGD(params, lr=0.1)` | จำว่าต้องดูแลพารามิเตอร์ตัวใด และ $\eta$ เท่าไร | เลือก $\eta$ |
| `optimizer.zero_grad()` | ล้าง `.grad` ของพารามิเตอร์ทุกตัว | เริ่มหา $\nabla L$ ใหม่ |
| `optimizer.step()` | อ่าน `.grad` แล้วปรับค่าพารามิเตอร์ | $\theta\leftarrow\theta-\eta\,\nabla L$ |

$\theta$ แทนพารามิเตอร์ทุกตัวของโมเดลรวมกัน ในบทนี้คือ $m$ และ $b$ optimizer ไม่ได้คำนวณ gradient มันอ่านค่าที่ `backward()` เตรียมไว้ ลำดับ `zero_grad → backward → step` จึงสลับไม่ได้

![ภายใน optimizer.step(): อ่าน .grad แล้วปรับพารามิเตอร์ทุกตัว](images/slides/g06_optimizer_inside.jpg)

**ลูปฝึกห้าบรรทัด** เมื่อใช้ autograd กับ optimizer ลูปสี่ขั้นของ NumPy กลายเป็นห้าบรรทัด บรรทัดที่เพิ่มมาคือการล้าง gradient

![จับคู่ห้าบรรทัดของลูปฝึก PyTorch กับสูตรคณิตศาสตร์](images/slides/g05_math_to_pytorch.jpg)

| # | บรรทัด | หน้าที่ | สูตร |
|---|---|---|---|
| 1 | `y_hat = model(x)` | forward ทำนาย | $\hat{y}=mx+b$ |
| 2 | `loss = loss_fn(y_hat, y)` | วัด loss | $L=\frac{1}{N}\sum(\hat{y}_i-y_i)^2$ |
| 3 | `optimizer.zero_grad()` | ล้าง gradient เก่า | — |
| 4 | `loss.backward()` | หา gradient | $\partial L/\partial m,\ \partial L/\partial b$ |
| 5 | `optimizer.step()` | อัปเดต | $\theta\leftarrow\theta-\eta\,\nabla L$ |

**`nn.Linear` และ `nn.MSELoss` แทนสูตรที่เขียนเอง** `nn.Parameter` คือ Tensor ที่ประกาศว่าเป็นพารามิเตอร์ของโมเดล เมื่อเก็บไว้ใน `nn.Module` จะถูกลงทะเบียนและตั้ง `requires_grad=True` ให้เอง `nn.Linear(1, 1)` คือ $\hat{y}=wx+b$ ที่สร้าง `nn.Parameter` สองตัวไว้ข้างใน ชื่อ `weight` กับ `bias` `model.parameters()` คืนพารามิเตอร์ทุกตัวเพื่อส่งให้ optimizer ส่วน `nn.MSELoss()` คือสูตร MSE ตัวเดียวกับที่เราเขียนเอง ชั้นดูเฉพาะแกนสุดท้ายว่าเป็นจำนวน feature ข้อมูลหลายตัวอย่างจึงเป็นตาราง `(จำนวนตัวอย่าง, จำนวน feature)` ข้อมูล 20 จุดที่มี feature เดียวต้องมีรูปทรง `(20, 1)` ถ้าส่ง `(20,)` ชั้นจะเข้าใจว่าเป็นตัวอย่างเดียวที่มี 20 feature

![พารามิเตอร์ w และ b สามแบบ: Tensor ลอยเดี่ยว, nn.Parameter ที่ลงทะเบียนอยู่ในโมดูล และ nn.Linear ที่สร้างทั้งสองตัวให้](images/slides/g12_three_ways.jpg)

#### Dataset, DataLoader และ mini-batch

ชุดข้อมูลจริงมีภาพนับหมื่นถึงล้านภาพ ซึ่งใส่หน่วยความจำ GPU พร้อมกันไม่ได้ PyTorch แยกงานป้อนข้อมูลเป็นสองชั้น

| ชั้น | ตอบคำถาม | ต้องมี |
|---|---|---|
| `Dataset` | “ตัวอย่างที่ `i` คืออะไร” | `__len__` คืนจำนวนตัวอย่าง และ `__getitem__(i)` คืนคู่ `(x_i, y_i)` |
| `DataLoader` | “จะหยิบตัวอย่างมาเป็นกลุ่มอย่างไร” | `batch_size` ขนาดกลุ่ม และ `shuffle` สุ่มลำดับทุก epoch |

![Dataset ตอบทีละตัวอย่าง DataLoader รวมเป็น batch และสุ่มลำดับ](images/slides/g07_dataset_dataloader.jpg)

**batch** คือกลุ่มตัวอย่างที่ผ่านโมเดลพร้อมกันหนึ่งครั้ง **iteration** คือการอัปเดตหนึ่งครั้งซึ่งใช้หนึ่ง batch และ **epoch** คือการเห็นข้อมูลครบทุกตัวอย่างหนึ่งรอบ ข้อมูล 20 จุดกับ `batch_size=5` จึงมี 4 iteration ต่อ epoch

เมื่อใช้ batch ลูปฝึกมีสองชั้น ชั้นนอกวน epoch ชั้นในวน batch และห้าบรรทัดเดิมอยู่ในลูปชั้นใน gradient ของหนึ่ง batch เป็นค่าประมาณของ gradient จากข้อมูลทั้งชุด ทิศไม่ตรงเป๊ะแต่คำนวณเร็วกว่า และได้อัปเดตหลายครั้งต่อ epoch

| แบบ | ข้อมูลต่อการอัปเดต | อัปเดตต่อ epoch (20 จุด) |
|---|---|---|
| Full-batch | ทั้ง 20 จุด | 1 |
| Mini-batch | 5 จุด | 4 |
| Stochastic (batch = 1) | 1 จุด | 20 |

#### ย้ายการคำนวณไป GPU

การใช้ GPU ใน PyTorch คือการย้ายตัวเลขไปอยู่บนอุปกรณ์นั้น มีของสองอย่างที่ต้องย้าย ได้แก่ **โมเดล** ด้วย `model.to(device)` ซึ่งทำครั้งเดียวก่อนสร้าง optimizer และ **ข้อมูลของแต่ละ batch** ด้วย `xb.to(device)` และ `yb.to(device)` ซึ่งทำทุกรอบในลูป กฎมีข้อเดียว Tensor ที่คำนวณร่วมกันต้องอยู่บนอุปกรณ์เดียวกัน มิฉะนั้น PyTorch แจ้ง `RuntimeError`

![โมเดลและ batch ต้องอยู่บนอุปกรณ์เดียวกัน](images/slides/g08_device_gpu.jpg)

#### โปรแกรมฝึกเต็มรูปมีหกช่อง

| ช่อง | สิ่งที่ต้องเตรียม | ในบทนี้ |
|---|---|---|
| 1 ข้อมูล | `Dataset` + `DataLoader` | `LineDataset`, `batch_size=5`, `shuffle=True` |
| 2 โมเดล | `nn.Module` แล้ว `.to(device)` | `nn.Linear(1, 1)` |
| 3 loss | ฟังก์ชันวัดความผิด | `nn.MSELoss()` |
| 4 optimizer | รับ `model.parameters()` และ `lr` | `torch.optim.SGD(..., lr=0.1)` |
| 5 ลูปฝึก | `model.train()` แล้ววน epoch → batch → 5 บรรทัด | ฟังก์ชัน `train()` |
| 6 วัดผล | `model.eval()` และ `torch.inference_mode()` | ฟังก์ชัน `evaluate()` |

![สี่ช่องทางซ้ายคือข้อมูล โมเดล loss และ optimizer ป้อนเข้าลูปฝึกตรงกลาง แล้วจึงวัดผล](images/slides/g09_full_training_program.jpg)

`model.train()` และ `model.eval()` สลับโหมดของชั้นที่ทำงานต่างกันระหว่างฝึกกับวัดผล เช่น `BatchNorm` และ `Dropout` กับ `nn.Linear` ผลไม่ต่างกัน แต่เขียนไว้ให้เป็นนิสัยตั้งแต่โมเดลแรก

โครงนี้ใช้ตลอดทั้งวิชา เมื่อเปลี่ยนจากเส้นตรงเป็นโครงข่ายจำแนกภาพ เราเปลี่ยนเพียงช่องที่ 1–4 ส่วนลูปในช่องที่ 5 เหมือนเดิม เพราะ optimizer เป็นช่องแยก การลองวิธีอัปเดตแบบอื่นจึงแก้บรรทัดเดียว **SGD** ก้าวตาม gradient ปัจจุบันตรง ๆ **SGD + momentum** เก็บความเร็วจากก้าวก่อน ๆ มาช่วยดัน ซึ่งมีประโยชน์กับผิว loss ที่เป็นร่องแคบยาว แต่กับชามกลมของโจทย์นี้กลับวิ่งเลยก้นชามและแกว่ง จึงลดช้ากว่า SGD ธรรมดา และ **Adam** ใช้ค่าเฉลี่ยของ gradient กับค่าเฉลี่ยของ gradient ยกกำลังสองปรับขนาดก้าวแยกตามพารามิเตอร์

### 1.2 ฟังก์ชันและคลาสสำคัญ

| เครื่องมือ | หน้าที่ในบททดลอง |
|---|---|
| `torch.tensor(..., requires_grad=True)`, `loss.backward()`, `.grad` | ประกาศพารามิเตอร์ ย้อนหา gradient แล้วอ่านค่าบนพารามิเตอร์นั้น |
| `torch.optim.SGD`, `torch.optim.Adam`, `zero_grad()`, `step()` | เลือกวิธีอัปเดต ล้าง gradient เก่า และปรับพารามิเตอร์ |
| `nn.Linear`, `nn.MSELoss`, `model.parameters()` | ชั้นที่ถือพารามิเตอร์เอง ฟังก์ชัน loss และรายการพารามิเตอร์สำหรับ optimizer |
| `Dataset`, `TensorDataset`, `DataLoader(batch_size, shuffle)` | ตอบทีละตัวอย่าง แล้วรวมเป็น batch และสุ่มลำดับ |
| `.to(device)`, `torch.cuda.is_available()`, `.item()`, `.cpu()` | ย้ายโมเดลและ batch ไปอุปกรณ์เดียวกัน และดึงผลกลับมาพิมพ์หรือวาดกราฟ |
| `torch.no_grad()`, `torch.inference_mode()` | คำนวณโดยไม่จดบันทึกเพื่อหา gradient ใช้ `no_grad()` ตอนแก้ค่าพารามิเตอร์เอง และ `inference_mode()` ตอนทำนายหรือวัดผล |
| `model.train()`, `model.eval()` | สลับโหมดฝึกกับโหมดวัดผลของชั้นอย่าง `BatchNorm` และ `Dropout` |

### 1.3 โค้ดตัวอย่าง

**ลูปสี่ขั้นด้วย NumPy** เริ่มจากเส้นแนวนอนแล้ววัด MSE บนจุดชุดเดียวกันก่อนและหลังฝึก

```python
import numpy as np

x = np.linspace(-2, 2, 20)
y = 0.5 * x - 1 + np.random.default_rng(42).normal(0, 0.15, x.shape)

def compute_gradients(m, b, x, y):
    y_hat = m * x + b                     # 1 ทำนาย
    error = y_hat - y                     # 2 วัดความผิด
    dL_dm = 2 * np.mean(error * x)        # 3 หา gradient
    dL_db = 2 * np.mean(error)
    return dL_dm, dL_db

m, b, lr = 0.0, 0.0, 0.1
start = np.mean((m * x + b - y) ** 2)
for step in range(80):
    dL_dm, dL_db = compute_gradients(m, b, x, y)
    m = m - lr * dL_dm                    # 4 อัปเดต
    b = b - lr * dL_db
print(f"MSE {start:.4f} → {np.mean((m * x + b - y) ** 2):.4f}  m={m:.4f}  b={b:.4f}")
```

**โปรแกรมฝึกเต็มรูปด้วย PyTorch** ใช้ข้อมูล `x, y` จากบล็อกก่อนหน้า ทั้งหกช่องอยู่ในเซลล์เดียว

```python
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"

class LineDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype=torch.float32).reshape(-1, 1)
        self.y = torch.tensor(y, dtype=torch.float32).reshape(-1, 1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]

loader = DataLoader(LineDataset(x, y), batch_size=5, shuffle=True)      # 1 ข้อมูล
model = nn.Linear(1, 1).to(device)                                      # 2 โมเดล
loss_fn = nn.MSELoss()                                                  # 3 loss
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)                 # 4 optimizer

model.train()
for epoch in range(20):                                                 # 5 ลูปฝึก
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        y_hat = model(xb)                 # 1 forward
        loss = loss_fn(y_hat, yb)         # 2 loss
        optimizer.zero_grad()             # 3 ล้าง gradient
        loss.backward()                   # 4 backward
        optimizer.step()                  # 5 update

model.eval()                                                            # 6 วัดผล
total = 0.0
with torch.inference_mode():
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        total += loss_fn(model(xb), yb).item() * len(xb)
print(f"m={model.weight.item():.4f}  b={model.bias.item():.4f}  MSE={total / len(loader.dataset):.4f}")
```

### 1.4 ผลการทดลอง

| สิ่งที่วัด | ผลจากโน้ตบุ๊ก |
|---|---|
| เส้นตัวอย่าง $m=0.2,\ b=-0.8$ | ที่ $x_i=1.37$ ค่าจริง -0.260 คำทำนาย -0.526 · error บวก 12 จุด ลบ 8 จุด ค่าเฉลี่ยของ error +0.2049 และ MSE 0.2068 |
| ก้นชามจากสูตรสำเร็จ | $m^*$ = 0.5181, $b^*$ = -1.0049 และ MSE ต่ำสุด 0.0157 |
| gradient ที่ $(m,b)=(0,0)$ | สูตร / ขยับจริง / autograd ของ $\partial L/\partial m$ ได้ -1.526992 ทั้งสามวิธี และของ $\partial L/\partial b$ ได้ 2.009880 ทั้งสามวิธี |
| หนึ่งก้าวด้วยมือบนสองจุด | gradient $(-10,\ -6)$ ได้ $m$ = 1.0, $b$ = 0.6 และ MSE จาก 10 เป็น 1.06 |
| ลูป NumPy 80 ก้าว | MSE จาก 1.4212 เป็น 0.0157 ได้ $m$ = 0.5181 และ $b$ = -1.0049 ที่เส้นหลังฝึกค่าเฉลี่ยของ error เป็น 0.000000 แต่ MSE ยังเป็น 0.0157 |
| ระยะก้าวบน $L=(w-3)^2$ เริ่มที่ $w=0$ ซึ่ง loss เท่ากับ 9 | loss หลัง 15 ก้าว เมื่อ lr 0.02 ได้ 2.645 เมื่อ lr 0.3 ได้ 1.038e-11 และเมื่อ lr 1.05 ได้ 157 ซึ่งสูงกว่าตอนเริ่ม |
| นิวรอนที่มี sigmoid เมื่อ $x=2,\ w=0.5,\ b=-1,\ y=1$ | $\partial L/\partial w$ มือ / autograd ได้ -0.5 / -0.5 และ $\partial L/\partial b$ ได้ -0.25 / -0.25 |
| ย้อนกลับซ้ำโดยไม่ล้าง | `.grad` ของน้ำหนักจาก -0.5 เป็น -1.0 |
| หนึ่งก้าว เขียนสูตรเอง / `optimizer.step()` | ได้ $(m,b)$ = (0.1527, -0.2010) เท่ากันทั้งสองวิธี |
| 80 ก้าวด้วย Tensor + SGD และด้วย `nn.Linear` + `nn.MSELoss` | ทั้งสองได้ $m$ = 0.5181, $b$ = -1.0049, MSE 0.0157 เท่ากับ NumPy |
| DataLoader | 20 ตัวอย่าง `batch_size=5` ได้ 4 batch รูปทรง `(5, 1)` |
| Full-batch เทียบ mini-batch | MSE หลัง 5 epoch ได้ 0.1362 เทียบ 0.0158 และหลัง 20 epoch ได้ 0.0158 เทียบ 0.0159 |
| คูณเมทริกซ์ 2048 × 2048 บนเครื่องที่รัน | CPU 15.83 ms และ GPU 0.46 ms ต่อครั้ง หรือ 34.2 เท่าสำหรับงานนี้ วัดหลังอุ่นเครื่องและรอ GPU ทำงานเสร็จ ตัวเลขเปลี่ยนเล็กน้อยทุกครั้งที่รัน |
| โปรแกรมเต็มรูปบน GPU 20 epoch | $m$ = 0.5134, $b$ = -1.0174 และ MSE ทั้งชุด 0.0159 |
| เปลี่ยน optimizer 30 epoch ที่ lr 0.05 | MSE ของ SGD 0.0157, SGD + momentum 0.0167 และ Adam 0.0157 |

![ซ้ายคือเส้นก่อนและหลังฝึก กลางคือ loss ตามจำนวนก้าว ขวาคือเส้นทางของ (m, b) บนผิว loss](images/results/ch01_numpy_gd.png)

![loss ตามจำนวนครั้งที่ปรับน้ำหนัก แยกตาม learning rate](images/results/ch01_lr_regimes.png)

![MSE บนข้อมูลทั้งชุดหลังแต่ละ epoch ของ full-batch และ mini-batch](images/results/ch01_batch_vs_full.png)

![loss เฉลี่ยต่อ epoch ของ SGD, SGD + momentum และ Adam](images/results/ch01_sgd_vs_adam.png)

### 1.5 ข้อผิดพลาดที่พบบ่อย

- **ก้าวถัดไปแรงขึ้นทั้งที่ใช้ข้อมูลเดิม** ตรวจว่าเรียก `optimizer.zero_grad()` ก่อน `loss.backward()` ทุกรอบ PyTorch บวก gradient เข้ากับค่าที่มีอยู่
- **loss แกว่งสูงขึ้น** ลด learning rate โดยคงข้อมูลและจุดเริ่มเดิมเพื่อแยกสาเหตุ ถ้าเขียนสูตรอัปเดตเองให้ตรวจเครื่องหมายลบด้วย
- **`RuntimeError: Expected all tensors to be on the same device`** ย้ายทั้งโมเดลและ batch ไปที่ `device` เดียวกัน การย้าย batch ต้องทำในลูปทุกรอบ
- **รูปทรงไม่ตรงกับ `nn.Linear`** ข้อมูลที่มี feature เดียวต้องเป็น `(N, 1)` ใช้ `reshape(-1, 1)` ถ้าเป้าหมายเป็น `(N,)` แต่คำทำนายเป็น `(N, 1)` `nn.MSELoss` จะ broadcast เป็น `(N, N)` และให้ค่าผิดโดยมีเพียงคำเตือน
- **โมเดลไม่เรียนรู้เลย** ตรวจว่าส่ง `model.parameters()` ของโมเดลตัวที่ใช้จริงให้ optimizer และไม่ได้สร้างโมเดลใหม่หลังสร้าง optimizer

### 1.6 โจทย์ท้ายบท

1. แก้ `batch_size` เป็น 1, 5 และ 20 แล้วฝึก 20 epoch เท่ากัน นับจำนวนการอัปเดตของแต่ละแบบ และอธิบายว่าเหตุใดเส้น loss ของ `batch_size=1` จึงส่ายที่สุด
2. บน $L=(w-3)^2$ ลองเพิ่ม learning rate ทีละน้อย บันทึกทั้ง $w$ และ loss แล้วหาตัวอย่างที่ $w$ ข้ามจุดต่ำสุดแต่ loss ยังลดลง
3. ย้ายบรรทัด `optimizer.zero_grad()` ออกจากลูป แล้วเทียบ $m,b$ และ loss กับของเดิม อธิบายผลด้วยการสะสมของ `.grad`

---

## บทที่ 2 — จาก nn.Linear ตัวเดียวสู่ Neural Network และ Layer Degradation

บทที่ 1 ฝึกโมเดลที่เล็กที่สุด คือ `nn.Linear(1, 1)` บทนี้ตอบคำถามต่อเนื่องกัน **ถ้านำ `nn.Linear` หลายตัวมาต่อกันจะได้อะไร เขียนเป็นสมการและ Python อย่างไร และฝึกด้วยลูปเดิมได้หรือไม่** จากนั้นจึงต่อไปถึงงานจำแนกคลาส และปัญหาที่เกิดเมื่อเพิ่มชั้นมากขึ้น

**หัวข้อของบทนี้ตรงกับโน้ตบุ๊ก** [02_neural_network_and_degradation.ipynb](notebooks/02_neural_network_and_degradation.ipynb)

| หัวข้อใน 2.1 | หัวข้อในโน้ตบุ๊ก 02 |
|---|---|
| nn.Linear หนึ่งชั้นคำนวณอะไร | A1, A2, A3 และ A4 |
| ต่อหลายชั้น และเหตุที่ต้องมี activation | B1 |
| Activation function ใน PyTorch และตำแหน่งที่ใส่ | B2 |
| เขียนโครงข่ายใน PyTorch | B3 |
| ฝึกโครงข่ายด้วยลูปเดิม | ส่วน C |
| จาก regression สู่ classification | D1, D2 และ D3 |
| เมื่อเพิ่มชั้นแล้วฝึกยากขึ้น | E1, E2 และ E3 |

### 2.1 แนวคิด

#### nn.Linear หนึ่งชั้นคำนวณอะไร

`nn.Linear(in_features, out_features)` รับตัวเลขเข้า `in_features` ตัว และให้ตัวเลขออก `out_features` ตัว เอาต์พุตแต่ละตัวคือผลรวมถ่วงน้ำหนักของอินพุตทุกตัว บวกไบแอสของตัวเอง

![สมการของ nn.Linear ขนาด 1→1, 2→1 และ 2→3](images/slides/n01_linear_equations.jpg)

| ชั้น | สมการ | พารามิเตอร์ |
|---|---|---|
| `nn.Linear(1, 1)` | $o_1=wx+b$ | 2 |
| `nn.Linear(2, 1)` | $o_1=w_1x_1+w_2x_2+b_1$ | 3 |
| `nn.Linear(2, 3)` | สามสมการด้านล่าง | 9 |

ใน `nn.Linear(2, 3)` เอาต์พุตสามตัวรับอินพุตสองตัวเดียวกัน แต่แต่ละเอาต์พุตมีน้ำหนักและไบแอสชุดของตัวเอง

$$
\begin{aligned}
o_1 &= w_{11}x_1 + w_{12}x_2 + b_1\\
o_2 &= w_{21}x_1 + w_{22}x_2 + b_2\\
o_3 &= w_{31}x_1 + w_{32}x_2 + b_3
\end{aligned}
$$

อ่านดัชนี $w_{ij}$ ว่า “น้ำหนักของสายที่เข้าเอาต์พุตตัวที่ $i$ จากอินพุตตัวที่ $j$” กฎนับพารามิเตอร์ทั่วไปคือ $\text{in}\times\text{out}+\text{out}$

เมื่อเรียงน้ำหนักของเอาต์พุตแต่ละตัวเป็นหนึ่งแถว สามสมการนี้คือการคูณเมทริกซ์ครั้งเดียว

$$
\begin{bmatrix}o_1\\o_2\\o_3\end{bmatrix}
=\begin{bmatrix}w_{11}&w_{12}\\w_{21}&w_{22}\\w_{31}&w_{32}\end{bmatrix}
\begin{bmatrix}x_1\\x_2\end{bmatrix}
+\begin{bmatrix}b_1\\b_2\\b_3\end{bmatrix}
\qquad\Longleftrightarrow\qquad \mathbf{o}=W\mathbf{x}+\mathbf{b}
$$

![รูปทรงของสมการเมทริกซ์: o มี 3 ช่อง, W มี 3 แถว 2 คอลัมน์, x มี 2 ช่อง, b มี 3 ช่อง และหนึ่งแถวของ W สร้างเอาต์พุตหนึ่งตัว](images/slides/n02_matrix_form.jpg)

`layer.weight` จึงมีรูปทรง `(out_features, in_features)` หนึ่งแถวของ $W$ สร้างเอาต์พุตหนึ่งตัว ใน Python เขียนได้สามแบบที่ให้ค่าเท่ากัน

| แบบ | Python |
|---|---|
| ทีละสมการ | `o1 = W[0, 0] * x[0] + W[0, 1] * x[1] + b[0]` (ดัชนีเริ่มที่ 0 ดังนั้น `W[0, 1]` คือ $w_{12}$) |
| สมการเมทริกซ์ | `o = W @ x + b` |
| เรียกชั้น | `o = layer(x)` |

ตอนฝึก `DataLoader` ส่งข้อมูลมาเป็น batch รูปทรง `(N, 2)` หนึ่งแถวต่อหนึ่งตัวอย่าง ชั้นคำนวณสมการเดียวกันกับทุกแถว $O=XW^{\mathsf T}+\mathbf{b}$ ได้ผลรูปทรง `(N, 3)` ต้องสลับแกนเป็น $W^{\mathsf T}$ เพราะตัวอย่างเรียงเป็นแถว ส่วน $\mathbf{b}$ ถูกบวกเข้าทุกแถวโดยอัตโนมัติ (broadcasting) เมื่อป้อนเป็น batch แกนแรกของ Tensor คือจำนวนตัวอย่าง ชั้นเปลี่ยนเฉพาะแกนสุดท้าย

#### ต่อหลายชั้น และเหตุที่ต้องมี activation

ต่อ `nn.Linear(2, 3)` เข้ากับ `nn.Linear(3, 1)` ค่ากลางทางสามตัวเรียกว่า **hidden** จำนวนเอาต์พุตของชั้นแรกต้องเท่ากับจำนวนอินพุตของชั้นที่สอง

$$
\mathbf{h}=W_1\mathbf{x}+\mathbf{b}_1,\qquad o=W_2\mathbf{h}+b_2
$$

ถ้าต่อชั้นเชิงเส้นล้วน ๆ จะไม่ได้อะไรเพิ่ม เมื่อแทน $\mathbf{h}$ ลงในสมการของ $o$ ผลยังอยู่ในรูป $W\mathbf{x}+\mathbf{b}$ สองชั้นจึงยุบเป็นชั้นเดียวได้ จะต่อกี่ชั้นก็ยังได้เส้นตรง

$$
o=W_2(W_1\mathbf{x}+\mathbf{b}_1)+b_2=(W_2W_1)\,\mathbf{x}+(W_2\mathbf{b}_1+b_2)
$$

![ต่อ Linear สองชั้นยังเป็น Linear ชั้นเดียว จนกว่าจะคั่นด้วย activation](images/slides/n03_stack_needs_activation.jpg)

**Activation function** คือฟังก์ชันไม่เชิงเส้นที่โดยทั่วไปทำกับค่าแต่ละตัวแยกกัน (ข้อยกเว้นคือ softmax ที่ใช้ตรงปลายทาง ซึ่งนำคะแนนของทุกคลาสมาคำนวณร่วมกัน โดยยกกำลังฐาน $e$ แล้วหารด้วยผลรวม) เมื่อคั่นไว้ระหว่างชั้น $\mathbf{h}=f(W_1\mathbf{x}+\mathbf{b}_1)$ ชั้นทั้งสองยุบรวมกันไม่ได้อีก โครงข่ายจึงสร้างเส้นโค้งและขอบเขตที่ซับซ้อนได้

#### Activation function ใน PyTorch และตำแหน่งที่ใส่

| ใน PyTorch | สูตร | ช่วงเอาต์พุต | ใช้เมื่อ |
|---|---|---|---|
| `nn.ReLU()` | $\max(0,z)$ | $[0,\infty)$ | ตัวเลือกเริ่มต้นของ hidden layer คำนวณเร็ว ความชันฝั่งบวกเท่ากับ 1 |
| `nn.LeakyReLU(0.1)` | $z$ ถ้า $z>0$ มิฉะนั้น $0.1z$ | $(-\infty,\infty)$ | เมื่อ ReLU ทำให้หลายหน่วยค้างที่ศูนย์ |
| `nn.Sigmoid()` | $\dfrac{1}{1+e^{-z}}$ | $(0,1)$ | แปลงคะแนนหนึ่งค่าเป็นความน่าจะเป็น ความชันสูงสุดเพียง 0.25 |
| `nn.Tanh()` | $\tanh(z)$ | $(-1,1)$ | ต้องการค่าที่มีทั้งบวกและลบรอบศูนย์ ปลายกราฟแบนเช่นเดียวกับ sigmoid |
| `nn.GELU()`, `nn.SiLU()` | คล้าย ReLU แต่โค้งเรียบ | ต่ำสุดประมาณ $-0.17$ และ $-0.28$ ไม่มีขอบบน | สถาปัตยกรรมรุ่นใหม่ เช่น Transformer และ CNN บางรุ่น |
| `nn.Softmax(dim=1)` | $\dfrac{e^{z_k}}{\sum_j e^{z_j}}$ | $(0,1)$ รวมได้ 1 | แปลงคะแนนหลายคลาสเป็นความน่าจะเป็น ใช้ที่ปลายทาง ไม่ใช้เป็น hidden |

การวางมีกฎสองข้อ

1. **ระหว่างชั้น `nn.Linear` ทุกคู่** ใส่ activation หนึ่งตัว รูปแบบของ hidden layer คือ `Linear → activation`
2. **หลังชั้นสุดท้ายไม่ใส่** เมื่อ loss ต้องการคะแนนดิบ ได้แก่ `nn.MSELoss` สำหรับ regression ซึ่งคำตอบเป็นจำนวนจริงใดก็ได้ และ `nn.CrossEntropyLoss` กับ `nn.BCEWithLogitsLoss` ซึ่งรวม softmax หรือ sigmoid ไว้ในตัวแล้ว

![ตำแหน่งของ activation: หลัง Linear ของ hidden layer ทุกชั้น และไม่ใส่หลังชั้นเอาต์พุต](images/slides/n04_activation_placement.jpg)

เขียนได้สองแบบที่ให้ผลเท่ากัน แบบโมดูล `nn.ReLU()` ใช้วางเป็นชั้นใน `nn.Sequential` หรือประกาศใน `__init__` ส่วนแบบฟังก์ชัน `torch.relu(x)` ใช้เรียกใน `forward` โดยตรง

#### เขียนโครงข่ายใน PyTorch

โครงข่ายที่เรียงชั้น `Linear → activation → Linear → …` เรียกว่า **Multi-Layer Perceptron (MLP)** สมการของโครงข่ายที่มี hidden สองชั้นคือ

$$
\mathbf{h}_1=f(W_1\mathbf{x}+\mathbf{b}_1),\qquad \mathbf{h}_2=f(W_2\mathbf{h}_1+\mathbf{b}_2),\qquad \mathbf{o}=W_3\mathbf{h}_2+\mathbf{b}_3
$$

![แผนภาพจาก Perceptron 1 ตัวสู่โครงข่าย MLP หลายชั้นที่มี activation แบบไม่เชิงเส้น](images/slides/n07_perceptron_to_mlp.jpg)

| แบบ | เขียนอย่างไร | เหมาะกับ |
|---|---|---|
| คำนวณเอง | `torch.relu(X @ W1.T + b1) @ W2.T + b2` | ทำความเข้าใจว่าข้างในเกิดอะไร |
| `nn.Sequential` | เรียงชั้นตามลำดับ ข้อมูลไหลจากบนลงล่าง | โครงข่ายที่ต่อเป็นเส้นตรง |
| คลาส `nn.Module` | ประกาศชั้นใน `__init__` เขียนทางเดินใน `forward` | ทุกกรณี รวมถึงโครงข่ายที่มีทางแยกหรือทางลัด |

ในคลาส `nn.Module` ชั้นที่เก็บเป็น `self.ชื่อ` ถูกลงทะเบียนโดยอัตโนมัติ `model.parameters()` จึงรวบรวมพารามิเตอร์ของทุกชั้นส่งให้ optimizer ได้ และ `model.to(device)` ย้ายได้ทั้งโมเดล บรรทัดแรกของ `__init__` ต้องเป็น `super().__init__()` เสมอ เพื่อให้กลไกลงทะเบียนนี้เริ่มทำงาน

#### ฝึกโครงข่ายด้วยลูปเดิม

ลูปฝึกจากบทที่ 1 ไม่รู้ว่าโมเดลข้างในมีกี่ชั้น มันเรียก `model(xb)` แล้วให้ autograd ย้อนหา gradient ของพารามิเตอร์ทุกตัวในทุกชั้นด้วยกฎลูกโซ่ จากนั้น optimizer ปรับทุกตัวด้วยสูตรเดิม เราจึงเปลี่ยนเฉพาะช่องโมเดลและช่อง loss

![ลูปฝึกเดิม เปลี่ยนเฉพาะโมเดลและ loss](images/slides/n06_same_loop_new_model.jpg)

| ช่อง | บทที่ 1 | ระบบชุดที่ 1 (ฟิตเส้นโค้ง) | ระบบชุดที่ 2 (จำแนกคลาส) |
|---|---|---|---|
| ข้อมูล | 20 จุดบนเส้นตรง | 200 จุดบนเส้นโค้ง | 450 จุด สามคลาส |
| โมเดล | `nn.Linear(1, 1)` | `MLP(1, 32, 1)` | `MLP(2, 16, 3)` |
| loss | `nn.MSELoss()` | `nn.MSELoss()` | `nn.CrossEntropyLoss()` |
| optimizer | SGD | Adam | Adam |
| ลูปฝึก | 5 บรรทัด | เหมือนเดิม | เหมือนเดิม |

#### จาก regression สู่ classification

งาน regression ตอบเป็นตัวเลขหนึ่งตัว ชั้นสุดท้ายจึงเป็น `nn.Linear(…, 1)` งาน classification ต้องเลือกหนึ่งคลาสจาก $K$ คลาส เราเปลี่ยนเพียงสองจุด

1. **ชั้นสุดท้ายมีเอาต์พุต $K$ ตัว** หนึ่งตัวต่อหนึ่งคลาส นี่คือ $o_1,o_2,o_3$ ของ `nn.Linear(…, 3)` เรียกค่าเหล่านี้ว่า **logits** หรือคะแนนดิบ ตัวที่มากที่สุดคือคลาสที่โมเดลเลือก
2. **loss เปลี่ยนเป็น cross-entropy** ซึ่งวัดว่าโมเดลให้ความน่าจะเป็นกับคลาสที่ถูกต้องมากแค่ไหน

softmax แปลงคะแนนเป็นความน่าจะเป็นที่รวมกันได้ 1 แล้ว loss หยิบความน่าจะเป็นของคลาสที่ถูกมาคิดค่าปรับ ถ้า $p_{\text{ถูก}}$ ใกล้ 1 จะได้ $L$ ใกล้ 0 ถ้าใกล้ 0 จะได้ $L$ สูงมาก

$$
p_k=\frac{e^{o_k}}{\sum_{j}e^{o_j}},\qquad L=-\log p_{\text{ถูก}}
$$

![จาก logits สามตัว ผ่าน softmax เป็นความน่าจะเป็น แล้วเลือกคลาสและคิด loss](images/slides/n05_classification_head.jpg)

ในสูตรนี้และใน PyTorch $\log$ หมายถึงลอการิทึมธรรมชาติ ($\ln$ ฐาน $e$) ตัวอย่าง logits $(2.0,\ 1.0,\ 0.1)$ เมื่อคลาสที่ถูกคือคลาส 0 ได้ $e^{2}\approx7.389,\ e^{1}\approx2.718,\ e^{0.1}\approx1.105$ รวมประมาณ $11.213$ ความน่าจะเป็นคือ $(0.659,\ 0.242,\ 0.099)$ และ $L=-\ln 0.659\approx0.417$ `nn.CrossEntropyLoss()` ทำสองขั้นนี้ให้ในคราวเดียว จึงต้องป้อน logits ดิบ และป้ายกำกับต้องเป็นเลขคลาสชนิดจำนวนเต็ม (`torch.long`) รูปทรง `(N,)`

โครงข่ายจำแนกภาพในบทที่ 4 ใช้หลักเดียวกัน ภาพ $28\times28$ ถูกคลี่เป็นเวกเตอร์ 784 ตัว ผ่าน `784 → 256 → 128 → 10` ได้ 10 logits สำหรับ 10 คลาส

#### เมื่อเพิ่มชั้นแล้วฝึกยากขึ้น

สัญญาณความผิดพลาดต้องเดินย้อนจากเอาต์พุตผ่านทุกชั้นกว่าจะถึงชั้นแรก และตามกฎลูกโซ่ มันถูกคูณด้วยตัวคูณของชั้นหนึ่งครั้งต่อหนึ่งชั้นที่ผ่าน $\frac{\partial L}{\partial \mathbf{h}_1}=\frac{\partial L}{\partial \mathbf{o}}\cdot J_n\cdot J_{n-1}\cdots J_2$ โดย $J_k$ ประกอบจากน้ำหนัก $W_k$ และความชัน $f'(z)$ ของ activation ที่คั่นอยู่ จำนวนครั้งที่คูณจึงเพิ่มตามจำนวนชั้นที่ย้อนผ่าน หากตัวคูณมีขนาดเล็กซ้ำ ๆ ชั้นต้นแทบไม่ได้รับการแก้ไข (**vanishing gradient**) sigmoid มีความชันไม่เกิน 0.25 จึงเกิดง่าย ในทางกลับกัน ตัวคูณที่ใหญ่ซ้ำ ๆ ทำให้ก้าวเดียวพาน้ำหนักกระเด็นจน loss คำนวณต่อไม่ได้ (**exploding gradient**) ส่วน **layer degradation** สังเกตจาก training loss ของโมเดลลึกที่สูงกว่าโมเดลตื้น เมื่อฝึกด้วยข้อมูลและจำนวนก้าวเท่ากัน โจทย์ในโน้ตบุ๊กให้คืนเวกเตอร์เดิมบวกส่วนแก้ไขเล็ก ๆ ทางลัด $y=x+F(x)$ จึงเหมาะเป็นพิเศษ เพราะส่งค่าเดิมได้ทันทีและให้บล็อกเรียนเฉพาะส่วนต่าง ตอนย้อนกลับยังมีเส้นทางตรงจากผลลัพธ์ถึงอินพุตด้วย

โน้ตบุ๊กทดลองวิธีแก้อีกสามอย่างกับโครงข่ายลึก 15 ชั้น **Kaiming initialization** ตั้งขนาดน้ำหนักเริ่มต้นให้สัญญาณไม่หดหรือขยายเมื่อผ่าน ReLU **BatchNorm** ปรับสเกลของสัญญาณในแต่ละชั้นระหว่างฝึก และ **gradient clipping** ย่อ gradient ทั้งชุดลงเมื่อขนาดรวม (L2 norm) เกินค่าที่กำหนด ชั้นที่วนสร้างต้องเก็บใน `nn.ModuleList` เพื่อให้โมเดลลงทะเบียนพารามิเตอร์ครบ

![เปรียบเทียบเส้นทางของ gradient ผ่านหลายชั้นกับเส้นทางที่มีทางลัด](images/slides/diag02_vanishing_vs_skip.jpg)

### 2.2 ฟังก์ชันและคลาสสำคัญ

| เครื่องมือ | เลือกใช้เมื่อ |
|---|---|
| `nn.Linear(in, out)`, `.weight`, `.bias` | หนึ่งชั้น $\mathbf{o}=W\mathbf{x}+\mathbf{b}$ โดย `weight` มีรูปทรง `(out, in)` |
| `nn.ReLU`, `nn.LeakyReLU`, `nn.Sigmoid`, `nn.Tanh`, `nn.GELU`, `nn.SiLU` | คั่นระหว่างชั้นเชิงเส้นของ hidden layer |
| `nn.Sequential`, `nn.Module`, `nn.ModuleList` | เรียงชั้นต่ออนุกรม เขียนทางเดินเองใน `forward` และเก็บบล็อกที่วนสร้างให้ลงทะเบียนครบ |
| `nn.MSELoss`, `nn.CrossEntropyLoss`, `nn.BCEWithLogitsLoss` | regression, จำแนกหลายคลาสจาก logits กับเลขคลาส และจำแนกสองคลาสจากคะแนนหนึ่งค่า |
| `argmax(dim=1)`, `random_split`, `model.eval()` | เลือกคลาสคะแนนสูงสุด แบ่งชุดฝึกกับชุดทดสอบ และตั้งโหมดวัดผล |
| `nn.init.kaiming_normal_`, `nn.BatchNorm1d` | ตั้งสเกลน้ำหนักให้เหมาะกับ ReLU หรือปรับสเกลสัญญาณแยกตาม feature |
| `nn.utils.clip_grad_norm_` | จำกัด norm รวมของ gradient หลัง `backward()` และก่อน `step()` |

### 2.3 โค้ดตัวอย่าง

**สมการของ `nn.Linear(2, 3)` สามแบบ** กำหนดน้ำหนักเองเพื่อเทียบกับการคิดมือ ที่ $(x_1,x_2)=(2,3)$ ต้องได้ $(-1,\ 8,\ -2)$

```python
import torch
from torch import nn

layer = nn.Linear(2, 3)
with torch.no_grad():
    layer.weight.copy_(torch.tensor([[1.0, -1.0], [0.5, 2.0], [-2.0, 1.0]]))
    layer.bias.copy_(torch.tensor([0.0, 1.0, -1.0]))
W, b = layer.weight, layer.bias
x = torch.tensor([2.0, 3.0])

o1 = W[0, 0] * x[0] + W[0, 1] * x[1] + b[0]      # ทีละสมการ
o2 = W[1, 0] * x[0] + W[1, 1] * x[1] + b[1]
o3 = W[2, 0] * x[0] + W[2, 1] * x[1] + b[2]
print([o1.item(), o2.item(), o3.item()])         # ทีละสมการ
print((W @ x + b).tolist())                      # สมการเมทริกซ์
print(layer(x).tolist())                         # เรียกชั้น

X = torch.tensor([[2.0, 3.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 2.0]])
print(X.shape, "→", layer(X).shape, torch.allclose(X @ W.T + b, layer(X)))
```

**ระบบเต็มสำหรับจำแนกคลาส** ใช้ลูปห้าบรรทัดเดิม เปลี่ยนเฉพาะโมเดลและ loss เซลล์นี้ต่อจากบล็อกก่อนหน้า (ใช้ `torch` และ `nn` ที่ import ไว้แล้ว) และใช้ `train_set` กับ `test_set` ที่เตรียมไว้ในโน้ตบุ๊ก ซึ่งแต่ละตัวอย่างมีพิกัด 2 ค่าและเลขคลาส 0–2

```python
class MLP(nn.Module):
    def __init__(self, n_in, n_hidden, n_out, activation=nn.ReLU):
        super().__init__()
        self.fc1 = nn.Linear(n_in, n_hidden)
        self.fc2 = nn.Linear(n_hidden, n_hidden)
        self.fc3 = nn.Linear(n_hidden, n_out)
        self.act = activation()

    def forward(self, x):
        h1 = self.act(self.fc1(x))          # hidden ชั้นที่ 1: Linear → activation
        h2 = self.act(self.fc2(h1))         # hidden ชั้นที่ 2: Linear → activation
        return self.fc3(h2)                 # ชั้นเอาต์พุต: ไม่มี activation

device = "cuda" if torch.cuda.is_available() else "cpu"
train_loader = torch.utils.data.DataLoader(train_set, batch_size=32, shuffle=True)   # ข้อมูล
model = MLP(2, 16, 3).to(device)                                                     # โมเดล
loss_fn = nn.CrossEntropyLoss()                                                      # loss
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)                            # optimizer

model.train()
for epoch in range(100):                                                             # ลูปฝึก
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)                  # 1 forward ได้รูปทรง (N, 3)
        loss = loss_fn(logits, yb)          # 2 loss จาก logits ดิบกับเลขคลาส
        optimizer.zero_grad()               # 3
        loss.backward()                     # 4
        optimizer.step()                    # 5

model.eval()                                                                         # วัดผล
correct = 0
with torch.inference_mode():
    for xb, yb in torch.utils.data.DataLoader(test_set, batch_size=128):
        xb, yb = xb.to(device), yb.to(device)
        correct += (model(xb).argmax(dim=1) == yb).sum().item()
print(f"ทายถูกบนชุดทดสอบ {correct / len(test_set):.1%}")
```

### 2.4 ผลการทดลอง

| การทดลอง | สิ่งที่อ่านได้จากรันนี้ |
|---|---|
| สมการของ `nn.Linear` | `Linear(1, 1)` ที่ตั้ง $w=3,\ b=1$ และป้อน $x=2$ ได้ $3(2)+1=7$ · `Linear(2, 1)` ที่ตั้ง $w_1=1,\ w_2=-1,\ b_1=0.5$ และป้อน $(2,3)$ ได้ $1(2)+(-1)(3)+0.5=-0.5$ · `Linear(2, 3)` ได้ $(-1,\ 8,\ -2)$ ตรงกับคิดมือทั้งสามแบบ และ batch `(4, 2)` ให้ผล `(4, 3)` |
| ต่อสองชั้น โดยชั้นแรกให้ $\mathbf{h}=(-1,\ 8,\ -2)$ และชั้นที่สองใช้ $W_2=[1,\ 0.5,\ -1]$, $b_2=2$ | `Linear → Linear` ได้ $1(-1)+0.5(8)+(-1)(-2)+2=7$ เท่ากับชั้นเดียวที่ยุบแล้ว ($W_{\text{รวม}}=[3.25,\ -1]$, $b_{\text{รวม}}=3.5$) ส่วน `Linear → ReLU → Linear` เปลี่ยนค่า hidden เป็น $(0,\ 8,\ 0)$ จึงได้ $0.5(8)+2=6$ |
| ความชันสูงสุดของ activation | ReLU 1, LeakyReLU 1, Sigmoid 0.25, Tanh 1, GELU 1.129 และ SiLU 1.100 |
| จำนวนพารามิเตอร์ | `MLP(2, 16, 3)` มี 371 ตัว และ MLP สำหรับภาพ `784 → 256 → 128 → 10` มี 235,146 ตัว |
| ฟิตเส้นโค้ง $\sin(2x)$ 300 epoch | MSE ของ `Linear(1, 1)` 0.4437, MLP ไม่มี activation (1,153 พารามิเตอร์) 0.4445, MLP + ReLU 0.0100 และ MLP + Tanh 0.0115 |
| cross-entropy ของ logits $(2, 1, 0.1)$ | ความน่าจะเป็น $(0.659,\ 0.242,\ 0.099)$ และ loss คิดเอง / `nn.CrossEntropyLoss` ได้ 0.4170 / 0.4170 |
| จำแนกจุด 450 จุดที่เรียงเป็นวงแหวนซ้อนกันสามวง วงละคลาส | ชั้นเชิงเส้นทายถูก 38.3% บนชุดฝึกและ 30.0% บนชุดทดสอบ ส่วน MLP ทายถูก 100.0% ทั้งสองชุด |
| norm ของ gradient ในโครงข่าย 15 ชั้น | Sigmoid ที่ชั้นแรก 9.69e-13 และชั้นท้าย 3.17e-01 ส่วนชั้นแรกของ ReLU + Kaiming ได้ 9.87e-01, ReLU + BatchNorm ได้ 1.80e+00 และ ReLU + ทางลัดได้ 7.41e+00 |
| gradient ระเบิดในโครงข่าย 15 ชั้น | MSE เริ่มต้น 1.31e+04 รอบที่ไม่จำกัด norm พบ NaN ที่การวัดครั้งที่ 3 คือหลังอัปเดตเพียง 2 ก้าว รอบที่จำกัด norm ฝึกครบ 50 ก้าวและจบด้วย MSE 7987.59 การฝึกต่อได้ยังต้องพิจารณาควบคู่กับขนาดความผิดพลาด |
| เพิ่มความลึก | training MSE ของ plain 6 ชั้น 0.4690, plain 20 ชั้น 1.0428 และ residual 20 ชั้น 0.1089 เทียบสองค่าแรกเพื่อดู degradation แล้วเทียบสองค่าหลังเพื่อดูผลของทางลัดที่ความลึกเดียวกัน |

![ซ้ายคือรูปทรงของ activation หกตัว ขวาคือความชันของแต่ละตัว](images/results/ch02_activations.png)

![ซ้ายคือเส้นที่โมเดลสี่ตัวฟิตกับจุดบนเส้นโค้ง ขวาคือ loss ระหว่างฝึก](images/results/ch02_curve_fit.png)

![สีพื้นแสดงคลาสที่โมเดลทาย ชั้นเชิงเส้นแบ่งด้วยเส้นตรง ส่วน MLP ล้อมแต่ละวงได้](images/results/ch02_mlp_rings.png)

![ขนาด gradient รายชั้นบนแกนตั้งลอการิทึม ชั้นใกล้อินพุตอยู่ซ้ายสุด](images/results/ch02_grad_vanishing.png)

![ความคลาดเคลื่อนระหว่างฝึกเมื่อเปิดและปิดการจำกัด norm](images/results/ch02_exploding_clip.png)

![training MSE ของโครงข่ายตื้น ลึก และลึกพร้อมทางลัด](images/results/ch02_degradation_skip.png)

### 2.5 ข้อผิดพลาดที่พบบ่อย

- **เพิ่มชั้นแล้วโมเดลยังได้เส้นตรง** ตรวจว่ามี activation คั่นระหว่างชั้น `nn.Linear` ทุกคู่ ชั้นเชิงเส้นที่ต่อกันโดยตรงยุบเป็นชั้นเดียว
- **ใส่ softmax ก่อน `nn.CrossEntropyLoss`** ส่ง logits ดิบจากชั้นสุดท้าย เพราะ loss นี้ทำ softmax ให้แล้ว การทำซ้ำเท่ากับทำ softmax บนความน่าจะเป็นแทน logits ค่าที่ได้จึงเพี้ยน gradient เล็กลง และฝึกช้า
- **`mat1 and mat2 shapes cannot be multiplied`** จำนวนเอาต์พุตของชั้นหนึ่งต้องเท่ากับจำนวนอินพุตของชั้นถัดไป และแกนสุดท้ายของข้อมูลต้องเท่ากับ `in_features`
- **ป้ายกำกับผิดชนิด** `nn.CrossEntropyLoss` ต้องการเลขคลาสชนิด `torch.long` รูปทรง `(N,)` ไม่ใช่ `float` และไม่ใช่ `(N, 1)`
- **optimizer มองไม่เห็นชั้นที่สร้างเพิ่ม** เรียก `super().__init__()` ก่อน และเก็บชั้นที่วนสร้างใน `nn.ModuleList` ไม่ใช่ลิสต์ธรรมดาของ Python
- **แก้ gradient จางด้วย clipping** ตรวจ norm รายชั้นก่อน ถ้าชั้นต้นมีค่าน้อยมาก ให้ทดลองเปลี่ยน activation และการตั้งน้ำหนัก หรือเพิ่มทางลัด ส่วน clipping ช่วยจำกัดก้าวเมื่อ norm ใหญ่
- **สรุปว่าเกิด overfitting ทันทีที่โมเดลลึกฝึกได้แย่** ตรวจ training loss ที่ข้อมูลและจำนวนรอบเท่ากันก่อน การวินิจฉัย overfitting ต้องดูช่องว่างระหว่างชุดฝึกกับชุดตรวจสอบด้วย

### 2.6 โจทย์ท้ายบท

1. เขียนสมการของ $o_1$ และ $o_2$ สำหรับ `nn.Linear(3, 2)` นับจำนวนพารามิเตอร์ แล้วตรวจกับ `layer.weight.shape` และ `sum(p.numel() for p in layer.parameters())`
2. ในระบบฟิตเส้นโค้ง เปลี่ยน activation เป็น `nn.Sigmoid`, `nn.LeakyReLU` และ `nn.GELU` โดยแก้เพียงอาร์กิวเมนต์เดียว เทียบ MSE และรูปทรงของเส้นที่ได้
3. เอา ReLU ออกจาก MLP ที่จำแนกวงแหวน แล้ววาดสีพื้นใหม่ อธิบายรูปทรงที่ได้ด้วยการยุบชั้นเชิงเส้น
4. ใช้ข้อมูลและจำนวนก้าวเดิมเปรียบเทียบโมเดลลึกที่เปิดและปิดทางลัด บันทึกทั้ง norm ชั้นแรกหลังย้อนกลับครั้งแรก และ training loss หลังฝึก สองค่านี้ตอบคำถามต่างกันอย่างไร

---

## บทที่ 3 — Hugging Face Hub, HF_TOKEN และ DataLoader

### 3.1 แนวคิด

ตอนอ่านรูปด้วย OpenCV เรารู้ชื่อไฟล์ แต่อาร์เรย์พิกเซลเพียงอย่างเดียวบอกไม่ได้ว่าใบถั่วเป็นโรคอะไร การฝึกแบบมีผู้สอนต้องเก็บภาพคู่กับป้ายกำกับ และต้องรู้ว่าแต่ละภาพอยู่ในชุดฝึก ชุดตรวจสอบ หรือชุดทดสอบ Hugging Face Hub มีหน้า **Datasets** ให้ค้นชุดข้อมูล ส่วน **Models** รวมโมเดลที่ฝึกไว้และ **Spaces** รวมแอปสาธิต เมื่อเลือกชุดข้อมูล ให้อ่านที่มาและความหมายของป้ายกำกับใน Dataset Card แล้วเปิดตัวอย่างสักแถวเพื่อตรวจว่าภาพ คอลัมน์ และชื่อคลาสตรงกับโจทย์

![หน้าค้นชุดข้อมูลบน Hub](images/hf/hf_01_datasets_browse.png)

![Dataset Card ของ beans สำหรับอ่านที่มาของภาพใบถั่ว](images/hf/hf_02_beans_card.png)

![Dataset Viewer ของ beans สำหรับเทียบภาพในแถวกับป้ายกำกับ](images/hf/hf_02b_beans_viewer.png)

ในแท็บไฟล์ของ beans ข้อมูลจัดเก็บเป็น Parquet ซึ่งแยกข้อมูลตามคอลัมน์ ไลบรารีเปิดให้เราอ่านเป็นแถวที่มีทั้งภาพและเลขคลาสได้ ก่อนเลือกข้อมูลไปใช้งานให้แยกคำถามสองข้อ คือ *เจ้าของอนุญาตให้นำไปทำอะไร* ซึ่งดูจากใบอนุญาต และ *บัญชีนี้เข้าถึงไฟล์ได้หรือยัง* ซึ่งดูจากเงื่อนไขการเข้าถึง ตัวอย่างด้านล่างใช้ CIFAR-10 ดูตำแหน่งข้อมูลใบอนุญาต และใช้ ImageNet ดูหน้าขอสิทธิ์

![ไฟล์ Parquet ของชุดข้อมูล beans](images/hf/hf_03_beans_parquet_files.png)

![หน้า CIFAR-10 สำหรับตรวจข้อมูลใบอนุญาต](images/hf/hf_04_cifar10_license.png)

![หน้าชุดข้อมูล ImageNet ที่กำหนดให้ขอสิทธิ์เข้าถึงไฟล์](images/hf/hf_05_imagenet_gated.png)

**สร้างและเก็บ HF_TOKEN** ภาพเสื้อผ้า Fashion-MNIST และภาพใบถั่วในบทนี้เป็นชุดสาธารณะ ผู้เรียนเริ่มทดลองได้ทันที สำหรับคลังที่จำกัดสิทธิ์ ให้เข้าสู่ระบบและทำตามเงื่อนไขบนหน้าคลัง เมื่อบัญชีได้รับสิทธิ์แล้ว โทเคนใช้ยืนยันว่าโปรแกรมกำลังอ่านไฟล์ในนามของบัญชีนั้น [คู่มือการขอสิทธิ์ชุดข้อมูล](https://huggingface.co/docs/hub/datasets-gated)

1. เปิดการตั้งค่าบัญชีที่ **Access Tokens** เลือก **Create new token** ตั้งชื่อให้จำงานได้ และเลือก **Fine-grained** จำกัดสิทธิ์อ่านให้ครอบคลุมเฉพาะคลังที่ใช้งาน [หน้าจัดการโทเคน](https://huggingface.co/settings/tokens)
2. เก็บค่าที่สร้างไว้ในเครื่องส่วนตัว สำหรับ Bash ใช้ช่องป้อนแบบซ่อนในตัวอย่างข้อ 3.3 แล้วเปิด Jupyter จากเทอร์มินัลเดิม ถ้าใช้ไฟล์ส่วนตัว ให้เพิ่ม `.env` ลงใน `.gitignore` ก่อนสร้างไฟล์ จำกัดสิทธิ์อ่านไว้กับเจ้าของ และโหลดค่าเข้าตัวแปรแวดล้อมก่อนเปิดโน้ตบุ๊ก
3. ในสมุดงานตรวจเพียงว่ามีค่าหรือไม่ เก็บค่าจริงให้พ้นจากโค้ด ผลลัพธ์เซลล์ และภาพหน้าจอ หากค่าหลุด ให้เพิกถอนโทเคนเดิมผ่านหน้าตั้งค่าแล้วออกค่าใหม่ [คู่มือ User Access Tokens](https://huggingface.co/docs/hub/security-tokens)

![เอกสารอธิบายชนิดและสิทธิ์ของ access token](images/hf/hf_06_security_tokens_docs.png)

![หน้าคู่มือสิทธิ์แบบ fine-grained](images/hf/hf_07_fine_grained_tokens.png)

![ภาพจำลองแบบฟอร์มเลือกสิทธิ์สำหรับโทเคนอ่านข้อมูล](images/hf/mock01_token_form.png)

![สามขั้นของการเก็บ token: ใส่ .env ใน .gitignore ก่อน เก็บค่าใน .env แล้วป้อนแบบซ่อนในเทอร์มินัล โน้ตบุ๊กจึงไม่เห็นค่าจริง](images/slides/hf_g04_keep_token_secret.jpg)

เมื่อเข้าถึงข้อมูลแล้ว ให้คิดเป็นสองระดับ **Dataset** รับดัชนีหนึ่งตัวและคืนภาพพร้อมป้ายกำกับ ส่วน **DataLoader** เลือกหลายดัชนีแล้วรวมตัวอย่างเป็นแบตช์ รูปเดี่ยวเรียงแกน CHW เมื่อรวมกันจึงได้ NCHW โดย N คือจำนวนภาพ สุ่มลำดับเฉพาะชุดฝึกเพื่อให้แบตช์เปลี่ยนสมาชิกข้ามรอบ ถ้าเก็บแบตช์สุดท้ายที่มีภาพไม่ครบ จำนวนครั้งที่อัปเดตต่อหนึ่ง epoch จะเป็นจำนวนภาพหารด้วยขนาดแบตช์แล้วปัดขึ้น เมื่ออัปเดตน้ำหนักหนึ่งครั้งต่อแบตช์

![แผนภาพไปป์ไลน์ Dataset, transforms.v2 และ DataLoader จากภาพดิบสู่ Mini-Batch](images/slides/diag08_dataset_dataloader.jpg)

### 3.2 ฟังก์ชันและคลาสสำคัญ

| เครื่องมือ | สิ่งที่ต้องอ่านหรือตรวจ |
|---|---|
| `os.environ.get("HF_TOKEN")`, `HfApi.dataset_info` | อ่านสถานะตัวแปรแวดล้อม และตรวจข้อมูลคลังรวมถึงสถานะ gated |
| `load_dataset`, `features` | เลือก split อ่านชนิดคอลัมน์ และแปลงเลขคลาสเป็นชื่อด้วย metadata ของชุดนั้น |
| `v2.ToImage`, `v2.ToDtype` | จัดแกนภาพ แล้วแปลงไบต์เป็นทศนิยมพร้อมปรับสเกลด้วย `scale=True` |
| `Dataset`, `DataLoader` | กำหนดวิธีอ่านหนึ่งคู่ภาพ–ป้ายกำกับ และรวมหลายคู่เป็นแบตช์ |

### 3.3 โค้ดตัวอย่าง

เฉพาะกรณีที่ต้องยืนยันตัวตน ให้ป้อนค่าใน Bash แบบซ่อนแล้วส่งต่อให้โปรแกรมที่เปิดจากเทอร์มินัลนี้

```bash
read -rsp 'HF_TOKEN: ' HF_TOKEN
echo
export HF_TOKEN
jupyter lab
```

ตัวอย่างต่อไปใช้ชุดเสื้อผ้าสาธารณะ ตรวจสถานะโดยแสดงเพียงค่าตรรกะ แล้วตามภาพจากหนึ่งแถวไปจนถึงแบตช์ที่ยังจับคู่เลขคลาสไว้ถูกต้อง

```python
import os
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

print("พบ HF_TOKEN ในตัวแปรแวดล้อม", bool(os.environ.get("HF_TOKEN")))
rows = load_dataset("zalando-datasets/fashion_mnist", split="train")
prepare = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])

class FashionRows(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        return self.transform(row["image"]), row["label"]

loader = DataLoader(FashionRows(rows, prepare), batch_size=64, shuffle=True)
images, labels = next(iter(loader))
print(images.shape, images.dtype, rows.features["label"].int2str(labels[0].item()))
```

### 3.4 ผลการทดลอง

| สิ่งที่ตรวจ | ผลที่อ่านได้ |
|---|---|
| สถานะขณะรัน | พบค่าในตัวแปรแวดล้อม `HF_TOKEN` = False และ ImageNet ระบุ gated = True ค่าตัวแรกตรวจเฉพาะตัวแปรแวดล้อม ผู้ใช้อาจเคยเข้าสู่ระบบไว้บนเครื่องด้วยวิธีอื่น |
| Fashion-MNIST | ฝึก 60,000 ภาพ ทดสอบ 10,000 ภาพ ใช้คอลัมน์ `label` |
| beans | ฝึก 1,034 ภาพ ตรวจสอบ 133 ภาพ ทดสอบ 128 ภาพ คอลัมน์ `labels` มีชื่อคลาส `angular_leaf_spot`, `bean_rust`, `healthy` |
| แบตช์เสื้อผ้าที่ดึงมาตรวจ | รูปทรง `[64, 1, 28, 28]` ชนิด `torch.float32` ค่าพิกเซลต่ำสุด 0.0 สูงสุด 1.0 และมี 938 แบตช์ต่อ epoch |

![ภาพ Fashion-MNIST ก่อนจัดแบตช์ อ่านชื่อคลาสจากป้ายเหนือภาพ](images/results/ch03_fmnist_samples.png)

![ภาพใบถั่วจากชุดฝึก จับคู่กับชื่อโรคหรือใบแข็งแรง](images/results/ch03_beans_samples.png)

![ตัวอย่างจากแบตช์เสื้อผ้าหลังแปลงเป็นเทนเซอร์และสุ่มลำดับ](images/results/ch03_dataloader_batch.png)

### 3.5 ข้อผิดพลาดที่พบบ่อย

- **อ่านหน้า Card ได้แต่ดาวน์โหลดไฟล์ไม่ได้** ตรวจว่าบัญชีได้รับสิทธิ์จากเจ้าของชุดข้อมูลแล้ว และสิทธิ์อ่านของโทเคนครอบคลุมคลังนั้น
- **อ่านป้ายกำกับแล้วเกิด KeyError** เปิดดู `features` ของ split ที่ใช้ เพราะเสื้อผ้าใช้ `label` แต่ใบถั่วใช้ `labels`
- **ภาพมืดหลังแปลงเป็นทศนิยม** ตรวจช่วงค่าก่อนและหลัง transform การใช้ `scale=True` กับภาพไบต์แล้วหารด้วย 255 อีกครั้งทำให้ความเข้มเล็กเกินไป

### 3.6 โจทย์ท้ายบท

1. เลือกใบถั่วหนึ่งแถวจาก Viewer แล้วใช้ metadata ของ split เดียวกันแปลงเลขป้ายกำกับเป็นชื่อ ตรวจว่าชื่อตรงกับที่เห็นบนเว็บหรือไม่
2. เปลี่ยนขนาดแบตช์แล้วทำนายจำนวนแบตช์และขนาดแบตช์สุดท้ายก่อนรัน เปรียบเทียบกับ `len(loader)` แล้วอธิบายว่าจะเสียตัวอย่างใดบ้างหากเปิด `drop_last=True` โดยไม่สุ่มลำดับ

---

## บทที่ 4 — Training Loop มาตรฐาน 5 ขั้น การประเมินผล และ Save/Load

### 4.1 แนวคิด

เมื่อ DataLoader ส่งภาพเสื้อผ้ามาหนึ่งแบตช์ โมเดลให้คะแนนดิบ (logits) ของทุกคลาสสำหรับแต่ละภาพ การเลือกคะแนนสูงสุดบอกได้ว่าทายถูกหรือผิด แต่ยังบอกไม่ได้ว่าควรขยับน้ำหนักเท่าไร เราใช้ cross-entropy วัดว่าคะแนนของคลาสจริงเป็นอย่างไรเมื่อเทียบกับคลาสอื่น ถ้าโมเดลให้โอกาสทุกคลาสเท่ากันในโจทย์ $K$ คลาส loss จะเป็น $-\ln(1/K)=\ln K$ ก่อนฝึกจึงลองเทียบ loss กับค่านี้ จากนั้นให้โมเดลลองจำแบตช์เล็กชุดเดิม ถ้า loss ยังลดลงไม่ได้ ควรตรวจกระบวนการฝึกก่อนลงทุนรันทั้งชุด

หนึ่งแบตช์ผ่าน **ห้าขั้น** ตามลำดับในโน้ตบุ๊ก ได้แก่ **(1) ทำนาย** คะแนนจากภาพ **(2) วัด loss** เทียบคะแนนกับเลขคลาสจริง **(3) ล้างเกรเดียนต์** ที่เหลือจากแบตช์ก่อน **(4) ย้อนกลับ** จาก loss เพื่อหาเกรเดียนต์ของน้ำหนักปัจจุบัน และ **(5) ปรับน้ำหนัก** ตามเกรเดียนต์นั้น ขั้นทำนายและวัด loss ยังใช้น้ำหนักชุดเดิมตลอดทั้งแบตช์ ส่วนน้ำหนักที่ปรับใหม่เริ่มมีผลกับการทำนายครั้งต่อไป เมื่อต้องการ loss เฉลี่ยต่อภาพทั้ง epoch ให้คูณค่าเฉลี่ยของแบตช์ด้วยจำนวนภาพจริงในแบตช์ก่อนสะสม เพราะแบตช์ท้ายอาจสั้นกว่าแบตช์อื่น

![หนึ่งแบตช์ผ่านการทำนาย วัด loss ล้างเกรเดียนต์ ย้อนกลับ และปรับน้ำหนัก](images/slides/diag03_training_loop_5steps.jpg)

แยกหน้าที่ข้อมูลตั้งแต่แรก ชุดฝึกมีไว้ปรับน้ำหนัก ชุด validation มีไว้ติดตามและเลือกวิธีฝึก ส่วนชุด test ใช้วัดโมเดลที่ตัดสินใจแล้ว บทนี้กัน validation จากภาพฝึกโดยรักษาสัดส่วนคลาส ระหว่างประเมินให้ใช้โหมดประเมินและหยุดติดตามอนุพันธ์ ตรวจทั้ง accuracy รวมและ confusion matrix เพราะคะแนนรวมอาจซ่อนคลาสที่ทายพลาดบ่อย สุดท้ายให้บันทึกน้ำหนักแล้วสร้างโมเดลขึ้นใหม่ การเทียบ logits ของภาพชุดเดียวกันก่อนและหลังโหลดตรวจได้ละเอียดกว่าการดูเพียงชื่อคลาสที่ชนะ

### 4.2 ฟังก์ชันและคลาสสำคัญ

| เครื่องมือ | หน้าที่ |
|---|---|
| `nn.Flatten`, `nn.Linear`, `nn.CrossEntropyLoss` | คลี่แต่ละภาพให้ MLP แปลงเป็นคะแนนคลาส แล้ววัดความผิดจาก logits กับเลขคลาสชนิด long |
| `model.train()`, `model.eval()` | กำหนดพฤติกรรมของชั้นที่ขึ้นกับโหมด เช่น BatchNorm และ Dropout |
| `torch.inference_mode()`, `argmax(dim=1)` | ปิดการติดตามอนุพันธ์ขณะวัดผลและเลือกคลาสคะแนนสูงสุดแยกตามภาพ |
| `state_dict()`, `torch.save`, `load_state_dict()` | เก็บพารามิเตอร์และสถานะของชั้น แล้วนำกลับไปใส่โมเดลที่มีโครงสร้างตรงกัน |

### 4.3 โค้ดตัวอย่าง

หลังเซลล์เตรียมข้อมูลของบทนี้มี `train`, `val`, คลาส `MLP` และฟังก์ชัน `evaluate` แล้ว ตัวอย่างฝึกหนึ่งรอบและวัดผลบนภาพที่กันไว้ เก็บจำนวนภาพที่เห็นจริงเพื่อคิดค่าเฉลี่ย

```python
import torch
from torch import nn

model = MLP()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()
model.train()
loss_sum, seen = 0.0, 0
for images, labels in train:
    logits = model(images)                 # 1. ทำนาย
    loss = criterion(logits, labels)       # 2. วัด loss
    optimizer.zero_grad()                  # 3. ล้างเกรเดียนต์
    loss.backward()                        # 4. ย้อนกลับ
    optimizer.step()                       # 5. ปรับน้ำหนัก
    loss_sum += loss.item() * len(labels)
    seen += len(labels)

val_loss, val_acc = evaluate(model, val)
print(loss_sum / seen, val_loss, val_acc)
```

เมื่อรันเซลล์ฝึกโมเดลหลักเสร็จแล้ว ใช้การตรวจแบบเดียวกับท้ายโน้ตบุ๊กเพื่อทดสอบการกู้คืนน้ำหนัก ตัวอย่างนี้ใช้อุปกรณ์ CPU เช่นเดียวกับบททดลอง

```python
from pathlib import Path

path = Path("../results/mlp_fmnist.pt")
torch.save(model.state_dict(), path)
restored = MLP()
restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
model.eval()
restored.eval()
images, _ = next(iter(val))
with torch.inference_mode():
    print((model(images) - restored(images)).abs().max().item())
```

### 4.4 ผลการทดลอง

| คำถาม | ผลรันและวิธีอ่าน |
|---|---|
| วงรอบเรียนรู้ได้หรือยัง | MLP มี 235,146 พารามิเตอร์ ค่า loss เริ่ม 2.3066 เทียบกับค่าอ้างอิง ln(10) = 2.3026 เมื่อฝึกซ้ำบนแบตช์เดิม loss เหลือ 2.261e-05 |
| โมเดลหลักทายภาพใหม่ได้เพียงใด | accuracy ปลายรอบฝึก 89.30% และ validation 88.37% ส่วนชุด test ได้ loss 0.3637 และ accuracy 87.11% |
| เมื่อลดข้อมูลฝึกลงเกิดอะไรขึ้น | โมเดลที่ฝึกซ้ำบนชุดเล็กมี accuracy ชุดฝึก 95.10% เทียบกับ validation 81.45% แม้ประเมินด้วยน้ำหนักชุดเดียวกัน |
| คลาสใดหลุดบ่อย | คลาส Shirt ทายถูก 53.20% ของภาพจริงในแถวนั้น ส่วนภาพที่ทายผิดอย่างมั่นใจที่สุดมีคะแนน softmax ของคลาสที่เลือก 99.95% |
| โหลดคืนได้ตรงเดิมหรือไม่ | ค่าต่างสัมบูรณ์สูงสุดของ logits บนภาพทดสอบกลุ่มที่ตรวจคือ 0 และ accuracy ของโมเดลที่โหลดกลับบนชุดทดสอบเต็มคือ 87.11% |

![loss และ accuracy ของชุดฝึกและชุดตรวจสอบในแต่ละ epoch](images/results/ch04_mlp_curves.png)

![accuracy สองชุดเมื่อฝึกซ้ำหลายรอบบนชุดข้อมูลขนาดเล็ก](images/results/ch04_overfit_demo.png)

![confusion matrix ของชุดทดสอบ แถวเป็นคลาสจริง คอลัมน์เป็นคลาสที่ทาย](images/results/ch04_confusion_matrix.png)

![ภาพที่โมเดลทายผิดด้วยความมั่นใจสูง พร้อมชื่อคลาสจริงและคลาสที่ทาย](images/results/ch04_most_wrong_9.png)

### 4.5 ข้อผิดพลาดที่พบบ่อย

- **ส่งค่าหลัง softmax เข้า cross-entropy** ให้ส่ง logits โดยตรง เพราะฟังก์ชันคำนวณ log-softmax ภายใน ใช้ softmax ภายหลังเมื่อต้องการอ่านระดับความมั่นใจ
- **ค่า validation แกว่งเมื่อเปลี่ยนการจัดแบตช์** ตรวจว่าเรียก `eval()` โดยเฉพาะเมื่อมี BatchNorm และใช้ `inference_mode()` แยกต่างหากเพื่อปิดการติดตามเกรเดียนต์ เมื่อฝึกต่อให้กลับสู่ `train()`
- **อ่าน confusion matrix สลับด้าน** ถ้าต้องการทราบว่าเสื้อชนิดหนึ่งหลุดไปคลาสไหน ให้อ่านตามแถวของคลาสจริงและหารด้วยผลรวมแถวนั้น
- **โหลดไฟล์ผ่านแต่คำทายต่าง** เทียบโครงสร้าง ลำดับชื่อคลาส การแปลงภาพ และโหมดประเมิน แล้วป้อนเทนเซอร์เดียวกันให้ทั้งสองโมเดล

### 4.6 โจทย์ท้ายบท

1. เลือกช่องนอกแนวทแยงที่มีจำนวนมากใน confusion matrix ระบุคลาสจริงและคลาสที่โมเดลเลือก แล้วหาภาพตัวอย่างเพื่ออธิบายลักษณะที่คล้ายกัน
2. เลือก epoch สำหรับเก็บโมเดลโดยใช้กราฟ validation loss อธิบายเกณฑ์ที่ใช้ จากนั้นออกแบบการตรวจหลังโหลดด้วย logits บนภาพเดิมก่อนเปิดดูคะแนน test

---

## บทที่ 5 — จาก cv2.filter2D สู่ nn.Conv2d, SimpleCNN และ Feature Maps

### 5.1 แนวคิด

นึกถึงการหาขอบด้วย Sobel-x ที่พิกเซลหนึ่ง เราวางตารางน้ำหนักเล็ก ๆ ทับบริเวณรอบพิกเซล คูณความสว่างกับน้ำหนักตามตำแหน่ง แล้วรวมเป็นคำตอบหนึ่งค่า เมื่อเลื่อนตารางเดิมทั่วภาพ ผลลัพธ์คือแผนที่ที่ตอบสนองต่อการเปลี่ยนความสว่างตามแนวนอน จึงมักเห็นขอบแนวตั้งชัด ทั้ง OpenCV และชั้น convolution ของ PyTorch ใช้การเลื่อนแบบ cross-correlation คือจับคู่น้ำหนักกับตำแหน่งโดยคงทิศของตารางไว้ ถ้าจะตรวจว่าทั้งสองฝั่งทำงานตรงกัน ต้องให้ภาพต้นทาง ชนิดตัวเลข น้ำหนัก ระยะเลื่อน และวิธีเติมขอบตรงกันด้วย

จากนั้นลองปิดบังค่าสัมประสิทธิ์ของ Sobel แต่เก็บภาพขอบที่ได้ไว้เป็นเฉลย เราสามารถเริ่มจากตารางน้ำหนักสุ่ม วัด MSE ระหว่างภาพขอบที่ทายกับเฉลย แล้วใช้ Autograd ปรับน้ำหนักทุกช่อง การจำแนกภาพด้วย CNN ใช้หลักเดียวกัน เพียงเปลี่ยนเป้าหมายเป็นชื่อคลาสแล้วส่งเกรเดียนต์ย้อนจากคะแนนคลาสไปถึงตัวกรอง แต่ละตัวกรองจึงเรียนรู้ที่จะตอบสนองต่อลักษณะที่ช่วยงานจำแนก การเปิดดู **feature map** คือการเลือกภาพหนึ่งภาพแล้วดูผลตอบสนองของตัวกรองหนึ่งตัวตามตำแหน่ง ลองเทียบรอยหยักหรือเส้นใบที่ตำแหน่งเดียวกันในภาพเดิมกับบนแผนที่

ใน MLP ที่คลี่ภาพ น้ำหนักของพิกเซลซ้ายบนและขวาล่างเป็นคนละชุด ส่วน CNN ใช้น้ำหนักชุดเดียวกับทุกบริเวณ ถ้าเลื่อนขอบไปอีกตำแหน่งภายในภาพ ตัวกรองเดิมยังตรวจพบขอบแบบเดิมได้ สำหรับภาพสี ตัวกรองหนึ่งตัวมีน้ำหนักครอบคลุมทุกช่องเข้าแล้วรวมเป็นหนึ่งช่องออก จำนวนพารามิเตอร์ของชั้นจึงขึ้นกับขนาดกรอบ จำนวนช่องเข้า และจำนวนช่องออก ส่วนความสูงและความกว้างของภาพมีผลต่อจำนวนตำแหน่งที่ต้องคำนวณ

![การเชื่อมพิกเซลใน MLP เทียบกับตัวกรองที่เลื่อนผ่านบริเวณย่อยของ CNN](images/slides/diag04_mlp_vs_cnn_patch.jpg)

**SimpleCNN ในบทนี้** ซ้อนบล็อก Conv → BatchNorm → ReLU → MaxPool สองครั้ง ชั้นแรกอ่านบริเวณเล็ก ๆ ส่วนชั้นถัดไปรวมสัญญาณจากหลายตำแหน่งของชั้นก่อน MaxPool ย่อแผนที่โดยเก็บค่าสูงในแต่ละกรอบ จากนั้น adaptive average pooling ทำให้ขนาดที่ส่งเข้าชั้นจำแนกคงที่ เมื่อนำโมเดลไปใช้กับใบถั่ว ต้องปรับจำนวนช่องเข้าเป็นภาพสี จำนวนคะแนนออกให้เท่ากับชนิดใบ และเตรียมภาพขณะทำนายแบบเดียวกับตอนฝึก

![แผนภาพการเลื่อนเคอร์เนล Conv2d 3×3 พร้อม Padding และการย่อขนาดด้วย MaxPool2d 2×2](images/slides/diag09_conv_stride_pool.jpg)

### 5.2 ฟังก์ชันและคลาสสำคัญ

| เครื่องมือ | บทบาท |
|---|---|
| `cv2.filter2D`, `F.conv2d` | รับเคอร์เนลที่ระบุเอง จึงเหมาะกับการตรวจผลทีละพิกเซล |
| `nn.Conv2d` | เก็บน้ำหนักรูปช่องออก × ช่องเข้า × สูง × กว้าง และเรียนค่าน้ำหนักผ่าน optimizer ได้ |
| `nn.BatchNorm2d`, `nn.ReLU` | ปรับสเกลรายช่อง แล้วเก็บสัญญาณด้านบวกให้ผ่านไปยังบล็อกถัดไป |
| `nn.MaxPool2d`, `nn.AdaptiveAvgPool2d` | แบบแรกเลือกค่าสูงสุดจากกรอบย่อย แบบหลังเฉลี่ยเป็นจำนวนตำแหน่งปลายทางที่กำหนด |
| `nn.Flatten`, `nn.Linear` | รวมช่องและตำแหน่งของแผนที่ต่อภาพเป็นเวกเตอร์ แล้วคำนวณคะแนนดิบรายคลาส |

### 5.3 โค้ดตัวอย่าง

เริ่มจาก `gray` ซึ่งเป็นอาร์เรย์ NumPy ภาพขาวดำที่ปรับสเกลแล้วในเซลล์แรกที่อ่านภาพ ตัวอย่างนี้ใส่ Sobel ลงในชั้นที่เรียนได้โดยปิดไบแอสก่อน เพื่อเทียบกับการกรองแบบคงที่ใน OpenCV

```python
import cv2
import torch
from torch import nn

image = torch.from_numpy(gray).to(torch.float64)
sobel = image.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
expected = cv2.filter2D(image.numpy(), -1, sobel.numpy(), borderType=cv2.BORDER_CONSTANT)
layer = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False).double()
with torch.no_grad():
    layer.weight.copy_(sobel[None, None])
    actual = layer(image[None, None])[0, 0]
print((actual - torch.from_numpy(expected)).abs().max().item())
```

หลังฝึกโมเดลใบถั่วในโน้ตบุ๊ก ให้ส่งภาพเดิมเข้าชั้นแรกโดยตรงเพื่อดูค่าก่อนปรับสเกลและตัดค่าลบ แต่ละช่องเป็นผลจากตัวกรองคนละตัว

```python
beans_cnn.eval()
leaf = beans["test"][0]["image"].convert("RGB")
with torch.inference_mode():
    maps = beans_cnn.conv1(leaf_tensor(leaf).unsqueeze(0).to(device))
plt.imshow(maps[0, 0].cpu(), cmap="gray")
plt.axis("off")
plt.show()
```

### 5.4 ผลการทดลอง

| การทดลอง | ผลและความหมาย |
|---|---|
| เคอร์เนลคงที่และเคอร์เนลที่เรียนเอง | เมื่อใช้ Sobel เดียวกัน ผลต่างสัมบูรณ์สูงสุดระหว่างภาพจาก OpenCV กับ PyTorch คือ 0 ส่วนเคอร์เนลที่เรียนจากภาพขอบเฉลยมีน้ำหนักคลาดจาก Sobel มากที่สุด 5.734e-05 |
| ช่องกับตำแหน่ง | ชั้นรับ RGB ให้ช่องออก 16 ช่องด้วยกรอบ 3×3 มี 448 พารามิเตอร์รวมไบแอส รูปทรงหลัง MaxPool ในตัวอย่างคือ `[1, 16, 16, 16]` ตามลำดับ NCHW |
| เสื้อผ้าบนชุดทดสอบเดียวกัน | MLP ของบทที่ 4 ได้ 87.11% ด้วย 235,146 พารามิเตอร์ ส่วน SimpleCNN ได้ 90.30% ด้วย 38,378 พารามิเตอร์ ทั้งคู่ใช้ชุดแบ่งเดียวกัน แต่จำนวนรอบฝึกต่างกัน จึงควรอ่านเป็นผลของสองการฝึกนี้ |
| ภาพใบถั่ว | SimpleCNN ที่ฝึกกับภาพสีมี accuracy ชุดฝึก 81.53% และชุดทดสอบ 77.34% ใช้ชุดทดสอบประเมินการทายใบที่โมเดลไม่เคยฝึก |

![ภาพขอบ Sobel-x เมื่อกำหนดเคอร์เนลและขอบภาพตรงกันทั้งสองไลบรารี](images/results/ch05_conv2d_vs_opencv.png)

![ค่าน้ำหนัก Sobel เป้าหมายและน้ำหนักที่เรียน วาดด้วยช่วงสีเดียวกัน](images/results/ch05_learned_sobel.png)

![accuracy บนชุดทดสอบเสื้อผ้าของ MLP และ CNN](images/results/ch05_mlp_vs_cnn.png)

![accuracy ของ CNN บนชุดฝึกและชุดทดสอบใบถั่ว](images/results/ch05_beans_cnn.png)

![ภาพใบถั่วต้นฉบับและแผนที่จากตัวกรองชุดแรกก่อนผ่าน ReLU](images/results/ch05_feature_maps.png)

### 5.5 ข้อผิดพลาดที่พบบ่อย

- **ภาพขอบตรงกลางตรงกันแต่ขอบนอกต่าง** ตรวจ border mode ของ OpenCV ให้ตรงกับ zero padding ของ PyTorch และเก็บผลเป็นทศนิยมเพื่อรักษาค่าติดลบของ Sobel
- **จำนวนช่องไม่ตรงเมื่อทำนายภาพ OpenCV** แปลง BGR → RGB ย่อภาพและปรับสเกลตามที่ฝึก ตรวจ CHW ก่อนเพิ่มแกนแบตช์เป็น NCHW
- **ตีความบริเวณสว่างว่าเป็นตำแหน่งโรค** แผนที่แสดงการตอบสนองต่อตัวกรองนั้น บทนี้ใช้ชื่อโรคกำกับทั้งภาพ การชี้ตำแหน่งโรคต้องมีหลักฐานด้านตำแหน่งเพิ่ม และภาพแต่ละช่องในกราฟปรับช่วงสีแยกกัน

### 5.6 โจทย์ท้ายบท

1. เปลี่ยนการเติมขอบเฉพาะด้าน OpenCV วาดค่าสัมบูรณ์ของภาพผลต่าง แล้วระบุว่าพิกเซลที่ต่างอยู่ที่ใดและเกี่ยวข้องกับขนาดเคอร์เนลอย่างไร
2. เปิดแผนที่ของใบถั่วเดิมก่อนและหลัง ReLU โดยกำหนดสเกลสีเดียวกัน เลือกตัวกรองหนึ่งตัว ชี้ตำแหน่งบนใบที่ตอบสนองสูง และอธิบายว่าเกิดอะไรขึ้นกับตำแหน่งที่เคยติดลบ

---

## การบ้าน — จากเส้นตรงถึงภาพใบถั่ว

เริ่มจาก [โน้ตบุ๊กการบ้าน](notebooks/06_homework.ipynb) ก่อนเติมแต่ละช่องให้เขียนสั้น ๆ ว่าคาดว่าจะเห็นอะไร ใช้เซลล์ตรวจท้ายข้อเทียบคำทำนายกับสิ่งที่เกิดขึ้น เมื่อทำครบแล้วจึงเปิด [โน้ตบุ๊กเฉลย](notebooks/06_homework_solution.ipynb) เพื่อเทียบวิธีคำนวณ ตารางด้านล่างใช้ผลของรันเฉลยเป็นจุดอ้างอิง

### ข้อ 1 · ฟิตเส้นตรงด้วยเกรเดียนต์

**แนวคิด** ข้อมูลที่มีสัญญาณรบกวนทำให้เส้นที่พอดีกับกลุ่มจุดอาจไม่ผ่านทุกจุด เราวัดความพอดีด้วย MSE และใช้เครื่องหมายของอนุพันธ์เลือกทิศทางแก้ความชันกับจุดตัดแกนแยกกัน

**ลงมือและตรวจ** ใช้จุดตัวอย่าง 20 จุดจาก $y=3x+2+\text{noise}$ เริ่มน้ำหนักและไบแอสที่ศูนย์ เปิดการหาอนุพันธ์ แล้วฝึกด้วย SGD ตามเซลล์ที่ให้ คำนวณ MSE อีกครั้งหลังอัปเดตรอบสุดท้าย ตรวจว่าความชันและจุดตัดแกนต่างจากค่าที่ใช้สร้างข้อมูลไม่เกิน 0.3 ต่อค่า และ MSE ต่ำกว่าการทายศูนย์ทุกจุด

### ข้อ 2 · วินิจฉัยเกรเดียนต์จางและเกรเดียนต์ระเบิด

**แนวคิด** เกรเดียนต์จางตรวจจากชั้นต้นที่แทบไม่ได้รับสัญญาณ ส่วนเกรเดียนต์ระเบิดตรวจจากการปรับน้ำหนักที่ทำให้ loss เพิ่มจนคำนวณต่อไม่ได้ สองอาการนี้ต้องใช้หลักฐานคนละแบบ

- **ก. เกรเดียนต์จาง** ย้อนกลับหนึ่งครั้งแล้ววัด norm ของเกรเดียนต์น้ำหนักชั้นแรก เปรียบเทียบ sigmoid + Xavier กับ ReLU + Kaiming บนอินพุตเดิมตาม seed ที่กำหนด ตรวจว่าค่าก่อนแก้มากกว่าศูนย์ ค่าหลังแก้มีค่าจำกัด และอัตราส่วนหลังต่อก่อนอย่างน้อย 1,000 เท่า
- **ข. เกรเดียนต์ระเบิด** ฝึกสองรอบจากจุดเริ่มเดิม รอบแรกสังเกต NaN รอบถัดมาจำกัด norm หลังย้อนกลับและก่อนปรับน้ำหนัก ตรวจว่าฝึกครบ 50 ขั้น โดย loss มีค่าจำกัดทุกขั้น และบันทึก loss ของขั้นสุดท้าย

### ข้อ 3 · จำแนกภาพใบถั่วด้วย CNN

**แนวคิด** โมเดลต้องเรียนลักษณะของใบจากภาพฝึก แล้วทายชื่อคลาสบนใบที่กันไว้ การเทียบจำนวนภาพที่ทายถูกกับจำนวนภาพทดสอบทั้งหมดจึงตอบได้ว่าโมเดลนำสิ่งที่เรียนไปใช้กับภาพใหม่ได้เพียงใด

**ลงมือและตรวจ** อ่านคอลัมน์ `labels` ของ beans แปลงภาพเป็น RGB ขนาด 64×64 และสุ่มลำดับเฉพาะชุดฝึก ประกอบบล็อก convolution สามชั้นตามสมุดการบ้าน ใช้ adaptive average pooling แล้วจำแนกเป็นสามคลาส ฝึกแปด epoch และบันทึก loss เฉลี่ยต่อภาพทุกรอบ ตอนทดสอบให้เปลี่ยนเป็นโหมดประเมินแล้วนับคำทายถูกจากคะแนนดิบ เกณฑ์ในสมุดกำหนดให้ test accuracy มากกว่า 60% และจำนวนพารามิเตอร์มากกว่าศูนย์

| ข้อ | ผลจากรันเฉลย | จุดที่ใช้เทียบกับงานของตน |
|---|---|---|
| เส้นตรง | ความชัน 3.0554 จุดตัดแกน 2.0002 และ MSE 0.00747 | วาดเส้นบนจุดเดิมแล้วตรวจว่า MSE คำนวณด้วยน้ำหนักหลังฝึก |
| เกรเดียนต์ | norm ชั้นแรกก่อนแก้ 5.878e-09 หลังแก้ 3.879e-01 และ loss ขั้นสุดท้ายของรอบที่ใช้ clipping 1.6227 | ตรวจอัตราส่วนของ norm สำหรับข้อ ก และความต่อเนื่องของค่า loss สำหรับข้อ ข |
| ใบถั่ว | test accuracy 77.34% และพารามิเตอร์ 26,883 ตัว | ตรวจบัญชีจำนวนตัวอย่างที่ใช้หารและขนาดของชั้นจำแนก |

![ซ้ายเป็นเส้นที่ฟิตกับจุด กลางเป็น norm ชั้นแรกบนแกนลอการิทึม ขวาเป็น loss ชุดฝึกใบถั่วพร้อมคะแนนทดสอบ](images/results/hw_summary.png)

---

## สรุป Week 03 · เลือกเครื่องมือตามโจทย์

| เมื่อเจอโจทย์นี้ | เลือกเครื่องมือ | หลักฐานที่ควรเปิดดู |
|---|---|---|
| ต้องการหาขอบตามกฎที่กำหนดได้ | Sobel กับ `cv2.filter2D` | ดูภาพขอบและทิศทางการเปลี่ยนความสว่าง ตรวจการเติมขอบถ้าผลต่างอยู่ริมภาพ |
| ต้องการเรียนค่าสัมประสิทธิ์จากตัวอย่างคำตอบ | MSE, Autograd และ SGD | เทียบอนุพันธ์กับโจทย์ที่คำนวณมือได้ แล้วติดตาม loss หลังอัปเดต |
| ต้องการแยกคลาสจากเวกเตอร์ที่ใช้เส้นตรงแบ่งไม่ได้ | MLP ที่มี activation | วาดขอบเขตการตัดสินใจและตรวจว่าป้ายจริงตกอยู่ด้านใด |
| เพิ่มชั้นแล้ว training loss สูงขึ้น | วัด norm รายชั้น ทดลอง ReLU + Kaiming หรือ residual block | เทียบโมเดลที่ใช้ข้อมูลและจำนวนก้าวเท่ากัน ใช้ clipping เมื่อพบเกรเดียนต์ใหญ่จนการฝึกไม่เสถียร |
| ต้องการนำภาพที่มีป้ายกำกับมาฝึก | Dataset Card, Dataset และ DataLoader | เปิดภาพหนึ่งแถวพร้อมชื่อคลาส ตรวจแกน ชนิด และช่วงค่าของแบตช์แรก |
| ต้องการรู้ว่าโมเดลเสื้อผ้าพลาดแบบใด | validation loss, confusion matrix และภาพที่ทายผิด | อ่านแถวของคลาสจริง แล้วเปิดภาพที่หลุดไปคลาสเดียวกันเพื่อหาเหตุร่วม |
| ต้องการเรียนลวดลายเฉพาะตำแหน่งในภาพ | CNN และ feature maps | เทียบผลบนชุดทดสอบเดิมพร้อมจำนวนพารามิเตอร์ แล้วตรวจตำแหน่งตอบสนองในแต่ละช่อง |
| ต้องการนำโมเดลที่ฝึกแล้วกลับมาทำนาย | `state_dict`, `eval()` และ `inference_mode()` | ใช้การเตรียมภาพเดิม เทียบ logits ก่อนและหลังโหลดบนเทนเซอร์เดียวกัน |

### สู่ Week 04 · Deep CNN Architectures & Transfer Learning

ในบทที่ 2 เราเห็นว่าทางลัดช่วยให้บล็อกลึกเรียนส่วนแก้ไขจากอินพุต ส่วนบทที่ 5 แสดงให้เห็นว่าตัวกรองชั้นต้นตอบสนองต่างกันแม้รับภาพใบเดียวกัน Week 04 จะนำสองแนวคิดนี้มารวมกันในโครงข่ายภาพลึก เช่น ResNet ซึ่งใช้ residual blocks หลายช่วงสร้างคุณลักษณะให้ชั้นจำแนก

สำหรับโจทย์ใบถั่ว ลองเก็บผลของ SimpleCNN ที่ฝึกจากน้ำหนักสุ่มเป็นค่าอ้างอิง การทดลอง transfer learning เริ่มจากโครงข่ายที่เรียนตัวกรองจากภาพชุดใหญ่มาแล้ว เปลี่ยนชั้นจำแนกให้ตรงกับคลาสใบถั่ว และเตรียมภาพตามที่น้ำหนักชุดนั้นต้องการ ขั้นแรกตรึงน้ำหนักส่วนสกัดคุณลักษณะแล้วฝึกเฉพาะชั้นจำแนก จากนั้นทดลองปลดตรึงบล็อกท้ายด้วย learning rate ที่เล็กลง ใช้ชุดแบ่งเดิมและเลือกวิธีฝึกจาก validation ก่อนวัดบน test แล้วอ่าน confusion matrix ว่าคลาสใดได้ประโยชน์จากการถ่ายโอนความรู้
