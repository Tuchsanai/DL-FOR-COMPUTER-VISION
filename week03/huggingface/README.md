# Hugging Face Hub สำหรับนักศึกษา

เมื่อให้โมเดลสองตัวดูภาพทัชมาฮาลภาพเดียวกัน ตัวหนึ่งตอบว่า `mosque` อีกตัวตอบว่า `a famous building` เราจะเริ่มจากการอ่านหน้าคลังบน Hugging Face Hub ว่าแต่ละโมเดลฝึกมาเพื่อตอบคำถามแบบใด แล้วใช้โน้ตบุ๊กตามดูว่าคำตอบทั้งสองมาจากไหน

| ไฟล์ | ใช้ทำอะไร |
|---|---|
| [โน้ตบุ๊ก hf_playground.ipynb](hf_playground.ipynb) | เปิดใน Jupyter เพื่อรันเซลล์ตามลำดับ |
| [ตัวเลขผลรัน](../results/hf_playground.json) | ตรวจคำตอบและผลวัดบน RTX 5090 ของรอบที่ใช้ในบทเรียน |
| [สไลด์ Hugging Face Hub](../week03_Part3_HuggingFace_Slides.html) | ดูภาพหน้าคลังและเทียบคำตอบกับผลที่บันทึกไว้ |
| [สไลด์บทที่ 1–2](../week03_Part1_Gradients_Networks_Slides.html) | ทบทวน Dataset และ DataLoader ในบทที่ 1 และการจำแนกประเภทในบทที่ 2 |

## 1. Hugging Face คืออะไร

Hugging Face Hub เป็นเว็บไซต์ที่ผู้พัฒนานำผลงานมาเผยแพร่เป็น **คลัง** (repository) แต่ละคลังมีหน้าคำอธิบายและไฟล์ที่นำไปใช้ต่อได้ ในบทนี้เราจะใช้คลังสามประเภท ถ้าต้องการเครื่องมือที่ดูภาพแล้วทายชื่อวัตถุ ให้เลือก **Models** เพื่อหาโมเดลที่ฝึกมาแล้ว ถ้าต้องการภาพพร้อมเฉลยสำหรับฝึกหรือประเมินโมเดล ให้เลือก **Datasets** ส่วน **Spaces** เป็นที่เผยแพร่แอปสาธิตที่เปิดทดลองได้ในเบราว์เซอร์ [หน้าแรกของ Hugging Face Hub](https://huggingface.co/)

เมื่อเลือกคลังได้แล้ว เราใช้ชื่อคลังเดียวกันใน Python ได้ ไลบรารี `transformers` โหลดโมเดลและเครื่องมือเตรียมอินพุตมาใช้ทำนาย `datasets` โหลดชุดข้อมูลให้เลือกอ่านเป็นรายตัวอย่าง และ `huggingface_hub` ใช้ติดต่อ Hub โดยตรง เช่น ค้นรายชื่อโมเดล อ่านข้อมูลคลัง หรือดาวน์โหลดไฟล์เสียงเพียงไฟล์เดียว

![Models เก็บโมเดลที่ฝึกแล้ว Datasets เก็บตัวอย่างข้อมูล และ Spaces เปิดให้ทดลองแอปผ่านเว็บ](../images/slides/hf_g01_hub_map.jpg)

## 2. เดินดูหน้าเว็บ

เริ่มที่แถบด้านบนของหน้าแรก หากทราบชื่อคลังแล้วให้พิมพ์ในช่องค้นหา หากมีเพียงโจทย์ว่าอยากทำอะไร ให้เลือก **Models**, **Datasets** หรือ **Spaces** ตามสิ่งที่จะนำไปใช้ แถบเดียวกันนี้อยู่เหนือหน้าคลัง จึงย้อนกลับไปค้นของประเภทอื่นได้

![แถบด้านบนของหน้าแรกมีช่องค้นหาและทางเข้า Models, Datasets และ Spaces](../images/hf/hub_02_home.png)

### จากโจทย์ไปถึง Model Card

สมมุติว่าต้องการชื่อวัตถุหนึ่งชื่อสำหรับภาพทั้งภาพ เปิด **Models** แล้วเลือกตัวกรอง **Tasks** ทางซ้ายเป็น **Image Classification** จากนั้นตั้ง **Sort** เป็น **Most downloads** รายการทางขวาจะเหลือโมเดลสำหรับงานที่เลือกโดยเรียงตามยอดดาวน์โหลด ลองเปิด `google/vit-base-patch16-224` ซึ่งเราจะใช้กับภาพทัชมาฮาล เมื่อถึงส่วน A2 ของโน้ตบุ๊ก จะเห็นว่า `HfApi` ค้นแบบเดียวกันโดยกรองด้วย `pipeline_tag` และเรียงด้วย `sort="downloads"` [หน้า Models สำหรับงานจำแนกภาพ เรียงตามยอดดาวน์โหลด](https://huggingface.co/models?pipeline_tag=image-classification&sort=downloads)

![หน้า Models เมื่อเลือก Image Classification ในตัวกรอง Tasks ทางซ้าย รายการโมเดลอยู่ทางขวา](../images/hf/hub_03_models_task_filter.jpg)

ถ้ายังเลือกชื่อ task ไม่ถูก ให้เปิดหน้า **Tasks** ก่อน หน้านี้อธิบายอินพุตและคำตอบของแต่ละงาน เช่น image classification รับภาพแล้วให้ป้ายกำกับของภาพ ส่วน object detection เหมาะกับคำถามว่าแต่ละวัตถุในภาพคืออะไรและอยู่ตรงไหน เมื่อรู้ชื่อ task แล้วจึงกลับไปใช้ตัวกรองในหน้า Models [หน้าคำอธิบาย Tasks](https://huggingface.co/tasks)

![กลุ่ม Computer Vision ในหน้า Tasks มี Image Classification สำหรับทั้งภาพ และ Object Detection สำหรับวัตถุแต่ละชิ้น](../images/hf/hub_06_tasks.jpg)

**Model Card** คือหน้าที่ผู้เผยแพร่อธิบายว่าโมเดลฝึกมาอย่างไร ใช้ทำอะไรได้ และมีข้อจำกัดอะไร ลองอ่านการ์ดของ `openai/whisper-small` จากชื่อคลังลงมา [Model Card ของ Whisper Small](https://huggingface.co/openai/whisper-small)

- ป้าย **Automatic Speech Recognition** บอกว่าโมเดลรับเสียงพูดแล้วคืนข้อความ ป้าย **Transformers** บอกไลบรารีที่เรียกใช้ได้ ส่วน **License** ระบุ `apache-2.0` ให้เปิดอ่านเงื่อนไขเมื่อต้องการนำผลงานไปใช้ต่อ
- แท็บ **Files and versions** ให้ตรวจไฟล์น้ำหนักและไฟล์ตั้งค่าที่จะดาวน์โหลด ส่วนปุ่ม **Use this model** เปิดตัวอย่างวิธีเรียกโมเดล ให้สังเกตชื่อคลังในตัวอย่างเพราะเป็นชื่อที่จะนำไปใส่ในโน้ตบุ๊ก
- **Downloads last month** บอกยอดดาวน์โหลดในเดือนที่ผ่านมา เมื่อต้องการตัดสินว่าโมเดลเหมาะกับข้อมูลของเราหรือไม่ ให้อ่านหัวข้องานและข้อจำกัดในการ์ดด้วย ส่วน **Model size** บอกจำนวนพารามิเตอร์ ซึ่งเราจะใช้ร่วมกับชนิดตัวเลขเพื่อประมาณหน่วยความจำ

![Model Card ของ Whisper Small แสดงป้ายงาน ไลบรารี ใบอนุญาต แท็บไฟล์ ปุ่มเรียกใช้ ยอดดาวน์โหลด และขนาดโมเดล](../images/hf/hub_04_model_card_whisper.jpg)

### อ่านชุดข้อมูลและลองแอปสาธิต

เปิด **Datasets** แล้วค้นคำว่า `beans` หรือเลือกตัวกรอง **Image Classification** เพื่อสำรวจชุดข้อมูลสำหรับงานเดียวกัน เมื่อพบ `AI-Lab-Makerere/beans` ให้เปิด **Dataset Card** เพื่ออ่านว่าภาพมาจากไหน ป้ายกำกับหมายถึงอะไร และมีเงื่อนไขการใช้อย่างไร ชุดนี้เก็บภาพใบถั่วที่เป็นโรคและใบที่แข็งแรง [หน้าค้นชุดข้อมูล](https://huggingface.co/datasets) · [Dataset Card ของ beans](https://huggingface.co/datasets/AI-Lab-Makerere/beans)

![แท็บ Tasks และตัวกรอง Image Classification ที่เลือกบนหน้า Datasets](../images/hf/hf_01_datasets_browse.png)

![ช่อง Filter by name เหนือรายชื่อชุดข้อมูล](../images/hf/hf_01_datasets_search.png)

![หน้าคลัง beans มีแท็บ Dataset card และแสดงคอลัมน์ของชุดข้อมูล](../images/hf/hf_02_beans_card.png)

**Dataset Viewer** ให้ตรวจตัวอย่างจริงก่อนดาวน์โหลด ลองเลือกส่วนแบ่งข้อมูล (split) เป็น `train` แล้วอ่านตารางตามแนวนอน คอลัมน์ `image` แสดงภาพใบถั่ว ส่วน `labels` ในแถวเดียวกันบอกคลาสของใบนั้น เก็บชื่อคอลัมน์ไว้เทียบกับแถวที่ Python อ่านได้ในหัวข้อ 5

![คู่ภาพใบถั่วกับป้าย angular_leaf_spot ในแถวตัวอย่างของ Dataset Viewer](../images/hf/hf_02b_beans_viewer.png)

ถ้าอยากทราบว่าโมเดลตอบอย่างไรเมื่อเปลี่ยนอินพุต ให้เปิด **Spaces** เลือกแอปสาธิตของงานที่สนใจ แล้วลองส่งภาพ เสียง หรือข้อความตามที่แอปรองรับ การทดลองรอบนี้ทำได้ในเบราว์เซอร์โดยไม่ต้องเขียนโค้ด [หน้าค้นหา Spaces](https://huggingface.co/spaces)

![หน้า Spaces สำหรับค้นหาและเปิดแอปสาธิต](../images/hf/hub_05_spaces.jpg)

| อยากได้อะไร | ไปที่หน้าไหน | ดูอะไร |
|---|---|---|
| รู้ว่างานที่มีอินพุตและคำตอบแบบนี้เรียกว่าอะไร | Tasks | คำอธิบายงานและตัวอย่างอินพุตกับเอาต์พุต |
| โมเดลสำหรับนำไปทำนาย | Models → Model Card | ตัวกรอง Tasks ชื่อคลัง ไลบรารี สิทธิ์การใช้ และ Model size |
| ตัวอย่างพร้อมป้ายกำกับ | Datasets → Dataset Card และ Dataset Viewer | ที่มา ใบอนุญาต ชื่อ split และภาพกับป้ายกำกับในแถวเดียวกัน |
| ทดลองกับอินพุตของตัวเองผ่านเว็บ | Spaces | งานที่แอปรองรับและคำตอบที่แอปแสดง |

## 3. สมัครสมาชิก

โมเดลและชุดข้อมูลสาธารณะที่เปิดให้เข้าถึงได้ทั่วไปดาวน์โหลดได้โดยไม่ต้องมีบัญชี รวมถึงตัวอย่างในโน้ตบุ๊กนี้ด้วย บัญชีจำเป็นเมื่อจะขอใช้คลังที่จำกัดสิทธิ์ (gated) สร้าง access token (รหัสที่โปรแกรมใช้ยืนยันตัวตน) หรืออัปโหลดงานของตนเอง สำหรับคลัง gated ให้เข้าสู่ระบบที่หน้าคลังและทำตามเงื่อนไขของผู้เผยแพร่ บัญชีต้องได้รับสิทธิ์ก่อนที่โปรแกรมจะอ่านไฟล์ในนามของเราได้

1. เปิดหน้าสมัคร กรอกอีเมลในช่อง **Email Address** และตั้งรหัสผ่านในช่อง **Password** แล้วกด **Next** ผู้ที่มีบัญชีอยู่แล้วเลือก **Log in** ได้จากหน้าเดียวกัน [หน้าสมัครสมาชิก](https://huggingface.co/join)
2. ตั้งชื่อผู้ใช้และกรอกข้อมูลโปรไฟล์ตามที่หน้าสมัครแสดง
3. เปิดอีเมลที่ Hugging Face ส่งมา แล้วกดลิงก์ยืนยันอีเมลเพื่อใช้บัญชีนั้นต่อ

![หน้าสมัครจริงแสดงช่อง Email Address, Password ปุ่ม Next และลิงก์ Log in](../images/hf/hub_01_join.jpg)

ภาพรวมด้านล่างเชื่อมขั้นตอนสมัครกับการสร้าง access token หน้าตาเว็บอาจเปลี่ยนตามเวลา หากตำแหน่งเมนูต่างจากภาพ ให้ดูคำอธิบายปัจจุบันของ Hub [เอกสารทางการของ Hugging Face Hub](https://huggingface.co/docs/hub)

![ลำดับจากสมัครบัญชีและยืนยันอีเมลไปถึงสร้างและเก็บ access token](../images/slides/hf_g02_signup_to_token.jpg)

## 4. สร้างและเก็บ Access Token

การเข้าสู่ระบบทางเว็บทำให้ Hub รู้ว่าผู้ที่กำลังเปิดหน้าคลังเป็นใคร เมื่อโน้ตบุ๊กเป็นผู้ดาวน์โหลดไฟล์ **access token** ทำหน้าที่ยืนยันบัญชีของเรากับ Hub และกำหนดว่าโปรแกรมทำอะไรได้บ้างภายในสิทธิ์ของบัญชีนั้น [คู่มือ User Access Tokens](https://huggingface.co/docs/hub/security-tokens)

![หน้าเอกสาร User access tokens ของ Hugging Face](../images/hf/hf_06_security_tokens_docs.png)

หลังเข้าสู่ระบบ เปิด **Settings → Access Tokens → Create new token** ตั้งชื่อให้จำได้ว่าใช้กับงานใด แล้วเลือกสิทธิ์ตามสิ่งที่โปรแกรมต้องทำ [หน้าจัดการ Access Tokens](https://huggingface.co/settings/tokens)

- **Read** เหมาะเมื่อโปรแกรมต้องอ่านหรือดาวน์โหลดจากคลังที่บัญชีมีสิทธิ์เข้าถึง
- **Fine-grained** เลือกทั้งคลังและการกระทำที่อนุญาตได้ ถ้าโน้ตบุ๊กต้องอ่านเพียงคลังเดียว ให้จำกัดสิทธิ์อ่านเฉพาะคลังที่ต้องใช้ตามแนวทางในบทที่ 3
- **Write** ใช้เมื่อต้องอัปโหลดหรือแก้ไขไฟล์ในคลังที่บัญชีเขียนได้ งานดาวน์โหลดในบทนี้ใช้เพียงสิทธิ์อ่าน

![เอกสารอธิบายขอบเขตของ Fine-grained, Read และ Write](../images/hf/hf_07_fine_grained_tokens.png)

*ภาพจำลอง* ด้านล่างใช้ฝึกอ่านแบบฟอร์ม ก่อนสร้างให้ตรวจชนิดและชื่อของ access token รวมถึงสิทธิ์อ่านที่ให้กับโปรแกรม บนหน้าเว็บจริงมีช่องเลือกคลังเพิ่มเมื่อใช้ชนิด Fine-grained

![ภาพจำลองแบบฟอร์มตั้งชื่อ access token และเลือกสิทธิ์ Fine-grained](../images/hf/mock01_token_form.png)

ขั้น 1 ให้ใส่ `.env` ใน `.gitignore` ก่อนเสมอ จากนั้น **เลือกเพียงหนึ่งวิธี** เพื่อนำ access token เข้าไปในตัวแปรแวดล้อม `HF_TOKEN` บนเครื่องส่วนตัว

- **ทางเลือกในขั้น 2** เก็บค่าในไฟล์ `.env` จำกัดสิทธิ์อ่านไว้กับเจ้าของ แล้วโหลดค่าจากไฟล์เข้าสู่ตัวแปรแวดล้อม
- **ทางเลือกในขั้น 3** ในเทอร์มินัล Bash ใช้ `read -rsp 'HF_TOKEN: ' HF_TOKEN` ป้อนค่าแบบซ่อน กด Enter แล้วรัน `export HF_TOKEN` ในเทอร์มินัลเดิม วิธีนี้ไม่ต้องสร้างไฟล์ `.env` (บทที่ 3 หัวข้อ 3.3 ของบทเรียนฉบับเต็ม)

เปิด Jupyter จากเทอร์มินัลเดียวกันทั้งสองวิธี เคอร์เนลจึงอ่าน `HF_TOKEN` จากตัวแปรแวดล้อมได้โดยไม่ต้องเขียนหรือแสดงค่าจริงในเซลล์ ห้ามให้ค่าติดไปกับผลลัพธ์หรือภาพหน้าจอที่ส่งต่อ

![แผนภาพการเก็บ access token ขั้น 1 ใส่ .env ใน .gitignore ก่อนเสมอ แล้วเลือกขั้น 2 เก็บใน .env หรือขั้น 3 ป้อนแบบซ่อน โน้ตบุ๊กอ่านตัวแปรแวดล้อมโดยไม่แสดงค่าในเซลล์](../images/slides/hf_g04_keep_token_secret.jpg)

*เริ่มที่ .gitignore ทางซ้าย แล้วเลือกทางบนเพื่อเก็บในไฟล์ หรือทางล่างเพื่อป้อนแบบซ่อน ลูกศรทั้งสองมาบรรจบที่โน้ตบุ๊กซึ่งอ่านค่าจากตัวแปรแวดล้อม*

### A1 · ตรวจตัวแปรแวดล้อม

เปิดโน้ตบุ๊กใน Jupyter จาก `week03/huggingface/` เลือกเคอร์เนล Python ที่มี PyTorch, Transformers, Datasets, huggingface_hub, Pillow, NumPy, Matplotlib และ librosa แล้วรันจากบนลงล่างด้วย **Shift+Enter** เซลล์เตรียมเครื่องมือนำเข้า `os` และเลือก `device` เป็น `cuda` เมื่อ PyTorch พบ GPU ที่รองรับ CUDA หรือ `cpu` ในกรณีอื่น รอบที่บันทึกไว้ใช้ `cuda`

```python
has_token = bool(os.environ.get("HF_TOKEN"))
print("พบ HF_TOKEN ในตัวแปรแวดล้อม:", has_token)
```

ผล `True` บอกเพียงว่า `HF_TOKEN` มีค่า ในผลรันเดียวกันส่วน B ยังเตือนว่าส่งคำขอแบบไม่ยืนยันตัวตน การตรวจใน A1 จึงยืนยันไม่ได้ว่าไลบรารีใช้ access token สำเร็จ ตัวอย่างนี้ดาวน์โหลดได้ตามปกติเพราะใช้คลังสาธารณะ แม้ได้ `False` ก็ทำต่อได้

### A2 · ค้นโมเดลเหมือนหน้า Models

`HfApi` ค้นทีละประเภทงานด้วย `pipeline_tag` และเรียงตามยอดดาวน์โหลดด้วย `sort="downloads"` เช่นเดียวกับตัวกรองบนเว็บ

```python
from huggingface_hub import HfApi
api = HfApi()

for task in ["image-classification", "object-detection", "automatic-speech-recognition"]:
    print(f"\nTask: {task}")
    for m in api.list_models(pipeline_tag=task, sort="downloads", limit=3):
        print(f"   {m.id:45s} ดาวน์โหลด {m.downloads:>12,}")
```

ตารางแสดงสามรายการแรกของงานจำแนกภาพในผลที่บันทึกไว้ ยอดดาวน์โหลดบนเว็บเปลี่ยนได้เมื่อค้นอีกครั้ง

| โมเดลในผลค้นหา A2 | ยอดดาวน์โหลด |
|---|---:|
| `google/vit-base-patch16-224` | 12,685,157 |
| `timm/mobilenetv3_small_100.lamb_in1k` | 2,892,794 |
| `timm/tf_efficientnetv2_s.in21k_ft_in1k` | 2,603,150 |

## 5. โหลด Dataset

ชุดข้อมูล beans ที่เปิดดูบนเว็บกลับมาใช้ใน Python ได้ด้วย `load_dataset` เมื่อเรียกด้วยชื่อคลังโดยไม่เลือก split ล่วงหน้า จะได้ `DatasetDict` ที่แยกตัวอย่างตามหน้าที่ของข้อมูล เราใช้ `train` เพื่อฝึก ใช้ `validation` เพื่อตรวจผลระหว่างพัฒนา และเก็บ `test` ไว้วัดผลหลังเลือกโมเดลแล้ว

เมื่อเลือก split แล้วจึงเลือกแถว `beans["train"][0]` คือแถวแรกของชุดฝึก ผลเป็น `dict` ที่มีชื่อคอลัมน์เดียวกับใน Viewer ได้แก่ `image_file_path` สำหรับพาธของภาพ `image` สำหรับภาพที่เปิดอ่านได้ และ `labels` สำหรับเลขคลาส เซลล์ในส่วน B อ่านรายชื่อคลาสจาก `features` ของคอลัมน์ `labels` เพื่อใช้แปลงเลขนั้นเป็นชื่อ

```python
from datasets import load_dataset

beans = load_dataset("AI-Lab-Makerere/beans")
print(beans)
names = beans["train"].features["labels"].names
print("ชื่อคลาส:", names)

row = beans["train"][0]
print("หนึ่งแถว:", {k: (type(v).__name__ if k == "image" else v) for k, v in row.items()}, "| ขนาดภาพ", row["image"].size)
```

ผลรันได้ชุดฝึก **1,034 ภาพ** ชุดตรวจสอบ **133 ภาพ** และชุดทดสอบ **128 ภาพ** รายชื่อคลาสเรียงตามเลขป้ายกำกับคือ `angular_leaf_spot`, `bean_rust` และ `healthy` เมื่อลองพิมพ์ `names[row["labels"]]` จะได้ `angular_leaf_spot` สำหรับแถวแรก เซลล์ถัดไปใช้วิธีเดียวกันเขียนชื่อคลาสไว้เหนือภาพแต่ละใบ

![ตัวอย่างจากชุดฝึก beans พร้อมชื่อคลาสที่อ่านจาก metadata ของป้ายกำกับ](../images/results/hf_beans_samples.png)

ในบทที่ 1 เราใช้ **Dataset** เพื่ออ่านตัวอย่างหนึ่งตัวตามดัชนี และใช้ **DataLoader** รวมหลายตัวอย่างเป็นแบตช์ เมื่อต้องการฝึกกับ beans ให้ใช้วิธีของบทที่ 3 หัวข้อ 3.1 โดยอ่านภาพกับเลขคลาสจากแถวเดียวกัน แปลงภาพเป็นเทนเซอร์ที่มีรูปทรงเดียวกัน แล้วให้ DataLoader รวมเป็นชุดภาพพร้อมชุดป้ายกำกับที่ยังเรียงคู่กัน สุ่มลำดับเฉพาะชุดฝึก [Dataset และ DataLoader ในบทที่ 1](../week03_Part1_Gradients_Networks_Slides.html#33)

## 6. เรียกโมเดลจาก Hub ด้วย `pipeline`

ชื่อคลังมีรูปแบบ `เจ้าของ/ชื่อ` เช่น `google/vit-base-patch16-224` เมื่อส่งชื่อนี้ให้ `pipeline` คู่กับชื่อ task ไลบรารีจะโหลดไฟล์สำหรับโมเดลนั้นมาใช้บนเครื่อง ครั้งแรกต้องดาวน์โหลดไฟล์ เมื่อเรียกไฟล์รุ่นเดิมอีกครั้ง ไลบรารีอ่านจาก cache (สำเนาไฟล์ที่เก็บไว้บนเครื่อง) ได้

จากภาพหรือเสียงไปถึงคำตอบ `pipeline` ทำงานสามขั้น ขั้นแรก **เตรียมอินพุต** เช่น ย่อขนาดภาพและจัดค่าพิกเซลเป็นเทนเซอร์ ขั้นต่อมา **รันโมเดล** ด้วยน้ำหนักที่ฝึกไว้เพื่อคำนวณคะแนน ขั้นสุดท้าย **แปลงผลให้ตรงกับงาน** เช่น จับคู่คะแนนกับชื่อคลาส แปลตำแหน่งเป็นกรอบ หรือถอดลำดับที่โมเดลสร้างเป็นข้อความ

![สามขั้นของ pipeline จากเตรียมอินพุต ผ่านโมเดล ไปถึงคำตอบที่อ่านได้](../images/slides/hf_g03_pipeline_inside.jpg)

หลังรัน A และ B แล้ว ให้ทำ C1 ถึง C4 ในเคอร์เนลเดิม การส่ง `device=device` ให้ `pipeline` จะใช้ตัวเลือกอุปกรณ์จากเซลล์เตรียมเครื่องมือ

หัวข้อ C1 อ่านภาพจาก `PHOTO_DIR` ซึ่งกำหนดเป็น `../../images` คือโฟลเดอร์ `images` ที่ระดับบนสุดของรีโป ถ้าจะลองกับภาพของตัวเอง ให้วางไฟล์ในโฟลเดอร์นั้นแล้วเพิ่มชื่อไฟล์ในรายการ `photos`

### จำแนกภาพด้วย ViT

Vision Transformer (ViT) ตัวนี้ฝึกให้เลือกจากคลาสของ ImageNet จำนวน 1,000 คลาส ส่วน C1 เปิดภาพเป็น RGB แล้วส่งให้ `classifier` โดยขอผลสามอันดับแรกผ่าน `top_k=3` แต่ละรายการจึงมีทั้ง `label` ที่โมเดลเลือกและ `score` ของคลาสนั้น ลูปในเซลล์เก็บผลของแต่ละภาพไว้ใช้เทียบกัน

```python
from transformers import pipeline

photos = ["Taj_Mahal.jpg", "banana.jpg", "balloon.jpg"]
photos = [p for p in photos if os.path.exists(f"{PHOTO_DIR}/{p}")]
classifier = pipeline("image-classification", model="google/vit-base-patch16-224", device=device)

fig, axes = plt.subplots(1, len(photos), figsize=(4.3 * len(photos), 3.6), layout="constrained")
R["vit"] = {}
for ax, name in zip(np.atleast_1d(axes), photos):
    image = Image.open(f"{PHOTO_DIR}/{name}").convert("RGB")
    top = classifier(image, top_k=3)
    R["vit"][name] = [(t["label"], round(t["score"], 4)) for t in top]
    ax.imshow(image)
    ax.set_title("\n".join(f"{t['label'][:28]}  {t['score']:.2f}" for t in top), fontsize=9)
    ax.axis("off")
    print(name, "→", R["vit"][name])
```

ผลที่เซลล์ C1 พิมพ์เรียงตามคะแนนจากมากไปน้อยเป็นดังนี้

```text
Taj_Mahal.jpg → [('mosque', 0.1482), ('dome', 0.1468), ('palace', 0.0342)]
banana.jpg → [('banana', 0.9915), ('lemon', 0.0005), ('spaghetti squash', 0.0005)]
balloon.jpg → [('balloon', 0.8931), ('maraca', 0.0455), ('ping-pong ball', 0.0169)]
```

สำหรับภาพทัชมาฮาล คะแนนของ `mosque` กับ `dome` อยู่ใกล้กันมาก ส่วนภาพกล้วยได้ `banana` สูงกว่าคลาสที่ตามมาอย่างชัดเจน การอ่านชื่อคู่กับคะแนนทำให้เห็นความแตกต่างนี้

![ภาพทัชมาฮาล กล้วย และลูกโป่ง พร้อมคำทำนายสามอันดับแรกของ ViT](../images/results/hf_vit_top3.png)

### จำแนกภาพด้วยข้อความที่กำหนดเองผ่าน CLIP

CLIP เรียนรู้ความสัมพันธ์ระหว่างภาพกับข้อความ ในส่วน C2 เราให้ภาพเดิมพร้อมรายการคำตอบที่ต้องการเปรียบเทียบผ่าน `candidate_labels` แล้วโมเดลให้คะแนนว่าภาพเข้ากับข้อความใดมากที่สุด วิธีที่ผู้ใช้กำหนดคลาสขณะทำนายได้โดยไม่ต้องฝึกเพิ่มนี้เรียกว่า **zero-shot image classification** คะแนนจึงต้องอ่านคู่กับรายการข้อความที่ใช้ครั้งนั้น

```python
zero_shot = pipeline("zero-shot-image-classification", model="openai/clip-vit-base-patch32", device=device)
candidate_labels = ["a famous building", "a fruit", "a balloon", "a car", "an animal"]

R["clip"] = {}
for name in photos:
    image = Image.open(f"{PHOTO_DIR}/{name}").convert("RGB")
    scores = zero_shot(image, candidate_labels=candidate_labels)
    R["clip"][name] = [(s["label"], round(s["score"], 4)) for s in scores[:2]]
    print(f"{name:16s} →", ", ".join(f"{s['label']} {s['score']:.2f}" for s in scores[:3]))
```

สำหรับ `Taj_Mahal.jpg` ข้อความอันดับแรกคือ `a famous building` ได้ 0.9961 จึงแสดงเป็น 1.00 เมื่อเซลล์พิมพ์ทศนิยมสองตำแหน่ง ภาพ `banana.jpg` ได้ `a fruit` 0.6689 ตามด้วย `an animal` 0.2794 ส่วน `balloon.jpg` ได้ `a balloon` 0.98 การเปลี่ยนชุดคำตอบช่วยให้เราถามถึงประเภทกว้าง ๆ อย่างอาคารหรือผลไม้ได้ด้วยภาพชุดเดิม

### ตรวจจับวัตถุด้วย YOLOS

ภาพการแข่งขันฟุตบอลมีวัตถุได้หลายชิ้น ส่วน C3 ใช้ YOLOS คืนผลแยกต่อวัตถุ แต่ละรายการมีชื่อคลาส คะแนน และ `box` ซึ่งให้พิกัด `xmin`, `ymin`, `xmax`, `ymax` ในหน่วยพิกเซล พิกัดสองคู่คือมุมซ้ายบนและมุมขวาล่างของกรอบ จากผลที่ `detector` คืนมา เซลล์เก็บเฉพาะกรอบที่ได้คะแนนตั้งแต่ 0.7 ขึ้นไป

```python
detector = pipeline("object-detection", model="hustvl/yolos-tiny", device=device)
detect_name = next((p for p in ["football_teamplay.jpeg", "Karate00.jpg"] if os.path.exists(f"{PHOTO_DIR}/{p}")), photos[0])
image = Image.open(f"{PHOTO_DIR}/{detect_name}").convert("RGB")
found = [d for d in detector(image) if d["score"] >= 0.7]
R["detect_image"] = detect_name
R["detect_found"] = sorted({d["label"] for d in found})
print(detect_name, "→ พบ", len(found), "วัตถุ:", R["detect_found"])
```

บนภาพ `football_teamplay.jpeg` มี 9 กรอบผ่านเกณฑ์ เป็น `person` 7 กรอบ `sports ball` 1 กรอบ และ `car` 1 กรอบ ที่กรอบ `car 0.80` ข้างเด็กเสื้อชมพูไม่มีรถอยู่จริง จึงเป็นคำทำนายผิด (false positive) แม้คะแนนจะผ่านเกณฑ์ 0.7

![กรอบของ YOLOS บนภาพฟุตบอลพร้อมชื่อคลาสและคะแนนของแต่ละวัตถุ](../images/results/hf_detection.png)

### ถอดเสียงด้วย Whisper

งาน automatic speech recognition รับเสียงพูดแล้วคืนประโยค ส่วนต้นของเซลล์ C4 ดาวน์โหลดไฟล์เสียงจากคลังสาธารณะและเก็บตำแหน่งไฟล์ใน `audio_path`

```python
import librosa
from huggingface_hub import hf_hub_download

audio_path = hf_hub_download(repo_id="Narsil/asr_dummy", filename="mlk.flac", repo_type="dataset")
```

`librosa` อ่านเสียงเป็นอาร์เรย์แอมพลิจูดที่ **อัตราสุ่มตัวอย่าง (sampling rate)** 16,000 ค่าต่อวินาที เราส่งทั้งอาร์เรย์และอัตราสุ่มตัวอย่างให้ Whisper เพื่อให้โมเดลตีความช่วงเวลาของเสียงได้ถูกต้อง

```python
wave, rate = librosa.load(audio_path, sr=16000)
print(f"เสียงยาว {len(wave) / rate:.1f} วินาที | อาร์เรย์รูปทรง {wave.shape} | อัตราสุ่ม {rate} Hz")

whisper = pipeline("automatic-speech-recognition", model="openai/whisper-small", device=device)
text = whisper({"raw": wave, "sampling_rate": rate})["text"].strip()
print("Whisper ถอดได้:", text)
```

เสียงที่รันยาว 13.0 วินาที อาร์เรย์มีรูปทรง `(208000,)` และได้ข้อความถอดเสียงดังนี้

> I have a dream that one day this nation will rise up and live out the true meaning of its creed.

![รูปคลื่นเสียงที่ป้อนให้ Whisper แกนนอนเป็นเวลา แกนตั้งเป็นแอมพลิจูด](../images/results/hf_whisper_wave.png)

ข้อความ `[transformers]` ก่อนประโยคที่ถอดได้เป็นคำเตือนเรื่องการตั้งค่าและการตรวจภาษาอัตโนมัติ เซลล์ยังทำงานจนจบ เมื่อลองเสียงภาษาไทย สามารถระบุภาษาโดยส่ง `generate_kwargs={"language": "thai"}` ให้ `whisper(...)` ตอนทำนาย

| งาน | ชื่อ task | โมเดลที่ใช้ | ผลจากรันจริง |
|---|---|---|---|
| จำแนกภาพ | `image-classification` | `google/vit-base-patch16-224` | ภาพทัชมาฮาลได้ `mosque` 0.1482 |
| เลือกข้อความให้ตรงกับภาพ | `zero-shot-image-classification` | `openai/clip-vit-base-patch32` | ภาพทัชมาฮาลได้ `a famous building` 0.9961 |
| ตรวจจับวัตถุ | `object-detection` | `hustvl/yolos-tiny` | 9 กรอบผ่านเกณฑ์ รวม `car 0.80` ที่ทายผิด (false positive) ภาพฟุตบอลไม่มีรถ |
| ถอดเสียงพูด | `automatic-speech-recognition` | `openai/whisper-small` | เสียง 13.0 วินาที เริ่มด้วย “I have a dream” และจบด้วย “the true meaning of its creed.” |

## 7. เปิดฝา pipeline

ถ้าต้องการเห็นว่า `mosque` มาจากไหน ให้แยกงานของ `pipeline` เป็น **Processor** และ **Model** เราโหลดทั้งคู่จากคลัง ViT เดียวกันเพื่อให้วิธีย่อภาพและปรับค่าพิกเซลตรงกับตอนฝึก Processor คืนเทนเซอร์เรียงแกนเป็นจำนวนภาพ ช่องสี ความสูง และความกว้าง ส่วน Model เป็น `nn.Module` ของ PyTorch จึงย้ายอุปกรณ์ด้วย `.to(device)` และเข้าโหมดประเมินด้วย `.eval()` ได้เหมือนโมเดลในบทเรียนหลัก

ชั้นสุดท้าย `nn.Linear(768, 1000)` รับคุณลักษณะของภาพ 768 ค่าแล้วให้คะแนนดิบหรือ **logits** หนึ่งค่าต่อคลาส ภาพเดียวจึงได้รูปทรง `(1, 1000)` เช่นเดียวกับหัวข้อ classification ในบทที่ 2 เราใช้ **softmax** ตามแกนคลาสเพื่อให้ได้ความน่าจะเป็นที่รวมกันเป็นหนึ่ง แล้วใช้ **argmax** เลือกดัชนีของค่าที่มากที่สุด ดัชนีนี้นำไปเปิดชื่อตามรายการคลาสของโมเดลได้ [การเลือกคลาสจากคะแนนในบทที่ 2](../week03_Part1_Gradients_Networks_Slides.html#71)

ส่วน D ใช้ภาพแรกในรายการเดียวกับ C1 ย้ายเทนเซอร์อินพุตไปยังอุปกรณ์เดียวกับโมเดล และใช้ `torch.inference_mode()` ระหว่างทำนายเพราะครั้งนี้ไม่ต้องเก็บข้อมูลสำหรับหาเกรเดียนต์

```python
from transformers import AutoImageProcessor, AutoModelForImageClassification

name = "google/vit-base-patch16-224"
processor = AutoImageProcessor.from_pretrained(name)
model = AutoModelForImageClassification.from_pretrained(name).to(device)
model.eval()

image = Image.open(f"{PHOTO_DIR}/{photos[0]}").convert("RGB")
inputs = processor(images=image, return_tensors="pt").to(device)        # 1 เตรียมอินพุต
with torch.inference_mode():
    logits = model(**inputs).logits                                     # 2 forward
probs = logits.softmax(dim=1)                                           # 3 softmax
best = probs.argmax(dim=1).item()                                       # 4 argmax
```

ภาพ `Taj_Mahal.jpg` ขนาด `(796, 712)` กลายเป็นอินพุต `(1, 3, 224, 224)` ได้ logits รูปทรง `(1, 1000)` และผลรวมหลัง softmax เป็น 1.0 ดัชนีที่ argmax เลือกคือ **668** ซึ่ง `model.config.id2label[best]` แปลเป็น **mosque** ด้วยความน่าจะเป็น **0.1482** ตรงกับอันดับแรกที่ `pipeline` คืนใน C1

เมื่อตรวจชั้นสุดท้าย PyTorch แสดง `Linear(in_features=768, out_features=1000, bias=True)` และเมื่อนับพารามิเตอร์ทั้งโมเดลได้ **86,567,656 ตัว** จำนวนนี้เป็นจุดเริ่มต้นสำหรับประเมินว่าเครื่องจะเก็บน้ำหนักไว้บน GPU ได้หรือไม่

## 8. โมเดลขนาดไหนที่ RTX 5090 รันไหว

เริ่มจากป้าย **Model size** แล้วคำนวณ **หน่วยความจำสำหรับน้ำหนัก (ไบต์) ≈ จำนวนพารามิเตอร์ × จำนวนไบต์ต่อพารามิเตอร์** เมื่อเก็บแบบ `float32` หนึ่งพารามิเตอร์ใช้ 4 ไบต์ ส่วน `float16` ใช้ 2 ไบต์ หน่วยความจำบนการ์ดจอ (VRAM) ยังต้องเผื่ออินพุต ผลลัพธ์ระหว่างชั้น (activation) และบัฟเฟอร์ที่ใช้คำนวณ

ส่วน E วัดกับ **NVIDIA GeForce RTX 5090** ที่โน้ตบุ๊กรายงานว่ามี VRAM **31.8 GB** โดยโหลดทีละโมเดล งานภาพใช้ภาพทัชมาฮาล ส่วนงานเสียงใช้คลิปเดิมยาว 13.0 วินาที หลังอุ่นเครื่องแล้วจึงจับเวลาสามครั้งและหาค่าเฉลี่ย โดยรอให้ GPU ทำงานเสร็จก่อนอ่านเวลา คอลัมน์ VRAM ใช้ยอดหน่วยความจำที่ PyTorch จัดสรรสูงสุดตั้งแต่โหลดจนจบการทำนาย โน้ตบุ๊กใช้หน่วย GB ในตารางโดยหารจำนวนไบต์ด้วย `1024**3` ซึ่งตรงกับหน่วย GiB [ผลรันในรายการ bench](../results/hf_playground.json)

| โมเดล | พารามิเตอร์ (ล้านตัว) | ชนิดตัวเลข | ประมาณจากน้ำหนัก (GB) | VRAM สูงสุด (GB) | เวลาเฉลี่ย (ms ต่อครั้ง) |
|---|---:|---|---:|---:|---:|
| `google/vit-base-patch16-224` | 86.6 | `float32` | 0.32 | 0.36 | 12.4 |
| `openai/clip-vit-base-patch32` | 151.3 | `float32` | 0.56 | 0.60 | 42.9 |
| `hustvl/yolos-tiny` | 6.5 | `float32` | 0.02 | 0.07 | 13.6 |
| `openai/whisper-small` | 241.7 | `float32` | 0.90 | 1.52 | 580.5 |
| `openai/whisper-large-v3` | 1,543.5 | `float16` | 2.87 | 4.11 | 733.0 |

![กราฟเปรียบเทียบจำนวนพารามิเตอร์ VRAM สูงสุด และเวลาเฉลี่ยต่อครั้งของห้าโมเดล](../images/results/hf_model_budget.png)

ข้อสังเกตจากการวัดมีสามข้อ

1. เทียบสองคอลัมน์ที่เป็น GB แล้ว VRAM สูงสุดเกินค่าประมาณจากน้ำหนักทั้งห้าแถว ViT กับ CLIP ใช้เกินค่าประมาณรุ่นละ 0.04 GB ส่วน YOLOS เกิน 0.05 GB และ Whisper Small กับ Large V3 เกิน 0.62 และ 1.24 GB ตามลำดับ เราวัดยอดสูงสุดเพียงค่าเดียวตั้งแต่โหลดจนทำนายจบ จึงบอกไม่ได้ว่าส่วนต่างมาจากขั้นใดของโมเดล
2. ทั้งห้ารุ่นรันได้กับอินพุตที่ทดสอบ บนการ์ดที่รายงาน 31.8 GB รุ่นที่ใช้มากที่สุดคือ Whisper Large V3 ซึ่งมี 1,543.5 ล้านพารามิเตอร์ เมื่อโหลดแบบ `float16` และถอดคลิปนี้ รุ่นนี้ใช้สูงสุด 4.11 GB
3. เวลาเฉลี่ยขึ้นกับวิธีให้คำตอบของงานด้วย ViT ประมวลผลภาพครั้งเดียว ส่วน Whisper สร้างข้อความทีละคำย่อย (token ของข้อความ) จึงคำนวณต่อเนื่องหลายรอบ สำหรับเสียง 13.0 วินาที Whisper Small ใช้ 580.5 ms ต่อครั้ง และ Whisper Large V3 ใช้ 733.0 ms ทั้งสองรุ่นถอดได้ประโยคเดียวกัน เวลาอาจเปลี่ยนเมื่อรันใหม่

ถ้าการ์ดจอมี VRAM น้อยกว่า ให้เทียบค่าประมาณกับ **VRAM ที่ว่างอยู่** และเผื่อพื้นที่สำหรับอินพุตกับผลลัพธ์ระหว่างชั้น (activation) ถ้าพื้นที่ไม่พอ ให้เริ่มจากรุ่นเล็กกว่าในตระกูลเดียวกัน เช่น `tiny`, `small` หรือ `base` หรือเลือก `float16` เมื่อโมเดลและอุปกรณ์รองรับ แล้ววัดกับตัวอย่างของงานจริงก่อนเพิ่มจำนวนภาพหรือความยาวเสียง

## 9. ข้อผิดพลาดที่พบบ่อยและโจทย์ลองเล่นต่อ

- **อ่านคลัง gated แล้วพบ 401 หรือ 403** เมื่อพบ 401 ให้เริ่มตรวจว่าเคอร์เนลได้รับ `HF_TOKEN` ที่ยังใช้ยืนยันตัวตนได้ สถานะ `True` ใน A1 บอกเพียงว่าพบค่า เมื่อพบ 403 ให้เปิดหน้าคลังด้วยบัญชีที่สร้าง access token ตรวจว่าบัญชีได้รับอนุมัติแล้วและสิทธิ์ที่ให้กับโปรแกรมครอบคลุมการอ่านคลังนั้น [การขอสิทธิ์เข้าถึงโมเดล gated](https://huggingface.co/docs/hub/models-gated)
- **ค้นชื่อคลังไม่พบ** กลับไปที่ Model Card หรือ Dataset Card แล้วคัดลอก `เจ้าของ/ชื่อ` ทั้งส่วนหน้าและส่วนหลังเครื่องหมายทับ ตรวจตัวสะกดและขีดกลาง รวมทั้งตรวจว่าใช้ชื่อของคลังประเภทที่กำลังโหลด
- **รันช้าหรือพบข้อผิดพลาดว่าเทนเซอร์อยู่คนละอุปกรณ์** ดูค่า `device` ที่เซลล์เตรียมเครื่องมือพิมพ์ ถ้าจะใช้ GPU ตรวจว่า PyTorch พบ CUDA แล้วส่ง `device=device` ให้ `pipeline` ในส่วน D ต้องย้ายทั้งโมเดลและอินพุตด้วย `.to(device)`
- **รันใหม่แล้วดาวน์โหลดไฟล์เดิมซ้ำ** ดูตำแหน่งที่ A1 พิมพ์จาก `HF_HOME` ซึ่งในโน้ตบุ๊กใช้ `~/.cache/huggingface` เป็นค่าเริ่มต้น ตรวจว่ารอบใหม่ยังใช้โฟลเดอร์เดิมและไฟล์ยังอยู่ ถ้าเครื่องล้างพื้นที่หลังจบงาน ให้ตั้ง `HF_HOME` ไปยังพื้นที่เก็บถาวรที่เขียนได้ก่อนเปิด Jupyter เพื่อใช้ cache ร่วมกับรอบถัดไป [การเก็บไฟล์ใน cache ของ Hub](https://huggingface.co/docs/huggingface_hub/guides/manage-cache)
- **access token หลุดไปกับเซลล์ ผลลัพธ์ หรือภาพหน้าจอ** ให้เพิกถอนค่าเดิมที่หน้า Access Tokens ทันที ออกค่าใหม่ด้วยสิทธิ์เท่าที่งานต้องใช้ อัปเดต `HF_TOKEN` บนเครื่อง แล้วล้างค่าที่เปิดเผยออกจากไฟล์หรือภาพก่อนส่งต่อ

### ลองเล่นต่อ

รายการ Models ที่กรองตามงานจำแนกภาพให้เราเลือกโมเดลตัวอื่นมาเทียบกับ ViT ได้ ใช้ภาพเดิมและขอสามอันดับแรกเหมือน C1 เพื่อให้เห็นผลของการเปลี่ยนโมเดล [รายการโมเดลสำหรับงานจำแนกภาพ](https://huggingface.co/models?pipeline_tag=image-classification&sort=downloads)

![รายชื่อโมเดลที่กรองงาน Image Classification และเรียงตามยอดดาวน์โหลด สำหรับเลือกคลังอื่นมาเทียบกับ ViT](../images/hf/hf_08_models_compare.png)

1. เปลี่ยน `candidate_labels` ในหัวข้อ C2 เป็นคลาสของคุณเอง แล้วทดลองกับภาพที่ถ่ายเอง
2. หาโมเดลอื่นของ task `image-classification` จากหน้า Models แล้วแทนชื่อในหัวข้อ C1 เทียบ 3 อันดับแรกกับ ViT
3. อัดเสียงตัวเองเป็นไฟล์ `.wav` หรือ `.flac` แล้วให้ Whisper ถอด ลองทั้งภาษาไทยและภาษาอังกฤษ
4. เปิด Space สักตัวจากหน้า Spaces ที่ใช้โมเดลเดียวกับที่รันในโน้ตบุ๊กนี้ แล้วเทียบคำตอบ
