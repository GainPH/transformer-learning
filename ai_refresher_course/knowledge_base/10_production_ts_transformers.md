# บทที่ 10: Production Time-Series Transformers — PatchTST vs iTransformer, Future Covariates, Benchmarks & Anomaly Detection

> **อ่านคู่กับ:** [10_production_ts_transformers_and_benchmarks.ipynb](../notebooks/10_production_ts_transformers_and_benchmarks.ipynb) | **สารบัญกลาง:** [knowledge_base/README.md](README.md)

---

## ภาพใหญ่ของบทนี้ (Big Picture)

บทสุดท้ายนี้รวม **แนวคิดระดับ State-of-the-Art (SOTA) ที่ใช้จริงในระดับ Production**:
1. ทำไม 2 โมเดลดังอย่าง **PatchTST** กับ **iTransformer** ถึงคิดคนละขั้วแต่เก่งทั้งคู่?
2. วิธีป้อน **ข้อมูลอนาคตที่รู้ล่วงหน้า (Known Future Covariates)** อย่างสะอาดและไร้ Leakage
3. วิธีทำ **Benchmark** เทียบ `Naive` vs `LightGBM` vs `iTransformer` vs **`HuggingFace PatchTST`** อย่างยุติธรรม
4. วิธีดัดแปลง Transformer ตัวเดิมไปใช้กับงาน **Classification** และ **Anomaly Detection** ในไม่กี่บรรทัด!

---

## 10.1 สองแนวคิดระดับ SOTA: PatchTST (Channel-Independent) vs iTransformer (Inverted Attention)

สมมติข้อมูลอินพุตของเราเป็น Multivariate Time-Series รูปทรง `(Batch, L, C)` เช่น `L = 96` ชั่วโมง และ `C = 5` ตัวแปร (Load, Temp, Humidity, ...)

### 1) PatchTST (Nie et al., 2023) — แนวคิด **Channel-Independence (CI)**
- **เปรียบเทียบให้เห็นภาพ:** แทนที่จะเอาเซนเซอร์ทั้ง 5 ตัวมาปั่นรวมกัน (ซึ่งถ้าตัวหนึ่งมี Noise เยอะจะพากันเพี้ยนหมด) PatchTST **จับแยกแต่ละตัวแปรออกจากกัน** `(B, L, C) → (B * C, L)` แล้วส่งเข้า **Transformer ตัวเดียวกัน (Shared Weights)** พยากรณ์ทีละเส้น!
- **แกนที่ทำ Attention:** ทำ Attention **ข้ามเวลา** (ระหว่าง Patch ของช่วงเวลาต่างๆ)
- **จุดแข็ง:**
  - เสมือนเพิ่มจำนวนตัวอย่างเทรนขึ้นเป็น **$C$ เท่า** ทันที!
  - ลด Overfitting ได้ดีมาก โดยเฉพาะเมื่อตัวแปรแต่ละตัวมีรูปแบบหรือ Noise ต่างกัน
- **จุดอ่อน:** ไม่มองเห็นความสัมพันธ์ข้ามตัวแปรโดยตรง (เช่น ไม่รู้ตรงๆ ว่า `Temp` สูงส่งผลให้ `Load` พุ่ง)

### 2) iTransformer (Liu et al., 2024) — แนวคิด **Inverted Variable Attention**
- **เปรียบเทียบให้เห็นภาพ:** **จับเมทริกซ์พลิกตะแคง (Transpose)!** `(B, L, C) → (B, C, L)`
  - เดิม: 1 Token = 1 จุดเวลา (มี $C$ ตัวเลข) → Attention ขนาด $L \times L$
  - **iTransformer:** ใช้ `Linear(L, d_model)` แปลง **ประวัติทั้งเส้นยาว $L$ ของแต่ละตัวแปร** ให้กลายเป็น **1 Token!** → Attention ขนาด **$C \times C$**!
- **แกนที่ทำ Attention:** ทำ Attention **ข้ามตัวแปร (Cross-Variate Correlation)**!
- **จุดแข็ง:**
  - จับความสัมพันธ์ข้ามเซนเซอร์ได้ตรงเผง (เปิด Variable Attention Heatmap ขนาด $C \times C$ ดูได้ทันทีว่า `Load` กำลังดึงข้อมูลจาก `Temp` และ `Promo` กี่%!)
  - ส่วนการจับรูปแบบตามเวลา ปล่อยให้ชั้น **FFN (MLP)** ทำงานบนประวัติทั้งเส้นที่อัดอยู่ในแต่ละ Token แทน
- **จุดอ่อน:** ถ้ามีตัวแปรเดียว ($C=1$) จะไม่ได้ประโยชน์จาก Variable Attention

### สรุปเลือกใช้ตัวไหนดี?
| ลักษณะข้อมูลที่ทำงาน | เลือกโมเดลไหนก่อน? |
| :--- | :--- |
| มีเซนเซอร์หลายสิบตัวที่ **ทำงานประสานกันเป็นระบบ** (เช่น แรงดันหม้อไอน้ำ ↔ อุณหภูมิ ↔ กำลังไฟ) | **iTransformer** (จับความสัมพันธ์ข้ามตัวแปรตรงๆ) |
| มีหลายสินค้า/หลายสาขาที่ **แต่ละเส้นมีคาบเวลาชัดในตัวเอง** แต่ไม่ค่อยขึ้นต่อกัน หรือมี Noise ต่างกันมาก | **PatchTST (Channel-Independent)** (ลด Overfit เยี่ยม) |

---

## 10.2 ข้อมูล 3 ประเภท และวิธีป้อน Known Future Covariates

ในงานพยากรณ์จริง ไม่ใช่ทุกฟีเจอร์จะเหมือนกัน ต้องแยกให้ออกเป็น **3 กลุ่ม** เพื่อไม่ให้เกิด Data Leakage:

| ประเภทฟีเจอร์ | ตัวอย่าง | รู้ค่าในช่วงอดีต ($1..L$)? | รู้ค่าในช่วงอนาคต ($L+1..L+H$)? | ป้อนเข้าช่วงอนาคตได้ไหม? |
| :--- | :--- | :---: | :---: | :---: |
| **1. Past-only Observed** | ยอดขายจริง, ค่าเซนเซอร์, จำนวนคนเดินเข้าร้านจริง | รู้ | **ไม่รู้!** | **ห้ามเด็ดขาด!** (Leakage) |
| **2. Known Future Covariates** | วันหยุดราชการ, ปฏิทิน, ตารางโปรโมชันที่วางแผนแล้ว, พยากรณ์อากาศล่วงหน้า | รู้ | **รู้ล่วงหน้าแน่นอน!** | **ป้อนได้เลย ช่วยเพิ่มความแม่นยำมาก!** |
| **3. Static Metadata** | รหัสสาขา, ประเภทสินค้า, ขนาดเครื่องจักร | คงที่ตลอด | คงที่ตลอด | ป้อนเป็น Embedding หรือ Concat ได้ |

### โครงสร้าง Future Fusion Head (สะอาดและเข้าใจง่าย)
1. **Past Encoder:** รับประวัติอดีต $X_{1:L}$ สรุปออกมาเป็นเวกเตอร์บริบท $h_{\text{hist}}$
2. **Future Fusion Head:** นำ $h_{\text{hist}}$ มาต่อ (`Concat`) กับ Known Future Features ของแต่ละก้าวอนาคต $F_{L+1:L+H}$ แล้วผ่าน MLP พยากรณ์ $\hat{Y}_{L+1:L+H}$ — หลักการเดียวกับที่ TFT และโมเดล Production ใช้!

---

## 10.3 กฎเหล็กการทำ Benchmark ที่น่าเชื่อถือ

ใน Notebook บทที่ 10 เราเทียบ 4 โมเดลบน **ชุด Test และ Metrics เดียวกันเป๊ะ (MAE, WAPE, MASE)**:
1. **Seasonal Naive** → เส้นฐานต่ำสุด (`MASE = 1.0` โดยนิยาม)
2. **LightGBM (Lag Features)** → ตัวแทนสาย Tree Ensemble ที่เร็วและโหดมาก
3. **Custom iTransformer** → โมเดลที่เราเขียนเองใน PyTorch
4. **HuggingFace `PatchTSTForPrediction`** → ไลบรารีมาตรฐานอุตสาหกรรมพร้อมใช้จริง

> **ทำไมต้องเทียบครบแบบนี้เสมอ?** เพราะถ้า LightGBM เทรน 2 วินาทีได้ `WAPE = 4.1%` แต่ Transformer เทรน 20 นาทีได้ `WAPE = 4.0%` ในมุมวิศวกรรมและธุรกิจ LightGBM อาจคุ้มค่าที่จะดูแลใน Production มากกว่า! การทำ Benchmark ช่วยให้ตัดสินใจด้วยหลักฐาน ไม่ใช่กระแสครับ

---

## 10.4 ดัดแปลง Transformer ไปงาน Classification & Anomaly Detection

โครงสร้าง Backbone ของ Transformer Encoder **เหมือนเดิม 90%** เปลี่ยนแค่ **Output Head** ด้านท้าย:

### 1) Time-Series Classification (เช่น แยกประเภทความผิดปกติของเครื่องจักร / ท่าทางจากเซนเซอร์)
- Encoder คืนค่า `(B, L, d_model)`
- ยุบแกนเวลาด้วย **Global Average Pooling (`x.mean(dim=1)`)** หรือใช้ `[CLS]` token → เหลือ `(B, d_model)`
- ต่อด้วย `nn.Linear(d_model, num_classes)` + เทรนด้วย **`nn.CrossEntropyLoss()`**

### 2) Time-Series Anomaly Detection (แบบ Unsupervised — ไม่ต้องมี Label ของเหตุการณ์เสีย!)
- ต่อยอดจาก **Autoencoder ในบทที่ 4**: เทรน **Transformer Autoencoder** ให้สร้างสัญญาณช่วงปกติกลับคืน (`x_hat ≈ x`)
- คำนวณ **Reconstruction Error** ของแต่ละจุดใน Train set เพื่อหาค่าเฉลี่ย $\mu_{\text{train}}$ และส่วนเบี่ยงเบน $\sigma_{\text{train}}$
- ตั้งเกณฑ์แจ้งเตือน:
  $$\text{Threshold} = \mu_{\text{train}} + k \cdot \sigma_{\text{train}} \qquad (\text{เช่น } k = 3.0)$$
- ตอนใช้งานจริง จุดไหนที่โมเดลสร้างกลับคืนได้แย่จน Error ทะลุ Threshold → ปักธง **Anomaly (ความผิดปกติ)** ทันที!

---

## เช็คความเข้าใจตัวเอง (Self-Check)
- [ ] อธิบายความต่างระหว่าง `PatchTST` กับ `iTransformer` ในเรื่อง "อะไรคือ 1 Token?" ได้ไหม?
- [ ] ในการพยากรณ์ยอดขายล่วงหน้า 7 วัน: `วันหยุดราชการ`, `แผนโปรโมชัน`, `จำนวนลูกค้าที่เดินเข้าร้านจริงในวันนั้น` — ตัวไหนป้อนเป็น Future Covariate ได้ และตัวไหนห้ามป้อน?
- [ ] ถ้าจะเปลี่ยน Forecasting Transformer เป็น Anomaly Detector แบบไม่มี Label ต้องเปลี่ยน Loss และวิธีการตัดสินใจอย่างไร?

---
**บทก่อนหน้า:** [09_timeseries_diagnostics_and_training_tricks.md](09_timeseries_diagnostics_and_training_tricks.md) | **กลับไปหน้าสารบัญกลาง:** [knowledge_base/README.md](README.md)
