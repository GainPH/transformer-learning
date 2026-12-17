# บทที่ 7: Transformer ยุคใหม่ — 3 ตระกูลใหญ่, Pre-LN vs Post-LN และการอ่าน Attention Heatmap

> **อ่านคู่กับ:** [07_modern_transformers_encoder_decoder.ipynb](../notebooks/07_modern_transformers_encoder_decoder.ipynb) | **สารบัญกลาง:** [knowledge_base/README.md](README.md)

---

## ภาพใหญ่ของบทนี้ (Big Picture)

ในบทที่ 6 เรารู้จักชิ้นส่วนย่อย (Self-Attention, Multi-Head, PE, LayerNorm) แล้ว  
บทนี้คือการนำชิ้นส่วนเหล่านั้นมาประกอบเป็น **"สถาปัตยกรรม Transformer เต็มรูปแบบ"** และทำความเข้าใจว่าทำไมโลก AI จึงแยก Transformer ออกเป็น **3 ตระกูลใหญ่** พร้อมเทคนิค **Pre-LN** ที่ทำให้โมเดลยุคใหม่เทรนง่ายกว่าเปเปอร์ปี 2017 มาก!

---

## 7.1 เจาะลึก 3 ตระกูลของ Transformer (เลือกให้ถูกกับงาน!)

| ตระกูล | เปรียบเทียบให้เห็นภาพ | กลไก Attention | ตัวอย่างฝั่ง NLP | ตัวอย่างฝั่ง Time-Series | เหมาะกับงานแบบไหน? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Encoder-only** | **"นักวิเคราะห์ที่อ่านข้อมูลอดีตทั้งกระดานพร้อมกัน แล้วสรุปคำตอบยิงออกทีเดียว"** | Bidirectional Self-Attention (มองเห็นอดีตได้ทุกจุดพร้อมกัน ไม่ Mask) | BERT, RoBERTa | **PatchTST**, **iTransformer** | พยากรณ์หลายก้าวพร้อมกัน (Direct Multi-Step), Classification, Anomaly Detection — **เร็วและไม่มี Error สะสม!** |
| **2. Decoder-only** | **"นักเล่าเรื่องที่เขียนต่อทีละคำ โดยห้ามแอบดูอนาคต"** | Causal Masked Self-Attention (บังอนาคต) | GPT, Llama, Gemini | **TimesFM**, **Lag-Llama** | Foundation Model ขนาดใหญ่, พยากรณ์ยาวเท่าไรก็ได้แบบทีละก้าว (Autoregressive) |
| **3. Encoder-Decoder** | **"ล่ามแปลภาษา: ฝั่งซ้ายอ่านต้นฉบับให้เข้าใจทั้งหมด → ฝั่งขวาค่อยๆ แปลโดยหันไปเปิดดูต้นฉบับผ่าน Cross-Attention"** | Encoder Self-Attn + Decoder Masked Self-Attn + **Cross-Attention** | Vaswani 2017, T5 | **Informer**, **Autoformer**, **Chronos**, **TFT** | งานที่มี **"ข้อมูลอดีต"** แยกกับ **"ข้อมูลอนาคตที่รู้ล่วงหน้า"** (เช่น ปฏิทิน, วันหยุด, ตารางโปรโมชัน) |

### Cross-Attention ใน Encoder-Decoder ทำงานอย่างไร?
ต่างจาก Self-Attention แค่นิดเดียวคือแหล่งที่มาของ `Q, K, V`:
- **Query ($Q$):** มาจาก **Decoder** (ฝั่งอนาคต/คำแปลที่กำลังสร้าง) — *"ตอนนี้ฉันกำลังจะทายวันเสาร์หน้า ขอไปค้นข้อมูลอดีตหน่อย!"*
- **Key ($K$) & Value ($V$):** มาจาก **Encoder** (ฝั่งอดีต/ต้นฉบับ) — *"นี่คือคลังความจำจากอดีต 90 วันที่ผ่านมา หยิบไปใช้ได้เลย!"*

---

## 7.2 โครงสร้าง 1 Transformer Block และความต่างระหว่าง Post-LN vs Pre-LN

1 บล็อกของ Transformer Encoder ประกอบด้วย 2 ชั้นย่อยเสมอ:
1. **Multi-Head Self-Attention (MHA):** ให้แต่ละตำแหน่ง **"คุยแลกเปลี่ยนข้อมูลกัน"** ข้ามเวลา
2. **Position-wise Feed-Forward Network (FFN):** MLP 2 ชั้นที่ทำงานแยกทีละตำแหน่ง (ขยายมิติ $d_{\text{model}} \to 4 d_{\text{model}}$ ผ่าน GELU แล้วหดกลับ $d_{\text{model}}$) เพื่อให้แต่ละตำแหน่ง **"ประมวลผล/คิดทบทวนข้อมูลที่เพิ่งคุยมา"**

### ทำไมยุคใหม่ถึงหนีจาก Post-LN (2017) มาใช้ Pre-LN?

- **Post-LN (เปเปอร์ Vaswani 2017):**
  ```python
  x = LayerNorm(x + Sublayer(x))   # LayerNorm ขวางอยู่บนถนนสายหลัก!
  ```
  - **ปัญหา:** เส้นทาง Residual หลักถูก `LayerNorm` ขวางทุกชั้น ทำให้ Gradient ช่วงเริ่มเทรนไม่เสถียร ถ้าไม่ตั้ง Learning Rate Warmup ดีๆ โมเดลมักพัง (Loss ไม่ลง)
- **Pre-LN (มาตรฐานปัจจุบัน: GPT-2+, ViT, PatchTST, `norm_first=True` ใน PyTorch):**
  ```python
  x = x + Sublayer(LayerNorm(x))   # ทำ LayerNorm ก่อนเข้า Sublayer เท่านั้น!
  ```
  - **ข้อดี:** ถนน Residual หลัก (`x = x + ...`) **โล่งสะอาดไม่มีอะไรขวาง** ตั้งแต่ชั้นแรกยันชั้นสุดท้าย ทำให้ Gradient ไหลทะลุตรงๆ เทรนง่ายและเสถียรกว่ามาก!

---

## 7.3 การอ่าน Attention Heatmap (หน้าต่างส่องความคิดของโมเดล)

หนึ่งในจุดขายของ Transformer คือ **ตีความได้ (Interpretability)** ผ่านการพล็อตเมทริกซ์น้ำหนัก $\text{softmax}(QK^T/\sqrt{d_k})$ เป็น Heatmap:
- **แกนตั้ง (Row $i$):** ตำแหน่ง Query ที่กำลัง "ถามหาข้อมูล"
- **แกนนอน (Col $j$):** ตำแหน่ง Key ที่ถูก "หันไปมอง" (ผลรวมแต่ละแถวเท่ากับ `1.0`)

### ตัวอย่างการตีความจริง
1. **ใน Mini-Project บทที่ 7 (Selective Recall):** เราวาง `marker = 1` สุ่มไว้ 1 ตำแหน่งในอดีต แล้วถามที่ตำแหน่งสุดท้าย ($t=11$) → เมื่อเปิด Heatmap ดู จะเห็นสีสว่างจ้าพุ่งตรงไปที่ตำแหน่งที่มี `marker = 1` เป๊ะ! (พิสูจน์ว่า Attention ทำหน้าที่เป็น "หน่วยความจำแบบค้นหาตามคีย์" ได้จริง)
2. **ในงาน Time-Series รายชั่วโมง:**
   - ถ้าแถวสุดท้าย ($t$) สว่างจ้าที่คอลัมน์ `t-24` และ `t-48` → แปลว่าโมเดลค้นพบ **คาบรายวัน (Daily Seasonality)** ด้วยตัวเอง!
   - ถ้าแถวสุดท้ายสว่างจ้าที่วันที่จัดโปรโมชันเมื่อ 2 สัปดาห์ก่อน → แปลว่าโมเดลเชื่อมโยง **Event พิเศษ** เข้ากับปัจจุบันได้!

---

## จุดเชื่อมโยงสู่งาน Time-Series จริง

- เมื่อเจอโค้ด `nn.TransformerEncoderLayer(..., norm_first=True, batch_first=True)` ในงานที่ทำงาน ตอนนี้คุณจะรู้ทันทีว่า:
  - `norm_first=True` = ใช้ **Pre-LN** เพื่อความเสถียร
  - `batch_first=True` = รูปทรง Tensor เป็น `(Batch, Seq_Len, d_model)` แทนค่าเก่า `(Seq_Len, Batch, d_model)`
- **กฎจำง่ายๆ ในการเลือกตระกูลให้ทีม:**
  - ไม่มีข้อมูลอนาคต อยากเร็วและแม่น → **Encoder-only (PatchTST / iTransformer)**
  - มีตารางวันหยุด/โปรโมชันล่วงหน้าในอนาคต → **Encoder-Decoder (TFT) หรือ Encoder + Future Fusion Head**

---

## เช็คความเข้าใจตัวเอง (Self-Check)
- [ ] ทำไม Encoder-only ถึงพยากรณ์อนาคตหลายก้าว (เช่น 24 ชม.) ได้เร็วกว่าและไม่มี Error สะสมแบบ Decoder-only?
- [ ] อธิบายความต่างระหว่าง `Post-LN` กับ `Pre-LN` แบบเห็นภาพได้ไหม?
- [ ] ถ้าเปิด Attention Heatmap ของข้อมูลยอดขายรายชั่วโมงแล้วเห็นจุดสว่างที่ `t-24` และ `t-168` แปลว่าอะไร?

---
**บทก่อนหน้า:** [06_attention_and_transformer.md](06_attention_and_transformer.md) | **บทถัดไป:** [08_transformer_for_time_series.md](08_transformer_for_time_series.md)
