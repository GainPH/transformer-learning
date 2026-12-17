# ศูนย์รวมความรู้ AI & Machine Learning สู่ Time-Series Transformer (Knowledge Base)

> **คู่มืออ่านคู่กับ Notebook ทั้ง 10 บท** ออกแบบมาเพื่อ **"แปลสมการเป็นภาษาคน"** เห็นภาพจริงด้วยอุปมาอุปไมย (Analogy) เข้าใจที่มาที่ไปเชิงลึก และรู้วิธีเลือกใช้แต่ละโมเดลในงานจริง

---

## แผนที่วิวัฒนาการของทุกโมเดลในคอร์สนี้

ทุกบทในคอร์สนี้ไม่ได้แยกขาดจากกัน แต่ต่อยอดเพื่อ **แก้ข้อจำกัดของบทก่อนหน้า** ทีละขั้น:

```mermaid
flowchart TD
    B1["บทที่ 1: Version Space -> Decision Tree -> Random Forest / XGBoost<br/>(ตั้งคำถามแบ่งกลุ่ม + รวมพลังหลายต้น)"]
    B2["บทที่ 2: Bayes / BBN & SVM (Kernel Trick)<br/>(คิดด้วยความน่าจะเป็น + ตัดถนน Margin กว้างสุด)"]
    B3["บทที่ 3: Perceptron -> MLP & Backpropagation<br/>(เรียนฟีเจอร์เองด้วยเส้นโค้ง + Chain Rule)"]
    B4["บทที่ 4: Deep Learning, Autoencoder & CNN<br/>(ReLU/GELU/Dropout + เลื่อนหน้าต่างจับแพทเทิร์นใกล้เคียง)"]
    B5["บทที่ 5: Embeddings, RNN & LSTM<br/>(จัดการข้อมูลลำดับเวลา แต่วนทีละก้าว ขนานไม่ได้)"]
    B6["บทที่ 6: Self-Attention & Transformer<br/>(มองเห็นทุกตำแหน่งพร้อมกันใน O(1) ด้วย Q, K, V)"]
    B7["บทที่ 7: Encoder-only / Decoder-only / Encoder-Decoder<br/>(ประกอบเป็นสถาปัตยกรรมยุคใหม่ + Pre-LN)"]
    B8["บทที่ 8: Time-Series Transformer<br/>(Patching + RevIN + Sliding Window ไร้ Leakage)"]
    B9["บทที่ 9: Diagnostics, Metrics & Training Tricks<br/>(ADF/ACF, WAPE/MASE, AdamW + Warmup/Cosine)"]
    B10["บทที่ 10: Production SOTA & Benchmarks<br/>(PatchTST vs iTransformer, Covariates, Anomaly Detection)"]

    B1 --> B2 --> B3 --> B4 --> B5 --> B6 --> B7 --> B8 --> B9 --> B10
```

---

## สารบัญไฟล์ความรู้เชิงลึก (10 บท ตรงกับ Notebook 1-ต่อ-1)

| บทที่ | ไฟล์ความรู้ (อ่านทำความเข้าใจ) | Notebook คู่กัน (รันโค้ด) | โมเดลและแนวคิดหลักที่อธิบายในไฟล์ |
| :---: | :--- | :--- | :--- |
| **01** | [01_decision_trees_and_ensembles.md](01_decision_trees_and_ensembles.md) | [Notebook 01](../notebooks/01_decision_trees_and_ensembles.ipynb) | Version Space, Entropy/Info Gain (ID3), Gini (CART), Overfitting, Bagging/Random Forest, Boosting/XGBoost, Time-Series Split |
| **02** | [02_bayesian_learning_and_svm.md](02_bayesian_learning_and_svm.md) | [Notebook 02](../notebooks/02_bayesian_learning_and_svm.ipynb) | Bayes Theorem, MAP vs MLE, Naive Bayes + Laplace Smoothing, Bayesian Belief Network (Causal/Diagnostic/Explaining Away), EM Algorithm, SVM & Kernel Trick |
| **03** | [03_neural_networks_and_backprop.md](03_neural_networks_and_backprop.md) | [Notebook 03](../notebooks/03_neural_networks_and_backprop.ipynb) | Perceptron (AND vs XOR), Delta Rule, MLP, Backpropagation (Chain Rule), PyTorch Autograd & Training Loop |
| **04** | [04_deep_learning_cnn_and_autoencoders.md](04_deep_learning_cnn_and_autoencoders.md) | [Notebook 04](../notebooks/04_deep_learning_cnn_and_autoencoders.ipynb) | ReLU/Leaky ReLU/GELU, Stable Softmax, Dropout, Autoencoder (8-3-8 & Anomaly Detection), Conv2D/Pooling/Conv1D, TF 1.x vs PyTorch |
| **05** | [05_sequence_models_rnn_lstm_nlp.md](05_sequence_models_rnn_lstm_nlp.md) | [Notebook 05](../notebooks/05_sequence_models_rnn_lstm_nlp.ipynb) | One-Hot vs Word Embedding (Word2Vec), Cosine Similarity, Language Model & Perplexity, Vanilla RNN & BPTT Vanishing Gradient, LSTM (4 Gates) |
| **06** | [06_attention_and_transformer.md](06_attention_and_transformer.md) | [Notebook 06](../notebooks/06_attention_and_transformer_from_scratch.ipynb) | Self-Attention 6 ขั้นตอน (Q, K, V), เหตุผลของ $\sqrt{d_k}$, Multi-Head Attention, Sinusoidal Positional Encoding, Residual & LayerNorm, Causal Masking |
| **07** | [07_modern_transformers.md](07_modern_transformers.md) | [Notebook 07](../notebooks/07_modern_transformers_encoder_decoder.ipynb) | Encoder-only (BERT/PatchTST) vs Decoder-only (GPT/TimesFM) vs Encoder-Decoder (T5/TFT), Pre-LN vs Post-LN, Cross-Attention, การอ่าน Attention Heatmap |
| **08** | [08_transformer_for_time_series.md](08_transformer_for_time_series.md) | [Notebook 08](../notebooks/08_transformer_for_time_series.ipynb) | NLP vs Time-Series (5 จุดต่าง), Sliding Window & Data Leakage, Cyclical Time Features, Patching, RevIN, Pinball Loss (Quantiles), สารานุกรมโมเดล Time-Series |
| **09** | [09_timeseries_diagnostics_and_training_tricks.md](09_timeseries_diagnostics_and_training_tricks.md) | [Notebook 09](../notebooks/09_timeseries_diagnostics_and_training_tricks.ipynb) | Seasonal Decomposition, Stationarity (ADF Test), ACF/PACF, Causal Cleaning, Business Metrics (MAPE/WAPE/MASE), Rolling Backtesting, AdamW + Warmup/Cosine, Debug Loss |
| **10** | [10_production_ts_transformers.md](10_production_ts_transformers.md) | [Notebook 10](../notebooks/10_production_ts_transformers_and_benchmarks.ipynb) | Channel-Independent PatchTST vs iTransformer ($C\times C$ Attention), Known Future Covariates, Benchmark 4 โมเดล (Naive/LightGBM/iTransformer/HF PatchTST), Classification & Anomaly Detection |

---

## ตารางเปรียบเทียบทุกโมเดลแบบเห็นภาพในหน้าเดียว (Model Cheat Sheet)

| โมเดล | เปรียบเทียบให้เห็นภาพ (1 ประโยค) | จุดแข็งที่สุด | จุดอ่อนสำคัญ | ใช้เมื่อไหร่ในงานจริง? |
| :--- | :--- | :--- | :--- | :--- |
| **Decision Tree** | เล่นเกม 20 คำถามแยกกลุ่มข้อมูลเป็นกิ่ง | อ่านง่าย อธิบายให้คนไม่สายเทคเข้าใจได้ทันที | Overfit ง่ายมาก ข้อมูลเปลี่ยนนิดเดียวต้นไม้เปลี่ยนทั้งต้น | ต้องการกฎการตัดสินใจที่โปร่งใส ใช้อธิบายง่ายๆ |
| **Random Forest (Bagging)** | ถามความเห็นต้นไม้หลายร้อยต้นที่ดูข้อมูลคนละส่วน แล้วโหวต | ลด Overfit ได้ดีมาก ทน Noise จูนน้อยก็เก่ง | โมเดลใหญ่ พยากรณ์ค่าที่ทะลุช่วง Train (Extrapolate Trend) ไม่ได้ | Baseline แรกสำหรับข้อมูลตาราง (Tabular) |
| **XGBoost / LightGBM (Boosting)** | สร้างต้นไม้ต่อกันเป็นทอดๆ ให้ต้นหลังแก้ข้อผิดพลาดของต้นก่อน | **แชมป์ข้อมูลตาราง** แม่นมาก เร็ว รองรับฟีเจอร์ผสมได้ดี | เสี่ยง Overfit ถ้าจูนลึกไป ต้องสร้าง Lag Features เองใน Time-Series | **Baseline บังคับ** ก่อนลอง Deep Learning ในงาน Tabular & Time-Series |
| **Naive Bayes** | คูณโอกาสของแต่ละลักษณะเข้าด้วยกัน โดยแกล้งสมมติว่าทุกอย่างไม่เกี่ยวกัน | เร็วสุดๆ ใช้ข้อมูลน้อยก็รันได้ เก่งงานข้อความพื้นฐาน | สมมติว่าฟีเจอร์อิสระต่อกัน (โลกจริงมักสัมพันธ์กัน) | Spam filter / Text classification แบบเร็วมาก |
| **Bayesian Belief Network (BBN)** | แผนผังลูกศรเหตุ-ผล + ตารางความน่าจะเป็นเฉพาะพ่อแม่ | คิดย้อนหาสาเหตุได้ (Diagnosis) และทำ Explaining Away ได้ | ต้องรู้โครงสร้างเหตุผล (DAG) คำนวณช้าถ้ากราฟใหญ่ซับซ้อน | ระบบวินิจฉัยปัญหา (Root Cause Analysis), ความเสี่ยง, การแพทย์ |
| **SVM (Kernel Trick)** | ตัดถนนให้กว้างที่สุดคั่น 2 กลุ่ม ถ้าเส้นตรงแยกไม่ได้ก็ใช้สูตรลัดยกขึ้นมิติสูง | แม่นมากเมื่อข้อมูลมีมิติสูงแต่จำนวนแถวไม่เยอะมาก | ช้ามากเมื่อข้อมูลใหญ่เป็นแสน/ล้านแถว ตีความความน่าจะเป็นยาก | ข้อมูลขนาดเล็ก-กลางที่เส้นแบ่งซับซ้อน (Non-linear) |
| **MLP (Neural Network)** | ต่อเซลล์ประสาทหลายชั้นเพื่อดัดเส้นตรงให้โค้งรับข้อมูลได้ทุกรูปแบบ | เรียนความสัมพันธ์ไม่เป็นเชิงเส้นได้เกือบทุกชนิด เป็นอิฐก้อนพื้นฐานของ DL | ไม่เข้าใจโครงสร้างภาพหรือเวลาโดยธรรมชาติ พารามิเตอร์เยอะ | ส่วนประกอบย่อย (FFN) ในทุกโมเดล Deep Learning |
| **Autoencoder** | บีบอัดข้อมูลผ่านคอขวดเล็กๆ แล้วบังคับให้สร้างกลับคืนเหมือนเดิม | ไม่ต้องมี Label (Unsupervised) จับความผิดปกติได้ดีมาก | ถ้าคอขวดใหญ่เกินไปจะแค่ก๊อปปี้ (ไม่เกิดการเรียนรู้) | **Anomaly Detection**, ลดมิติข้อมูล, ลบ Noise |
| **CNN (2D / 1D)** | เอาแว่นขยาย (Filter) เลื่อนสแกนจับลวดลายใกล้เคียงทีละจุด | พารามิเตอร์ประหยัด จับแพทเทิร์นระยะใกล้ (Local Pattern) เก่งมาก | มองความสัมพันธ์ระยะไกลข้ามภาพ/ข้ามเวลานานๆ ไม่เก่งเท่า Attention | ภาพ (2D), สัญญาณเซนเซอร์/เสียง/ทำ Patching (1D) |
| **RNN / LSTM** | อ่านข้อมูลทีละก้าวพร้อมจดโน้ต (Hidden/Cell State) ส่งต่อไปก้าวถัดไป | ออกแบบมาเพื่อลำดับเวลาโดยเฉพาะ จัดการความยาวไม่เท่ากันได้ | ทำงานขนานบน GPU ไม่ได้ (ช้า) และลืมบริบทที่ไกลมากๆ | ข้อมูลลำดับสั้น-กลาง, ระบบ Streaming ทีละก้าวแบบเรียลไทม์ |
| **Transformer (Standard)** | ให้ทุกตำแหน่ง "หันมามองกันได้หมดใน 1 ก้าว" แล้วถ่วงน้ำหนักตามความเกี่ยวข้อง | ขนานเต็มพลัง GPU, จับบริบทระยะไกลได้ใน $O(1)$ | กินหน่วยความจำ $O(L^2)$ ตามความยาวลำดับ ต้องใช้ข้อมูลพอสมควร | NLP, LLM, ภาพ (ViT), และต่อยอดสู่ Time-Series |
| **PatchTST** | มัดหลายจุดเวลาเป็น "ก้อน (Patch)" + แยกเทรนแต่ละตัวแปร + RevIN | เร็วกว่า Point-wise หลายสิบเท่า, รับมือ Trend ดี, Overfit ต่ำ | ไม่จับความสัมพันธ์ข้ามตัวแปรโดยตรง (Channel-Independent) | พยากรณ์ Time-Series ระยะยาวที่แต่ละตัวแปรมีสัญญาณชัดในตัวเอง |
| **iTransformer** | กลับแกน! ให้ "แต่ละตัวแปรทั้งเส้น" เป็น 1 Token แล้วทำ Attention ข้ามตัวแปร | จับความสัมพันธ์ข้ามเซนเซอร์/ตัวแปร ($C \times C$) ได้ตรงและตีความได้ | ถ้าตัวแปรน้อยมาก (เช่น 1 ตัว) จะไม่ได้ประโยชน์จาก Variable Attention | ข้อมูล Multivariate ที่มีหลายเซนเซอร์ทำงานประสานกัน |
| **TFT (Temporal Fusion Transformer)** | ผสม LSTM + Attention + ตัวคัดเลือกฟีเจอร์ + พยากรณ์เป็นช่วง Quantile | รองรับ Static + Known Future Covariates ครบ ตีความและให้ $P_{10}/P_{50}/P_{90}$ | สถาปัตยกรรมซับซ้อนและหนักกว่า PatchTST/iTransformer | งานวางแผนธุรกิจ/ยอดขายที่มีวันหยุด โปรโมชัน และต้องคุมสต็อก |

---

## คู่มือเลือกโมเดลไว (Decision Guide สำหรับงาน Time-Series ที่ทำงาน)

1. **เริ่มทุกโปรเจกต์ด้วย Baseline ง่ายๆ เสมอ:**
   - **Seasonal Naive** (ก๊อปปี้เมื่อวาน/สัปดาห์ที่แล้ว) เพื่อคำนวณค่า **MASE**
   - **LightGBM / XGBoost + Lag Features** เพื่อเช็คว่า Deep Learning คุ้มค่าจริงไหม
2. **ถ้าข้อมูลมี Trend ชัด (Non-stationary):** ต้องใส่ **RevIN** หรือ Differencing เสมอ
3. **ถ้าข้อมูลยาวมากและแต่ละตัวแปรมีแพทเทิร์นชัดในตัวเอง:** เริ่มที่ **PatchTST**
4. **ถ้ามีหลายเซนเซอร์ที่สัมพันธ์กันแน่น (เช่น อุณหภูมิ ↔ แรงดัน ↔ กำลังไฟ):** ลอง **iTransformer**
5. **ถ้ามีข้อมูลอนาคตที่รู้ล่วงหน้า (วันหยุด, โปรโมชัน) และต้องการช่วงความเสี่ยง ($P_{10}, P_{50}, P_{90}$):** ใช้ **Future Fusion Head / TFT + Pinball Loss**
6. **ถ้าข้อมูลประวัติมีน้อยมาก (Cold-Start):** ลอง Foundation Models แบบ Zero-Shot เช่น **TimesFM** หรือ **Chronos**

---

> **แนะนำวิธีใช้งาน:** เปิดไฟล์ความรู้บทที่กำลังเรียนไว้ข้างๆ Notebook แล้วอ่านส่วน **"เปรียบเทียบให้เห็นภาพ + แกะสมการ"** ก่อนกดรันโค้ด จะช่วยให้เข้าใจทั้งคณิตศาสตร์และโค้ดได้เร็วขึ้นหลายเท่าครับ
