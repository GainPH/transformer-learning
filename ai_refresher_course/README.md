# คู่มือทบทวน AI & Deep Learning สู่ Transformer สำหรับข้อมูล Time-Series

> เรียบเรียงใหม่จากเอกสารประกอบการเรียนวิชา **Artificial Intelligence (2110654)** โดยเชื่อมโยงเนื้อหาพื้นฐาน Machine Learning $\rightarrow$ Neural Networks $\rightarrow$ Deep Learning $\rightarrow$ Sequence/NLP $\rightarrow$ **Transformer** และต่อยอดสู่การใช้งานจริงกับ **Time-Series Data** ในที่ทำงาน

---

## เป้าหมายของชุดการเรียนนี้
1. **รื้อฟื้นความเข้าใจจากของเดิมที่เคยเรียน**: ดึงตัวอย่างและสูตรที่คุ้นเคยจากสไลด์เดิม (เช่น *Sunburn Dataset*, *Stock Market Gini*, *2-2-1 XOR Backprop*, *"Thinking Machines"*, *"I kicked the ball"*) มาอธิบายใหม่แบบเข้าใจง่ายพร้อมโค้ดที่รันดูผลลัพธ์ได้ทันที
2. **เข้าใจคณิตศาสตร์จริง ไม่ใช่แค่เรียกใช้ไลบรารี**: เริ่มเขียนกลไกหลักด้วย **NumPy จากศูนย์** (Entropy, Backpropagation, Conv2D, Self-Attention) แล้วค่อยเทียบกับ **PyTorch** ที่ใช้ทำงานจริง
3. **เชื่อมตรงสู่งาน Time-Series Transformer**: ทุกบทจะชี้ให้เห็นว่าแนวคิดนั้นไปปรากฏอยู่ตรงไหนในโมเดล Time-Series ยุคใหม่ และปิดท้ายด้วยบทที่ 8 ที่สร้าง Time-Series Transformer แบบ Point-wise และ Patch-based (สไตล์ PatchTST) ด้วย PyTorch

---

## แผนการเรียน (Learning Roadmap — 10 บท)

```mermaid
flowchart LR
    C1["บทที่ 1<br/>Decision Trees & Ensembles"] --> C2["บทที่ 2<br/>Bayesian & SVM"]
    C2 --> C3["บทที่ 3<br/>Neural Nets & Backprop"]
    C3 --> C4["บทที่ 4<br/>Deep Learning & CNN"]
    C4 --> C5["บทที่ 5<br/>Sequence, RNN/LSTM & NLP"]
    C5 --> C6["บทที่ 6<br/>Self-Attention & Transformer"]
    C6 --> C7["บทที่ 7<br/>Modern Transformers"]
    C7 --> C8["บทที่ 8<br/>Transformer for Time-Series"]
    C8 --> C9["บทที่ 9<br/>Diagnostics & Training Tricks"]
    C9 --> C10["บทที่ 10 (Production)<br/>PatchTST, iTransformer & HF"]
```

| บทที่ | Notebook | เฉลย (Solutions) | อ้างอิงจากสไลด์เดิม | หัวข้อสำคัญ & จุดเชื่อมสู่ Time-Series |
| :---: | :--- | :--- | :--- | :--- |
| **1** | [01_decision_trees_and_ensembles.ipynb](notebooks/01_decision_trees_and_ensembles.ipynb) | [เฉลยบทที่ 1](solutions/01_decision_trees_and_ensembles_solutions.ipynb) | `5.1.1`, `5.1.2`, `Note 13 Sep` | Version Space, Entropy/Information Gain, ID3, Gini/CART, Overfitting, K-Fold CV, Bagging, Random Forest, Boosting/XGBoost (Baseline สำคัญของงาน Time-Series) |
| **2** | [02_bayesian_learning_and_svm.ipynb](notebooks/02_bayesian_learning_and_svm.ipynb) | [เฉลยบทที่ 2](solutions/02_bayesian_learning_and_svm_solutions.ipynb) | `5.3`, `5.5` | Bayes/MAP/MLE, Naive Bayes & Laplace Smoothing, Bayes Net & EM, SVM Maximum Margin, Kernel Trick (แนวคิด Dot-Product Similarity ที่คล้ายกับ Attention!) |
| **3** | [03_neural_networks_and_backprop.ipynb](notebooks/03_neural_networks_and_backprop.ipynb) | [เฉลยบทที่ 3](solutions/03_neural_networks_and_backprop_solutions.ipynb) | `5.2`, `5.2.1` | Perceptron (AND vs XOR), Delta Rule, Multilayer NN, คำนวณ Backprop 2-2-1 มือเปล่าด้วย NumPy เป๊ะทุกทศนิยม และเทียบกับ PyTorch Autograd |
| **4** | [04_deep_learning_cnn_and_autoencoders.ipynb](notebooks/04_deep_learning_cnn_and_autoencoders.ipynb) | [เฉลยบทที่ 4](solutions/04_deep_learning_cnn_and_autoencoders_solutions.ipynb) | `5.4`, `5.4.1` | Activation Functions (ReLU/GELU), Dropout, Softmax, Autoencoders (8-3-8), CNN (Conv2D/Pooling/LeNet) + เทียบ TF 1.x สู่ PyTorch + 1D-CNN สำหรับ Time-Series |
| **5** | [05_sequence_models_rnn_lstm_nlp.ipynb](notebooks/05_sequence_models_rnn_lstm_nlp.ipynb) | [เฉลยบทที่ 5](solutions/05_sequence_models_rnn_lstm_nlp_solutions.ipynb) | `5.4` (ท้ายบท), `6.1` | Word Embeddings (Word2Vec/Cosine/Analogy), Language Models (Perplexity), RNN, BPTT, Vanishing Gradient, LSTM — ทำไม RNN จึงช้าและลืมบริบทระยะยาว |
| **6** | [06_attention_and_transformer_from_scratch.ipynb](notebooks/06_attention_and_transformer_from_scratch.ipynb) | [เฉลยบทที่ 6](solutions/06_attention_and_transformer_from_scratch_solutions.ipynb) | `6.2` | Self-Attention 6 ขั้นตอน (*"Thinking Machines"*), Q/K/V, Scaled Dot-Product, Multi-Head Attention (*"I kicked the ball"*), Positional Encoding, Residual & LayerNorm, Causal Masking |
| **7** | [07_modern_transformers_encoder_decoder.ipynb](notebooks/07_modern_transformers_encoder_decoder.ipynb) | [เฉลยบทที่ 7](solutions/07_modern_transformers_encoder_decoder_solutions.ipynb) | `6.2` (ต่อยอด) | Encoder-only (BERT) vs Decoder-only (GPT) vs Encoder-Decoder, การสร้างและเทรน Transformer จริงด้วย PyTorch, Pre-LN vs Post-LN, การอ่าน Attention Heatmap |
| **8** | [08_transformer_for_time_series.ipynb](notebooks/08_transformer_for_time_series.ipynb) | [เฉลยบทที่ 8](solutions/08_transformer_for_time_series_solutions.ipynb) | บทเสริมสู่งานจริง | NLP vs Time-Series, Linear Projection & Patching (PatchTST), Temporal Features, Sliding Window & Data Leakage, สร้าง Time-Series Transformer พยากรณ์ข้อมูลจริงใน PyTorch + สรุปสถาปัตยกรรมยอดนิยม (Informer, Autoformer, PatchTST, iTransformer, TFT) |
| **9** | [09_timeseries_diagnostics_and_training_tricks.ipynb](notebooks/09_timeseries_diagnostics_and_training_tricks.ipynb) | [เฉลยบทที่ 9](solutions/09_timeseries_diagnostics_and_training_tricks_solutions.ipynb) | บทเสริมงานจริง | Seasonal Decomposition, Stationarity (ADF Test), ACF/PACF, Causal Cleaning, Business Metrics (MAPE/WAPE/MASE), Rolling Backtesting, AdamW + Warmup/Cosine LR & การ Debug กราฟ Loss |
| **10** | [10_production_ts_transformers_and_benchmarks.ipynb](notebooks/10_production_ts_transformers_and_benchmarks.ipynb) | [เฉลยบทที่ 10](solutions/10_production_ts_transformers_and_benchmarks_solutions.ipynb) | บทเสริม Production | Channel-Independent PatchTST vs iTransformer (`C x C` Variable Attention), Known Future Covariates, Benchmark 4 โมเดล (`Naive` vs `LightGBM` vs `iTransformer` vs **HuggingFace `PatchTSTForPrediction`**) และ Anomaly Detection |

> **ถ้าเวลาน้อยและอยากเข้าเรื่อง Transformer เร็วที่สุด:** แนะนำให้อ่าน **บทที่ 3** (ทวน Backprop/PyTorch) $\rightarrow$ **บทที่ 5** (ทวน RNN/LSTM) $\rightarrow$ **บทที่ 6** $\rightarrow$ **บทที่ 7** $\rightarrow$ **บทที่ 8** $\rightarrow$ **บทที่ 9–10** ก่อน แล้วค่อยย้อนมาเก็บ บทที่ 1, 2, 4 เพิ่มความแน่นครับ

---

## วิธีเปิดและรัน Notebook

### วิธีที่ 1: รันบน Google Colab (แนะนำหากยังไม่ได้ติดตั้ง Python/PyTorch ในเครื่อง)
1. อัปโหลดไฟล์ `.ipynb` จากโฟลเดอร์ `notebooks/` ขึ้น Google Drive หรือเปิดที่ [colab.research.google.com](https://colab.research.google.com/)
2. เลือก `Runtime -> Change runtime type` (ใช้ CPU ก็รันจบทุกบทได้เร็วมาก หรือเปิด T4 GPU สำหรับบทที่ 7–8)
3. รันทีละ Cell ได้ทันที ทุกบทสร้างข้อมูลตัวอย่างไว้ในตัว (ไม่ต้องดาวน์โหลดไฟล์ภายนอก)

### วิธีที่ 2: รันในเครื่อง (VS Code / JupyterLab)
```bash
# 1. สร้าง virtual environment (แนะนำ Python 3.12 — รองรับ PyTorch, HuggingFace Transformers และ ML wheels บน Windows เสถียรที่สุด)
python -m venv .venv

# 2. เปิดใช้งาน environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# 3. ติดตั้งแพ็กเกจที่จำเป็น
pip install -r requirements.txt

# 4. เปิด Jupyter Notebook หรือเปิดผ่าน VS Code Jupyter Extension
jupyter notebook notebooks/
```

---

## โครงสร้างภายในแต่ละ Notebook
1. **วัตถุประสงค์ & จุดเชื่อมสู่ Time-Series** — รู้ก่อนเรียนว่าบทนี้เอาไปใช้ต่อยังไง
2. **สรุปเนื้อหาทฤษฎี + สูตรคณิตศาสตร์** — กระชับ ตรงประเด็น อ้างอิงสไลด์เดิม
3. **โค้ดตัวอย่างที่รันได้จริง** — มีทั้ง NumPy (เห็นไส้ใน) และ PyTorch / scikit-learn พร้อมกราฟประกอบ
4. **แบบฝึกหัดท้ายบท** — แบ่งเป็น:
   - **Part A (Conceptual Questions)**: คำถามทบทวนความเข้าใจและเชื่อมโยงกับ Time-Series
   - **Part B (Coding Exercises)**: โจทย์ `# TODO:` พร้อมชุด `assert` ตรวจคำตอบอัตโนมัติ
5. **ตรวจคำตอบ** — เปิดเทียบกับไฟล์คู่กันในโฟลเดอร์ `solutions/`
