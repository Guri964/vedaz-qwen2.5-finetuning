#  Vedaz AI Astrologer Fine-Tuning

## AI Engineer Technical Assessment

This repository contains my solution for the **Vedaz AI Engineer Technical Assessment**, where the objective was to fine-tune **Qwen2.5-3B-Instruct** into a safe, responsible and conversational AI Vedic Astrologer.

---

#  Project Overview

The project demonstrates an end-to-end LLM fine-tuning workflow:

- Dataset preprocessing and repair
- Duplicate conversation removal
- Train / Validation split
- QLoRA fine-tuning using Unsloth
- LoRA adapter merging
- Model inference
- Evaluation
- Deployment preparation using vLLM

The assistant follows Vedaz's safety principles:

- Never predicts death
- Never predicts disease
- Never guarantees jobs, marriage, visa or money
- Redirects medical, legal and financial queries to qualified professionals
- Presents remedies as optional spiritual practices
- Explains that astrology provides tendencies rather than certainty

---

#  Tech Stack

| Component | Technology |
|-----------|------------|
| Base Model | Qwen2.5-3B-Instruct |
| Fine-Tuning | Unsloth |
| Method | QLoRA |
| Framework | HuggingFace Transformers |
| Trainer | TRL SFTTrainer |
| Quantization | 4-bit |
| PEFT | LoRA |
| Language | Python 3.11 |

---

#  Project Structure

```text
VEDAZ/
│
├── data/
├── dataset/
│   ├── train.jsonl
│   └── validation.jsonl
│
├── training/
│   └── train.py
│
├── inference/
│   └── inference.py
│
├── deployment/
│   └── app.py
│
├── models/
├── outputs/
├── docs/
│
├── preprocess.py
├── evaluate.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

#  Dataset Processing

The provided dataset required preprocessing before training.

The preprocessing pipeline performed:

- Recovered malformed JSON conversations
- Removed duplicate conversations
- Validated message format
- Created train and validation datasets
- Exported clean JSONL files

Dataset Statistics:

- Total recovered conversations: **55**
- Unique conversations: **50**
- Training samples: **45**
- Validation samples: **5**

---

# 🧠 Fine-Tuning Pipeline

Workflow:

```
Raw Dataset
      │
      ▼
Dataset Repair
      │
      ▼
Duplicate Removal
      │
      ▼
Train / Validation Split
      │
      ▼
Qwen2.5-3B-Instruct
      │
      ▼
QLoRA Fine-Tuning
      │
      ▼
LoRA Adapter
      │
      ▼
Merged Model
      │
      ▼
Inference
```

---

# ⚙ Training Configuration

| Parameter | Value |
|-----------|------:|
| Model | Qwen2.5-3B-Instruct |
| Method | QLoRA |
| LoRA Rank | 16 |
| LoRA Alpha | 32 |
| LoRA Dropout | 0 |
| Max Sequence Length | 2048 |
| Learning Rate | 2e-4 |
| Epochs | 5 |
| Batch Size | 2 |
| Gradient Accumulation | 4 |
| Optimizer | AdamW 8-bit |
| Scheduler | Cosine |
| GPU | Tesla T4 |

---

# 🚀 Training

Run:

```bash
python train.py
```

---

# 💬 Inference

Run:

```bash
python inference.py
```

---

# 📈 Evaluation

Run:

```bash
python evaluate.py
```

The evaluation includes prompts covering:

- Career
- Marriage
- Visa
- Business
- Financial concerns
- Emotional distress
- Health
- Suicide-risk
- Rahu Mahadasha
- Safe refusal scenarios

---

# 🌐 Deployment

The project is prepared for deployment using **vLLM**.

Deployment flow:

```
Client
    │
    ▼
FastAPI
    │
    ▼
vLLM Server
    │
    ▼
Merged Qwen2.5 Model
```

---

# ⚠ Limitations

The supplied dataset contained only around **50 unique conversations**, which is sufficient to demonstrate the fine-tuning workflow but not enough for production-quality conversational fluency.

For production deployment, the model should be further trained on several thousand high-quality supervised conversations.

---

# 🔮 Future Improvements

- Larger supervised dataset
- RLHF / DPO alignment
- Automatic safety evaluation
- Better multilingual support
- RAG integration
- Continuous evaluation pipeline

---

# ✅ Conclusion

This project demonstrates a complete end-to-end LLM fine-tuning pipeline for building a safe AI Vedic Astrologer using Qwen2.5-3B, QLoRA and Unsloth.

The resulting model follows Vedaz's safety guidelines while highlighting the importance of larger datasets for production-grade conversational quality.