# 🧠 Two-Stage Suicide Risk Detection (BERT + LLM)

This project implements a two-stage framework for suicide risk detection, combining a fast BERT-based filter with LLM-assisted reasoning for harder cases. The `scripts_rebuttal/` folder contains the main entry points and experiment utilities.

## 📦 Project Structure
suicide-risk-detection-v0/
├── scripts/ # BERT training/evaluation
├── scripts_rebuttal/ # Two-stage framework + rebuttal experiments
├── src/ # Core BERT pipeline
├── src_rebuttal/ # RoBERTa/DeBERTa dataset/model support
├── fundamental_script/ # LLM fundamental analyzer
├── prompting_script/ # Prompt configs (no secrets)
├── train_fundamental/ # Example configs
├── requirements.txt
├── README.md


---

## 🛠️ Environment Setup

- **Python: 3.9.x**
- **PyTorch: 2.x**
- **Transformers: 4.x**

⚠️ Use Python 3.9.x and match CUDA to your system.

### 🔧 Setup (Linux/macOS/Windows)

```bash
# Create environment
python3.9 -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

## 🚀 How to Run (project root)

### 1) Train BERT
```bash
python scripts/train.py --epochs 3 --batch_size 32 --device cuda
```

### 2) Evaluate BERT
```bash
python scripts/evaluate.py --model_dir models_general/
```

### 3) Two-stage framework (LLM + BERT)
```bash
python scripts_rebuttal/Two_stage_weighted_voting_with_checkpoint.py --data_file Suicide_dataset/New_test.csv
```

### Features
✅ Two-stage routing (fast BERT filter + LLM deep analysis)

✅ RoBERTa/DeBERTa support for rebuttal experiments

✅ Psychological feature engineering and analysis utilities

✅ Source-wise evaluation and error analysis

✅ GPU support via `--device cuda`

### Disclaimer
This model is for educational and research purposes only. It is not a substitute for professional mental health assessment or intervention.


---

## 📚 Citation / GitHub

If you find this project useful, please consider giving a ⭐ or citing it:

> A Robust and Efficient Two-Stage Framework for Suicide Risk Detection on Social Media (2026).  
> https://github.com/Kevin11Kaikai/A-Robust-and-Efficient-Two-Stage-Framework-for-Suicide-Risk-Detection-on-Social-Media

---
