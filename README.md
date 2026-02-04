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

## 🔐 API Key Setup (LLM)

The two-stage framework uses an LLM for fundamental analysis. Set one of the following:

```bash
# OhMyGPT
set OHMYGPT_KEY=YOUR_KEY    # Windows (PowerShell)
export OHMYGPT_KEY=YOUR_KEY # Linux/macOS
```

Notes:
- Do not commit secrets. Use `prompting_script/apikey.example.py` as a template if needed.
- `prompting_script/apikey.py` is ignored by git.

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

## 📁 Data & Models

This repo does not include datasets or trained weights.

Expected paths used by default:
- `Suicide_dataset/` (CSV splits)
- `models_general/` (BERT checkpoints)

If your data/model paths differ, pass them via CLI flags in the scripts.

## 🧪 Rebuttal/Analysis Utilities (scripts_rebuttal)

Common entry points:
- `scripts_rebuttal/train.py` (BERT pipeline with source-wise eval)
- `scripts_rebuttal/train_roberta.py`, `scripts_rebuttal/train_deberta.py`
- `scripts_rebuttal/experiment_b_high_confidence_error.py`
- `scripts_rebuttal/extract_features_and_visualize.py`
- `scripts_rebuttal/feature_importance_analysis.py`

Most of these scripts assume the datasets are already prepared and available locally.

### Features
✅ Two-stage routing (fast BERT filter + LLM deep analysis)

✅ RoBERTa/DeBERTa support for rebuttal experiments

✅ Psychological feature engineering and analysis utilities

✅ Source-wise evaluation and error analysis

✅ GPU support via `--device cuda`

### Disclaimer
This model is for educational and research purposes only. It is not a substitute for professional mental health assessment or intervention.

## 🗂️ Repository Hygiene

- Large artifacts are stored in `backup_ignored/` locally and excluded from Git.
- See `FINAL_KEEP_LIST.md` for the curated keep list.


---

## 📚 Citation / GitHub

If you find this project useful, please consider giving a ⭐ or citing it:

> A Robust and Efficient Two-Stage Framework for Suicide Risk Detection on Social Media (2026).  
> https://github.com/Kevin11Kaikai/A-Robust-and-Efficient-Two-Stage-Framework-for-Suicide-Risk-Detection-on-Social-Media

---
