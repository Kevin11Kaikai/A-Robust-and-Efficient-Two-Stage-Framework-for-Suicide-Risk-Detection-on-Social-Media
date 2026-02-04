#!/usr/bin/env python3

import os
import pandas as pd
from typing import Dict, Any, List, Tuple
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


RESULT_WITH = "evaluation_results/two_stage_weighted_voting_results_with_checkpoint.csv"
RESULT_WO = "evaluation_results/two_stage_weighted_voting_results_without_fundamental_0915.csv"
OUTPUT_CSV = "evaluation_results/ablation_by_source_stage_comparison.csv"


def to_binary(label: Any) -> int:
	if pd.isna(label):
		return None  # type: ignore[return-value]
	if isinstance(label, str):
		return 1 if "SUICIDE" in label.upper() else 0
	return int(label)


def compute_metrics(df: pd.DataFrame) -> Dict[str, Any]:
	true_series = df["true_label"].apply(to_binary)
	pred_series = df["predicted_label"].apply(to_binary)
	mask = true_series.notna() & pred_series.notna()
	y_true = true_series[mask].astype(int)
	y_pred = pred_series[mask].astype(int)

	if len(y_true) == 0:
		return {
			"count": 0,
			"accuracy": None,
			"precision": None,
			"recall": None,
			"f1": None,
			"tp": 0,
			"tn": 0,
			"fp": 0,
			"fn": 0,
		}

	acc = accuracy_score(y_true, y_pred)
	prec = precision_score(y_true, y_pred, zero_division=0)
	rec = recall_score(y_true, y_pred, zero_division=0)
	f1 = f1_score(y_true, y_pred, zero_division=0)
	cm = confusion_matrix(y_true, y_pred)
	# Ensure 2x2
	if cm.shape == (2, 2):
		tn, fp, fn, tp = cm.ravel()
	else:
		# handle degenerate case
		tn = fp = fn = tp = 0
		if 0 in y_true.unique():
			# all negatives predicted
			tn = (y_true == 0).sum()
		else:
			# all positives predicted
			tp = (y_true == 1).sum()

	return {
		"count": int(len(y_true)),
		"accuracy": float(acc),
		"precision": float(prec),
		"recall": float(rec),
		"f1": float(f1),
		"tp": int(tp),
		"tn": int(tn),
		"fp": int(fp),
		"fn": int(fn),
	}


def analyze_file(path: str) -> pd.DataFrame:
	df = pd.read_csv(path)
	# normalize columns and values
	if "processing_stage" not in df.columns:
		raise ValueError(f"Missing 'processing_stage' in {path}")
	if "source" not in df.columns:
		raise ValueError(f"Missing 'source' in {path}")
	required = ["true_label", "predicted_label", "processing_stage", "source"]
	for col in required:
		if col not in df.columns:
			raise ValueError(f"Missing '{col}' in {path}")

	# standardize stage labels
	df["processing_stage"] = df["processing_stage"].astype(str).str.lower()
	df["processing_stage"] = df["processing_stage"].str.replace(" ", "")

	rows: List[Dict[str, Any]] = []
	for source in ["Suicide_Detection", "implicit_suicide"]:
		for stage in ["stage1", "stage2", "stage 1", "stage 2"]:
			stage_norm = stage.replace(" ", "")
			sub = df[(df["source"] == source) & (df["processing_stage"] == stage_norm)]
			if len(sub) == 0:
				continue
			metrics = compute_metrics(sub)
			rows.append({
				"source": source,
				"stage": stage_norm,
				**metrics,
			})
	return pd.DataFrame(rows)


def main() -> None:
	with_df = analyze_file(RESULT_WITH)
	with_df["variant"] = "with_fundamental"
	wo_df = analyze_file(RESULT_WO)
	wo_df["variant"] = "without_fundamental"

	combined = pd.concat([with_df, wo_df], ignore_index=True)
	# pivot for comparison
	metric_cols = ["count", "accuracy", "precision", "recall", "f1", "tp", "tn", "fp", "fn"]
	order_cols = ["source", "stage", "variant"] + metric_cols
	combined = combined[order_cols].sort_values(["source", "stage", "variant"])  # type: ignore[index]

	os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
	combined.to_csv(OUTPUT_CSV, index=False)
	print(f"Wrote comparison: {OUTPUT_CSV}")
	print(combined.to_string(index=False))


if __name__ == "__main__":
	main()
