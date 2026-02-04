#!/usr/bin/env python3
"""
测试ML模型的不同优化方法
比较convex, adaptive, boosting, greedy, logistic等方法
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from scipy.optimize import minimize
from sklearn.metrics import confusion_matrix
import warnings
warnings.filterwarnings('ignore')

def ensure_dir(path: str) -> None:
    """确保目录存在"""
    os.makedirs(path, exist_ok=True)

def safe_to_num(arr) -> np.ndarray:
    """安全转换为数值数组"""
    vals: List[float] = []
    for v in arr:
        if pd.isna(v) or v is None:
            vals.append(np.nan)
            continue
        if isinstance(v, str):
            s = v.strip().upper()
            if s in ["SUICIDE", "1", "1.0"]:
                vals.append(1.0)
            elif s in ["NON-SUICIDE", "NON_SUICIDE", "0", "0.0"]:
                vals.append(0.0)
            else:
                try:
                    vals.append(float(v))
                except Exception:
                    vals.append(np.nan)
        else:
            try:
                vals.append(float(v))
            except Exception:
                vals.append(np.nan)
    return np.array(vals, dtype=float)

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """计算分类指标并返回混淆矩阵"""

    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    if mask.sum() == 0:
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "valid_samples": 0,
            "confusion_matrix": [[0, 0], [0, 0]],
        }

    yt = y_true[mask].astype(int)
    yp = y_pred[mask].astype(int)
    cm = confusion_matrix(yt, yp, labels=[0, 1]).tolist()

    return {
        "accuracy": accuracy_score(yt, yp),
        "precision": precision_score(yt, yp, zero_division=0),
        "recall": recall_score(yt, yp, zero_division=0),
        "f1": f1_score(yt, yp, zero_division=0),
        "valid_samples": int(mask.sum()),
        "confusion_matrix": cm,
    }

def build_features(df: pd.DataFrame, feature_cols: List[str]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """构建特征矩阵"""
    available_cols = [c for c in feature_cols if c in df.columns]
    if not available_cols:
        print(f"⚠️  警告: 没有找到特征列 {feature_cols}")
        return np.zeros((len(df), 0)), safe_to_num(df["true_label"].values), []
    
    X = np.column_stack([safe_to_num(df[c].values) for c in available_cols])
    
    if X.size > 0 and np.isnan(X).any():
        col_means = np.nanmean(X, axis=0)
        col_means = np.where(np.isnan(col_means), 0.5, col_means)
        inds = np.where(np.isnan(X))
        X[inds] = col_means[inds[1]]
    
    y = safe_to_num(df["true_label"].values)
    return X, y, available_cols

def apply_weight_threshold(weights: np.ndarray, threshold: float = 0.005) -> np.ndarray:
    """应用权重阈值过滤"""
    filtered_weights = np.where(weights < threshold, 0.0, weights)
    if np.sum(filtered_weights) == 0:
        return np.ones(len(weights)) / len(weights)
    return filtered_weights / np.sum(filtered_weights)

def test_optimization_methods():
    """测试不同的优化方法"""
    
    print("测试ML模型的不同优化方法")
    print("=" * 60)
    
    # 加载数据
    # 从 scripts_rebuttal 文件夹运行，需要回到项目根目录
    train_data_path = "../output/fundamental_probabilities_0923_voting_features/fundamental_train.csv"
    valid_data_path = "../output/fundamental_probabilities_0923_voting_features/fundamental_valid.csv"
    test_data_path = "../output/merge_evaluation_0922/final_merge_eval.csv"
    
    df_train = pd.read_csv(train_data_path)
    df_valid = pd.read_csv(valid_data_path)
    df_test = pd.read_csv(test_data_path)
    
    # 处理测试集
    df_test_stage2 = df_test[df_test["processing_stage"] == "stage2"].copy()
    
    # 分离数据源
    df_train_sd = df_train[df_train["source"] == "Suicide_Detection"].copy()
    df_valid_sd = df_valid[df_valid["source"] == "Suicide_Detection"].copy()
    df_test_sd = df_test_stage2[df_test_stage2["source"] == "Suicide_Detection"].copy()
    df_test_imp = df_test_stage2[df_test_stage2["source"] == "implicit_suicide"].copy()
    
    print(f"训练集SD: {len(df_train_sd)}")
    print(f"验证集SD: {len(df_valid_sd)}")
    print(f"测试集SD: {len(df_test_sd)}")
    print(f"测试集Implicit: {len(df_test_imp)}")
    
    # 定义特征
    feature_cols = [
        "bert_score",
        "randomforest_probability",
        "linearsvc_probability",
        "sgdclassifier_probability",
        "logisticregression_probability",
        "gradientboosting_probability",
        "xgboost_probability"
    ]
    
    # 构建特征
    X_train_sd, y_train_sd, available_cols = build_features(df_train_sd, feature_cols)
    X_valid_sd, y_valid_sd, _ = build_features(df_valid_sd, feature_cols)
    X_test_sd, y_test_sd, _ = build_features(df_test_sd, feature_cols)
    X_test_imp, y_test_imp, _ = build_features(df_test_imp, feature_cols)
    
    print(f"特征维度: {X_train_sd.shape}")
    print(f"可用特征: {available_cols}")
    
    # 测试不同的优化方法
    methods = ["convex", "greedy", "stacking"]
    results = []
    
    for method in methods:
        print(f"\n{'='*50}")
        print(f"测试方法: {method}")
        print(f"{'='*50}")
        
        # 导入对应的优化函数（这里简化处理，实际应该从comprehensive_voting_comparison.py导入）
        # 为了简化，我们使用一个通用的优化函数
        weights_sd, threshold_sd, train_metrics_sd = optimize_weights_simple(
            X_train_sd, y_train_sd, method=method, bert_weight_max=0.5
        )
        
        print(f"训练集权重:")
        for i, col in enumerate(available_cols):
            print(f"  {col}: {weights_sd[i]:.4f}")
        print(f"训练集阈值: {threshold_sd:.3f}")
        print(f"训练集F1: {train_metrics_sd['f1']:.4f}")
        
        # 打印训练集confusion matrix
        if 'confusion_matrix' in train_metrics_sd:
            cm = train_metrics_sd['confusion_matrix']
            print(f"训练集混淆矩阵:")
            print(f"  真实\\预测    0     1")
            print(f"      0     {cm[0][0]:6d} {cm[0][1]:6d}")
            print(f"      1     {cm[1][0]:6d} {cm[1][1]:6d}")
        
        # 打印权重分布
        print(f"\n权重分布:")
        for i, col in enumerate(available_cols):
            if weights_sd[i] > 0.001:  # 只显示有效权重
                print(f"  {col}: {weights_sd[i]:.4f}")
        
        # 统计权重类型
        bert_weight = weights_sd[0] if len(weights_sd) > 0 else 0
        traditional_ml_weight = sum(weights_sd[3:]) if len(weights_sd) > 3 else 0
        other_weight = sum(weights_sd[1:3]) if len(weights_sd) > 1 else 0
        
        print(f"\n权重类型分析:")
        print(f"  BERT权重: {bert_weight:.4f}")
        print(f"  其他模型权重: {other_weight:.4f}")
        print(f"  传统ML权重: {traditional_ml_weight:.4f}")
        # 在验证集上评估
        if len(weights_sd) > 0 and X_valid_sd.shape[1] > 0:
            valid_probs_sd = np.clip(X_valid_sd @ weights_sd, 0, 1)
            valid_preds_sd = (valid_probs_sd >= threshold_sd).astype(int)
            valid_metrics_sd = compute_metrics(y_valid_sd, valid_preds_sd)
        else:
            valid_metrics_sd = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "valid_samples": 0, "confusion_matrix": [[0, 0], [0, 0]]}
        
        # 在测试集SD上评估
        if len(weights_sd) > 0 and X_test_sd.shape[1] > 0:
            test_probs_sd = np.clip(X_test_sd @ weights_sd, 0, 1)
            test_preds_sd = (test_probs_sd >= threshold_sd).astype(int)
            test_metrics_sd = compute_metrics(y_test_sd, test_preds_sd)
        else:
            test_metrics_sd = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "valid_samples": 0, "confusion_matrix": [[0, 0], [0, 0]]}
        
        # 在测试集Implicit上评估
        if len(weights_sd) > 0 and X_test_imp.shape[1] > 0:
            test_probs_imp = np.clip(X_test_imp @ weights_sd, 0, 1)
            test_preds_imp = (test_probs_imp >= 0.3).astype(int)  # 使用较低阈值
            test_metrics_imp = compute_metrics(y_test_imp, test_preds_imp)
        else:
            test_metrics_imp = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "valid_samples": 0, "confusion_matrix": [[0, 0], [0, 0]]}
        
        print(f"\n性能评估:")
        print(f"验证集SD F1: {valid_metrics_sd['f1']:.4f}")
        print(f"测试集SD F1: {test_metrics_sd['f1']:.4f}")
        print(f"测试集Implicit F1: {test_metrics_imp['f1']:.4f}")
        
        # 打印验证集confusion matrix
        if 'confusion_matrix' in valid_metrics_sd and valid_metrics_sd['confusion_matrix']:
            cm = valid_metrics_sd['confusion_matrix']
            print(f"\n验证集SD混淆矩阵:")
            print(f"  真实\\预测    0     1")
            print(f"      0     {cm[0][0]:6d} {cm[0][1]:6d}")
            print(f"      1     {cm[1][0]:6d} {cm[1][1]:6d}")
        
        # 打印测试集SD confusion matrix
        if 'confusion_matrix' in test_metrics_sd and test_metrics_sd['confusion_matrix']:
            cm = test_metrics_sd['confusion_matrix']
            print(f"\n测试集SD混淆矩阵:")
            print(f"  真实\\预测    0     1")
            print(f"      0     {cm[0][0]:6d} {cm[0][1]:6d}")
            print(f"      1     {cm[1][0]:6d} {cm[1][1]:6d}")
        
        # 打印测试集Implicit confusion matrix
        if 'confusion_matrix' in test_metrics_imp and test_metrics_imp['confusion_matrix']:
            cm = test_metrics_imp['confusion_matrix']
            print(f"\n测试集Implicit混淆矩阵:")
            print(f"  真实\\预测    0     1")
            print(f"      0     {cm[0][0]:6d} {cm[0][1]:6d}")
            print(f"      1     {cm[1][0]:6d} {cm[1][1]:6d}")
        
        # 统计有效权重
        effective_weights = weights_sd[weights_sd > 0.001]
        effective_features = [available_cols[i] for i in range(len(weights_sd)) if weights_sd[i] > 0.001]
        
        result = {
            "method": method,
            "weights": weights_sd.tolist(),
            "threshold": threshold_sd,
            "train_metrics": train_metrics_sd,
            "valid_metrics": valid_metrics_sd,
            "test_sd_metrics": test_metrics_sd,
            "test_imp_metrics": test_metrics_imp,
            "effective_features": effective_features,
            "effective_weight_count": len(effective_features),
            "feature_names": available_cols
        }
        results.append(result)
    
    # 创建对比表
    print(f"\n{'='*80}")
    print("不同优化方法对比结果")
    print(f"{'='*80}")
    
    comparison_data = []
    for result in results:
        weights = np.array(result["weights"])
        
        comparison_data.append({
            "方法": result["method"],
            "有效模型数": result["effective_weight_count"],
            "有效模型": ", ".join(result["effective_features"]) if result["effective_features"] else "无",
            "BERT权重": weights[0],
            "训练F1": result["train_metrics"]["f1"],
            "验证SD F1": result["valid_metrics"]["f1"],
            "测试SD F1": result["test_sd_metrics"]["f1"],
            "测试Implicit F1": result["test_imp_metrics"]["f1"],
            "综合得分": (result["test_sd_metrics"]["f1"] + result["test_imp_metrics"]["f1"]) / 2
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    print(comparison_df.round(4).to_string(index=False))
    
    # 分析最佳方法
    best_idx = comparison_df["综合得分"].idxmax()
    best_result = comparison_df.iloc[best_idx]
    
    print(f"\n最佳优化方法: {best_result['方法']}")
    print(f"   综合得分: {best_result['综合得分']:.4f}")
    print(f"   测试SD F1: {best_result['测试SD F1']:.4f}")
    print(f"   测试Implicit F1: {best_result['测试Implicit F1']:.4f}")
    print(f"   有效模型: {best_result['有效模型']}")
    
    # 保存结果
    # 从 scripts_rebuttal 文件夹运行，需要回到项目根目录
    output_dir = "../output/ml_optimization_methods_test"
    ensure_dir(output_dir)
    
    comparison_df.to_csv(os.path.join(output_dir, "optimization_methods_comparison.csv"), index=False)
    
    with open(os.path.join(output_dir, "detailed_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n结果已保存到: {output_dir}")
    print(f"  对比表: optimization_methods_comparison.csv")
    print(f"  详细结果: detailed_results.json")

def optimize_weights_simple(X: np.ndarray, y: np.ndarray, method: str = "convex", bert_weight_max: float = 0.5) -> Tuple[np.ndarray, float, Dict[str, float]]:
    """简化的权重优化函数"""
    if X.shape[0] == 0 or X.shape[1] == 0 or len(y) == 0:
        return np.array([]), 0.5, {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "valid_samples": 0}
    
    y_clean = y[~np.isnan(y)]
    if len(y_clean) == 0:
        return np.array([]), 0.5, {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "valid_samples": 0}
    
    if len(np.unique(y_clean)) == 1:
        weights = np.ones(X.shape[1]) / X.shape[1]
        threshold = 0.3
        single_class = np.unique(y_clean)[0]
        if single_class == 1:
            detection_rate = (X @ weights >= threshold).mean()
            return weights, threshold, {"accuracy": detection_rate, "precision": 1.0, "recall": detection_rate, "f1": detection_rate, "valid_samples": len(y_clean)}
        else:
            return weights, threshold, {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "valid_samples": len(y_clean)}
    
    # 根据方法选择不同的优化策略
    if method == "convex":
        weights, threshold, metrics = convex_optimization_simple(X, y, bert_weight_max)
    elif method == "greedy":
        weights, threshold, metrics = greedy_simple(X, y)
    elif method == "stacking":
        weights, threshold, metrics = stacking_optimization_simple(X, y, bert_weight_max)
    else:
        # 默认使用convex
        weights, threshold, metrics = convex_optimization_simple(X, y, bert_weight_max)
    
    return weights, threshold, metrics

def convex_optimization_simple(X: np.ndarray, y: np.ndarray, bert_weight_max: float) -> Tuple[np.ndarray, float, Dict[str, float]]:
    """修复版凸优化方法"""
    if X.shape[0] == 0 or X.shape[1] == 0:
        return np.array([]), 0.5, {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "valid_samples": 0}
    
    # 过滤NaN值，不要用0替换
    valid_mask = ~np.isnan(y)
    if valid_mask.sum() == 0:
        return np.array([]), 0.5, {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "valid_samples": 0}
    
    X_clean = X[valid_mask]
    y_clean = y[valid_mask]
    
    if len(np.unique(y_clean)) == 1:
        weights = np.ones(X.shape[1]) / X.shape[1]
        return weights, 0.5, {"accuracy": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0, "valid_samples": len(y_clean)}
    
    def objective(weights):
        """负对数似然损失函数"""
        # 不要在目标函数中修改权重，这会破坏优化器的约束
        weights_arr = np.array(weights)
        
        probs = X_clean @ weights_arr
        probs = np.clip(probs, 1e-8, 1 - 1e-8)  # 数值稳定性
        
        # 负对数似然
        loss = -np.mean(y_clean * np.log(probs) + (1 - y_clean) * np.log(1 - probs))
        
        # 添加L2正则化防止过拟合
        l2_reg = 0.01 * np.sum(weights_arr**2)
        
        return loss + l2_reg
    
    # 约束条件：权重和为1
    constraints = [
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}
    ]
    
    # 边界条件
    bounds = []
    for i in range(X.shape[1]):
        if i == 0:  # BERT权重限制
            bounds.append((0.0, bert_weight_max))
        else:
            bounds.append((0.0, 1.0))
    
    # 初始化权重
    initial_weights = np.ones(X.shape[1]) / X.shape[1]
    if bert_weight_max < 1.0:
        initial_weights[0] = bert_weight_max / 2
        remaining_weight = 1.0 - initial_weights[0]
        initial_weights[1:] = remaining_weight / (X.shape[1] - 1)
    
    try:
        result = minimize(
            objective, 
            initial_weights, 
            method='SLSQP', 
            bounds=bounds, 
            constraints=constraints,
            options={'maxiter': 1000, 'ftol': 1e-9}
        )
        
        if result.success:
            weights = result.x
        else:
            print(f"优化未收敛: {result.message}")
            weights = initial_weights
            
    except Exception as e:
        print(f"优化失败: {e}")
        weights = initial_weights
    
    # 确保权重有效性
    weights = np.maximum(weights, 0)
    
    # 确保BERT权重不超过限制（归一化前先限制）
    if bert_weight_max < 1.0 and len(weights) > 0:
        if weights[0] > bert_weight_max:
            weights[0] = bert_weight_max
    
    # 归一化权重（确保权重和为1）
    if np.sum(weights) > 0:
        weights = weights / np.sum(weights)
    else:
        weights = np.ones(X.shape[1]) / X.shape[1]
    
    # 归一化后再次确保BERT权重不超过限制
    # 如果BERT权重超过限制，需要重新分配权重
    if bert_weight_max < 1.0 and len(weights) > 0 and weights[0] > bert_weight_max:
        # 将BERT权重限制为最大值
        weights[0] = bert_weight_max
        # 将剩余权重分配给其他模型
        remaining_weight = 1.0 - bert_weight_max
        if remaining_weight > 0 and len(weights) > 1:
            other_weights = weights[1:]
            if np.sum(other_weights) > 0:
                # 按比例重新分配剩余权重
                weights[1:] = other_weights / np.sum(other_weights) * remaining_weight
            else:
                # 如果其他权重都是0，平均分配
                weights[1:] = remaining_weight / (len(weights) - 1)
        # 确保权重和正好为1（处理浮点误差）
        weights = weights / np.sum(weights)
    
    # 验证BERT权重限制
    if bert_weight_max < 1.0 and len(weights) > 0:
        if weights[0] > bert_weight_max + 1e-6:  # 允许小的浮点误差
            print(f"警告: BERT权重 {weights[0]:.6f} 超过了限制 {bert_weight_max}")
        else:
            print(f"BERT权重已正确限制: {weights[0]:.6f} <= {bert_weight_max}")
    
    # 优化阈值 - 使用更精细的搜索
    probs_clean = X_clean @ weights
    probs_clean = np.clip(probs_clean, 0, 1)
    
    best_threshold = 0.5
    best_f1 = -1
    
    for t in np.linspace(0.05, 0.95, 91):  # 更精细的搜索
        preds = (probs_clean >= t).astype(int)
        try:
            f1 = f1_score(y_clean, preds, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = t
        except:
            continue
    
    # 计算最终指标
    final_probs = X @ weights
    final_probs = np.clip(final_probs, 0, 1)
    final_preds = (final_probs >= best_threshold).astype(int)
    final_metrics = compute_metrics(y, final_preds)
    
    return weights, best_threshold, final_metrics



def greedy_simple(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float, Dict[str, float]]:
    """改进版贪心前向选择算法"""
    if X.shape[0] == 0 or X.shape[1] == 0:
        return np.array([]), 0.5, {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "valid_samples": 0, "confusion_matrix": [[0, 0], [0, 0]]}
    
    # 过滤NaN值
    valid_mask = ~np.isnan(y)
    if valid_mask.sum() == 0:
        return np.array([]), 0.5, {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "valid_samples": 0, "confusion_matrix": [[0, 0], [0, 0]]}
    
    X_clean = X[valid_mask]
    y_clean = y[valid_mask]
    n_features = X.shape[1]
    
    if len(np.unique(y_clean)) == 1:
        weights = np.ones(n_features) / n_features
        return weights, 0.5, {"accuracy": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0, "valid_samples": len(y_clean), "confusion_matrix": [[len(y_clean), 0], [0, 0]] if y_clean[0] == 0 else [[0, 0], [0, len(y_clean)]]}
    
    def evaluate_feature_combination(selected_indices, weights_for_selected):
        """评估特征组合的性能"""
        if len(selected_indices) == 0:
            return 0.0, 0.5
        
        # 计算加权概率
        if len(selected_indices) == 1:
            probs = X_clean[:, selected_indices[0]]
        else:
            probs = np.average(X_clean[:, selected_indices], axis=1, weights=weights_for_selected)
        
        # 寻找最优阈值
        best_f1 = -1
        best_threshold = 0.5
        
        for threshold in np.linspace(0.1, 0.9, 17):
            preds = (probs >= threshold).astype(int)
            try:
                f1 = f1_score(y_clean, preds, zero_division=0)
                if f1 > best_f1:
                    best_f1 = f1
                    best_threshold = threshold
            except:
                continue
        
        return best_f1, best_threshold
    
    def optimize_weights_for_features(selected_indices):
        """为选定特征优化权重"""
        if len(selected_indices) <= 1:
            return [1.0], 0.5, 0.0
        
        best_weights = None
        best_f1 = -1
        best_threshold = 0.5
        
        # 简化的权重搜索：只考虑几个关键权重分配
        weight_combinations = [
            [1.0] + [0.0] * (len(selected_indices) - 1),  # 只用第一个
            [0.0] * (len(selected_indices) - 1) + [1.0],  # 只用最后一个
        ]
        
        # 添加等权重
        equal_weight = 1.0 / len(selected_indices)
        weight_combinations.append([equal_weight] * len(selected_indices))
        
        # 添加一些不等权重分配
        if len(selected_indices) == 2:
            weight_combinations.extend([
                [0.7, 0.3],
                [0.3, 0.7],
                [0.8, 0.2],
                [0.2, 0.8],
            ])
        elif len(selected_indices) == 3:
            weight_combinations.extend([
                [0.5, 0.3, 0.2],
                [0.6, 0.2, 0.2],
                [0.4, 0.4, 0.2],
            ])
        
        for weights in weight_combinations:
            f1_score_val, threshold = evaluate_feature_combination(selected_indices, weights)
            if f1_score_val > best_f1:
                best_f1 = f1_score_val
                best_weights = weights
                best_threshold = threshold
        
        return best_weights if best_weights else [equal_weight] * len(selected_indices), best_threshold, best_f1
    
    # 贪心前向选择主循环
    selected_features = []
    best_overall_f1 = -1
    best_config = None
    
    print("  开始贪心前向选择...")
    
    for step in range(min(5, n_features)):  # 最多选择5个特征
        print(f"    步骤 {step + 1}: 当前已选择 {len(selected_features)} 个特征")
        
        candidates = [i for i in range(n_features) if i not in selected_features]
        best_step_f1 = -1
        best_candidate = None
        
        # 尝试每个候选特征
        for candidate in candidates:
            trial_selection = selected_features + [candidate]
            weights, threshold, f1_val = optimize_weights_for_features(trial_selection)
            
            if f1_val > best_step_f1:
                best_step_f1 = f1_val
                best_candidate = candidate
                best_config = (trial_selection[:], weights, threshold, f1_val)
        
        # 检查是否有改进
        if best_step_f1 > best_overall_f1:
            print(f"    → 添加特征 {best_candidate}, F1提升: {best_step_f1 - best_overall_f1:.4f}")
            best_overall_f1 = best_step_f1
            selected_features.append(best_candidate)
        else:
            print(f"    → 无改进，停止选择")
            break
    
    # 如果没有选择任何特征，使用所有特征的等权重
    if not selected_features or best_config is None:
        print("    → 回退到等权重策略")
        selected_features = list(range(n_features))
        weights = [1.0 / n_features] * n_features
        threshold = 0.5
        f1_val, threshold = evaluate_feature_combination(selected_features, weights)
        best_config = (selected_features, weights, threshold, f1_val)
    
    # 构建最终权重向量
    final_weights = np.zeros(n_features)
    selected_indices, selected_weights, final_threshold, final_f1 = best_config
    
    for i, idx in enumerate(selected_indices):
        if i < len(selected_weights):
            final_weights[idx] = selected_weights[i]
    
    print(f"  贪心选择完成: 选择了 {len([w for w in final_weights if w > 0])} 个特征")
    
    # 计算最终指标（在完整数据集上）
    final_probs = X @ final_weights
    final_probs = np.clip(final_probs, 0, 1)
    final_preds = (final_probs >= final_threshold).astype(int)
    final_metrics = compute_metrics(y, final_preds)
    
    return final_weights, final_threshold, final_metrics

def stacking_optimization_simple(X: np.ndarray, y: np.ndarray, bert_weight_max: float) -> Tuple[np.ndarray, float, Dict[str, float]]:
    """改进版Stacking算法 - 使用交叉验证防止数据泄露"""
    if X.shape[0] == 0 or X.shape[1] == 0:
        return np.array([]), 0.5, {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "valid_samples": 0, "confusion_matrix": [[0, 0], [0, 0]]}
    
    # 过滤NaN值
    valid_mask = ~np.isnan(y)
    if valid_mask.sum() == 0:
        return np.array([]), 0.5, {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "valid_samples": 0, "confusion_matrix": [[0, 0], [0, 0]]}
    
    X_clean = X[valid_mask]
    y_clean = y[valid_mask]
    
    if len(np.unique(y_clean)) == 1:
        weights = np.ones(X.shape[1]) / X.shape[1]
        single_class = np.unique(y_clean)[0]
        cm = [[len(y_clean), 0], [0, 0]] if single_class == 0 else [[0, 0], [0, len(y_clean)]]
        return weights, 0.5, {"accuracy": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0, "valid_samples": len(y_clean), "confusion_matrix": cm}
    
    print("  开始Stacking优化...")
    
    # 只在有效样本上进行CV
    y_valid = y_clean.astype(int)
    n_splits = min(5, len(np.unique(y_valid)))  # 确保每个fold都有足够的样本
    
    # 交叉验证生成out-of-fold预测
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_predictions = np.zeros((len(y_valid), X.shape[1]))
    
    print(f"    使用 {n_splits}-fold 交叉验证生成out-of-fold预测...")
    
    fold_count = 0
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_clean, y_valid)):
        fold_count += 1
        X_train_fold, X_val_fold = X_clean[train_idx], X_clean[val_idx]
        y_train_fold = y_valid[train_idx]
        
        # 对每个基模型，训练一个简单的校准器
        for model_idx in range(X.shape[1]):
            try:
                # 检查训练数据是否有变化
                if len(np.unique(y_train_fold)) < 2:
                    # 如果训练集只有一个类别，直接使用原始概率
                    oof_predictions[val_idx, model_idx] = X_val_fold[:, model_idx]
                    continue
                
                # 使用单个特征训练逻辑回归作为校准器
                calibrator = LogisticRegression(max_iter=1000, solver="lbfgs", random_state=42)
                X_single = X_train_fold[:, model_idx].reshape(-1, 1)
                
                # 添加小的随机噪声避免数值问题
                X_single_noisy = X_single + np.random.normal(0, 1e-6, X_single.shape)
                
                calibrator.fit(X_single_noisy, y_train_fold)
                
                # 预测验证集
                X_val_single = X_val_fold[:, model_idx].reshape(-1, 1)
                oof_predictions[val_idx, model_idx] = calibrator.predict_proba(X_val_single)[:, 1]
                
            except Exception as e:
                # 如果训练失败，直接使用原始概率
                oof_predictions[val_idx, model_idx] = X_val_fold[:, model_idx]
    
    print(f"    完成 {fold_count} fold交叉验证")
    
    # 在out-of-fold预测上训练元学习器
    try:
        print("    训练元学习器...")
        meta_learner = LogisticRegression(max_iter=1000, solver="lbfgs", random_state=42)
        
        # 添加正则化以防止过拟合
        meta_learner.C = 0.1  # 增加正则化强度
        
        # 检查oof_predictions的质量
        if np.any(np.isnan(oof_predictions)) or np.any(np.isinf(oof_predictions)):
            print("    警告: out-of-fold预测包含NaN或Inf，使用原始特征")
            oof_predictions = np.nan_to_num(oof_predictions, nan=0.5, posinf=1.0, neginf=0.0)
        
        meta_learner.fit(oof_predictions, y_valid)
        
        print("    元学习器训练成功")
        
        # 为了部署，需要训练基模型校准器在全数据上
        print("    训练全数据校准器...")
        base_calibrators = []
        for model_idx in range(X.shape[1]):
            try:
                if len(np.unique(y_valid)) < 2:
                    base_calibrators.append(None)
                    continue
                    
                calibrator = LogisticRegression(max_iter=1000, solver="lbfgs", random_state=42)
                X_single = X_clean[:, model_idx].reshape(-1, 1)
                
                # 添加小的随机噪声
                X_single_noisy = X_single + np.random.normal(0, 1e-6, X_single.shape)
                
                calibrator.fit(X_single_noisy, y_valid)
                base_calibrators.append(calibrator)
            except Exception as e:
                print(f"      模型 {model_idx} 校准器训练失败: {e}")
                base_calibrators.append(None)
        
        # 生成全数据的概率预测
        calibrated_probs = np.zeros((len(y), X.shape[1]))
        for model_idx, calibrator in enumerate(base_calibrators):
            if calibrator is not None:
                try:
                    X_single = X[:, model_idx].reshape(-1, 1)
                    calibrated_probs[:, model_idx] = calibrator.predict_proba(X_single)[:, 1]
                except Exception as e:
                    calibrated_probs[:, model_idx] = X[:, model_idx]
            else:
                calibrated_probs[:, model_idx] = X[:, model_idx]
        
        # 使用元学习器预测最终概率
        try:
            prob_full = meta_learner.predict_proba(calibrated_probs)[:, 1]
        except Exception as e:
            print(f"    元学习器预测失败: {e}，使用平均值")
            prob_full = np.mean(calibrated_probs, axis=1)
        
        # 获取元学习器的系数作为权重
        try:
            coefficients = meta_learner.coef_[0]
            print(f"    元学习器系数: {coefficients}")
        except:
            coefficients = np.ones(X.shape[1]) / X.shape[1]
        
        # 应用BERT权重限制
        if bert_weight_max < 1.0 and len(coefficients) > 0:
            total_abs_coef = np.sum(np.abs(coefficients))
            if total_abs_coef > 0 and abs(coefficients[0]) > bert_weight_max * total_abs_coef:
                coefficients[0] = bert_weight_max * total_abs_coef * np.sign(coefficients[0])
                print(f"    应用BERT权重限制: {coefficients[0]}")
        
        # 转换为权重（取绝对值并归一化）
        weights = np.abs(coefficients)
        if np.sum(weights) > 0:
            weights = weights / np.sum(weights)
        else:
            weights = np.ones(X.shape[1]) / X.shape[1]
        
        # 确保BERT权重不超过限制（归一化后再次检查）
        if bert_weight_max < 1.0 and len(weights) > 0 and weights[0] > bert_weight_max:
            # 将BERT权重限制为最大值
            weights[0] = bert_weight_max
            # 将剩余权重分配给其他模型
            remaining_weight = 1.0 - bert_weight_max
            if remaining_weight > 0 and len(weights) > 1:
                other_weights = weights[1:]
                if np.sum(other_weights) > 0:
                    # 按比例重新分配剩余权重
                    weights[1:] = other_weights / np.sum(other_weights) * remaining_weight
                else:
                    # 如果其他权重都是0，平均分配
                    weights[1:] = remaining_weight / (len(weights) - 1)
            # 确保权重和正好为1（处理浮点误差）
            weights = weights / np.sum(weights)
        
        print(f"    最终权重: {weights}")
        print(f"    BERT权重: {weights[0]:.4f} (限制: <= {bert_weight_max})")
        
    except Exception as e:
        print(f"    元学习器训练失败: {e}")
        # 回退到简单平均
        prob_full = np.mean(X, axis=1)
        weights = np.ones(X.shape[1]) / X.shape[1]
    
    # 使用out-of-fold预测进行阈值搜索
    try:
        if 'meta_learner' in locals() and meta_learner is not None:
            oof_ensemble = meta_learner.predict_proba(oof_predictions)[:, 1]
        else:
            oof_ensemble = np.mean(oof_predictions, axis=1)
    except Exception as e:
        print(f"    OOF集成预测失败: {e}")
        oof_ensemble = np.mean(oof_predictions, axis=1)
    
    # 优化阈值
    print("    优化分类阈值...")
    best_threshold = 0.5
    best_f1 = -1
    
    for t in np.linspace(0.05, 0.95, 91):
        preds = (oof_ensemble >= t).astype(int)
        try:
            f1 = f1_score(y_valid, preds, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = t
        except:
            continue
    
    print(f"    最优阈值: {best_threshold:.3f}, OOF F1: {best_f1:.4f}")
    
    # 计算最终指标
    final_probs = X @ weights
    final_probs = np.clip(final_probs, 0, 1)
    final_preds = (final_probs >= best_threshold).astype(int)
    final_metrics = compute_metrics(y, final_preds)
    
    print("  Stacking优化完成")
    
    return weights, best_threshold, final_metrics

if __name__ == "__main__":
    test_optimization_methods()

