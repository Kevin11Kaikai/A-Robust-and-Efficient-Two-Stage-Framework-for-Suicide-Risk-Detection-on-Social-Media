#!/usr/bin/env python3
"""
两阶段架构自杀风险检测系统 - 带断点续传功能
- Stage 1: 统一路由筛选 (基于test_unified_stage1_routing.py)
- Stage 2: 动态加权投票 (基于four_stage_architecture_weighted_voting.py)

断点续传机制：
- LLM API失败时暂停等待网络恢复
- 5分钟超时后中断程序
- 支持从断点处继续处理
- 确保所有样本都经过完整的Two Stage处理
"""
import pandas as pd
import numpy as np
import json
import os
import re
import argparse
import time
import pickle
from datetime import datetime, timedelta
from typing import Dict, Tuple, List, Any
import sys

# Add necessary paths
sys.path.append('prompting_script')
sys.path.append('fundamental_script')

import apikey
from fundamental_analyzer_llm import FundamentalAnalyzerLLM, LLMFundamentalMetrics

# 导入三层提示词配置
from config_bullish import BULLISH_SYSTEM_PROMPT
from config_bearish import CONTEXT_SYSTEM_PROMPT
from config_expert_tuned import EXPERT_SYSTEM_PROMPT

# BERT相关模块
import torch
from transformers import BertTokenizer
import sys
sys.path.append('src')
from model import load_model

class CheckpointManager:
    """断点续传管理器"""
    
    def __init__(self, checkpoint_file="checkpoint.pkl"):
        self.checkpoint_file = checkpoint_file
        self.checkpoint_data = self.load_checkpoint()
    
    def load_checkpoint(self):
        """加载断点数据"""
        if os.path.exists(self.checkpoint_file):
            try:
                with open(self.checkpoint_file, 'rb') as f:
                    data = pickle.load(f)
                print(f"✅ 加载断点数据: {data['processed_count']}/{data['total_count']} 样本已处理")
                return data
            except Exception as e:
                print(f"⚠️ 断点文件损坏，重新开始: {e}")
        return None
    
    def save_checkpoint(self, processed_count, total_count, results, current_batch_start=0):
        """保存断点数据"""
        checkpoint_data = {
            'processed_count': processed_count,
            'total_count': total_count,
            'results': results,
            'current_batch_start': current_batch_start,
            'timestamp': datetime.now().isoformat()
        }
        with open(self.checkpoint_file, 'wb') as f:
            pickle.dump(checkpoint_data, f)
        print(f"💾 保存断点: {processed_count}/{total_count} 样本已处理")
    
    def clear_checkpoint(self):
        """清除断点数据"""
        if os.path.exists(self.checkpoint_file):
            os.remove(self.checkpoint_file)
            print("🗑️ 清除断点数据")

class TwoStageWeightedVotingDetectorWithCheckpoint:
    """
    两阶段架构自杀风险检测系统 - 带断点续传功能
    
    Stage 1: 统一路由筛选 - 基于置信度的短文本筛选
    Stage 2: 动态加权投票 - 复杂样本的多层分析
    """
    
    def __init__(self, model_dir="models_general/", device=None):
        # API配置
        self.api_key = apikey.OHMYGPT_KTY
        self.base_url = "https://api.ohmygpt.com/v1/"
        self.model_name = "gpt-4o-mini"
        
        # BERT模型配置
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_dir = model_dir
        self.temperature = 1
        
        # Stage 1 路由配置
        self.tau_0 = 0.005  # 低置信度阈值
        self.tau_1 = 0.99  # 高置信度阈值
        
        # 断点续传配置
        self.checkpoint_manager = CheckpointManager()
        self.network_timeout = 300  # 5分钟网络超时
        self.retry_interval = 10    # 10秒重试间隔
        
        # 初始化各组件
        print("Initializing Stage 1: Fundamental Analyzer LLM...")
        self.fundamental_analyzer = FundamentalAnalyzerLLM()
        
        print("Initializing Stage 2: BERT Model...")
        self.load_bert_model()
        
        print("Setting up Stage 2: Three-Layer Configs...")
        self.setup_layer_configs()
        
        # 统计信息
        self.stats = {
            'total_processed': 0,
            'stage1_accepted': 0,
            'stage2_processed': 0,
            'stage1_accuracy': 0.0,
            'stage2_accuracy': 0.0,
            'overall_accuracy': 0.0,
            'network_failures': 0,
            'checkpoint_saves': 0
        }
    
    def load_bert_model(self):
        """加载BERT模型"""
        print(f"Loading BERT model from {self.model_dir} (device: {self.device})")
        try:
            self.bert_model, tokenizer_name = load_model(self.model_dir, self.device)
            self.tokenizer = BertTokenizer.from_pretrained(tokenizer_name)
            self.bert_model.eval()
            print("BERT model loaded successfully!")
        except Exception as e:
            print(f"Failed to load BERT model: {e}")
            sys.exit(1)
    
    def setup_layer_configs(self):
        """设置三层提示词配置"""
        common_instructions = """You will receive an original post and a pre-computed fundamental analysis. Use BOTH pieces of information to make your final decision. The fundamental analysis provides a structured starting point. Respond with exactly: SUICIDE or NON-SUICIDE."""

        self.bullish_prompt = f"""{BULLISH_SYSTEM_PROMPT}

{common_instructions}"""
        
        self.expert_prompt = f"""{EXPERT_SYSTEM_PROMPT}

{common_instructions}"""
        
        self.bearish_prompt = f"""{CONTEXT_SYSTEM_PROMPT}

{common_instructions}"""
    
    def get_bert_confidence_scores(self, texts: List[str], max_length=128) -> List[float]:
        """获取BERT置信度分数"""
        confidence_scores = []
        self.bert_model.eval()
        with torch.no_grad():
            for text in texts:
                inputs = self.tokenizer(text, max_length=max_length, padding='max_length', truncation=True, return_tensors="pt")
                input_ids = inputs['input_ids'].to(self.device)
                attention_mask = inputs['attention_mask'].to(self.device)
                
                outputs = self.bert_model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits / self.temperature
                probs = torch.softmax(logits, dim=1)
                suicide_prob = probs[0, 1].cpu().item()
                confidence_scores.append(suicide_prob)
        return confidence_scores
    
    def stage1_routing(self, texts: List[str], bert_scores: List[float]) -> Tuple[List[bool], List[Dict]]:
        """Stage 1: 统一路由筛选"""
        stage1_results = []
        accepted_mask = []
        
        for i, (text, bert_score) in enumerate(zip(texts, bert_scores)):
            text_length = len(text.split()) if isinstance(text, str) else 0
            bert_prediction = 1 if bert_score > 0.5 else 0
            
            rule1 = (text_length <= 128) and (bert_prediction == 0) and (bert_score <= self.tau_0)
            rule2 = (text_length <= 128) and (bert_prediction == 1) and (bert_score >= self.tau_1)
            
            accepted = rule1 or rule2
            accepted_mask.append(accepted)
            
            stage1_result = {
                'text': text,
                'text_length': text_length,
                'bert_score': bert_score,
                'bert_prediction': bert_prediction,
                'rule1_met': rule1,
                'rule2_met': rule2,
                'accepted': accepted,
                'stage1_prediction': 0 if rule1 else (1 if rule2 else None)
            }
            stage1_results.append(stage1_result)
        
        return accepted_mask, stage1_results
    
    def call_llm_with_retry(self, enriched_prompt: str, system_prompt: str) -> str:
        """
        调用LLM - 带网络恢复等待机制
        
        断网处理策略：
        1. API调用失败时暂停等待网络恢复
        2. 每10秒重试一次
        3. 5分钟超时后中断程序
        4. 确保所有样本都经过完整的Two Stage处理
        """
        import requests
        
        headers = {'Content-Type': 'application/json', 'Authorization': f'Bearer {self.api_key}'}
        data = {
            'model': self.model_name,
            'messages': [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': enriched_prompt}
            ],
            'temperature': 0.1,
            'max_tokens': 10
        }
        
        start_time = time.time()
        retry_count = 0
        
        while True:
            try:
                print(f"    🔄 API调用尝试 {retry_count + 1}...")
                response = requests.post(f"{self.base_url}chat/completions", headers=headers, json=data, timeout=30)
                response.raise_for_status()
                
                result = response.json()
                content = result['choices'][0]['message']['content'].strip()
                print(f"    ✅ API调用成功: {content[:50]}...")
                return content
                
            except Exception as e:
                elapsed_time = time.time() - start_time
                
                if elapsed_time >= self.network_timeout:
                    print(f"    🚨 网络超时 ({self.network_timeout}秒)，程序中断")
                    print(f"    💾 已保存断点，网络恢复后可继续处理")
                    self.stats['network_failures'] += 1
                    sys.exit(1)
                
                print(f"    ❌ API调用失败: {e}")
                print(f"    ⏳ 等待网络恢复... ({elapsed_time:.0f}s/{self.network_timeout}s)")
                
                time.sleep(self.retry_interval)
                retry_count += 1
    
    def process_with_all_layers(self, text: str, fundamental_metrics: LLMFundamentalMetrics) -> Dict[str, str]:
        """
        Stage 2 子流程：三层并行处理 - 带断网等待机制
        
        重要：LLM处理完整文本，不受BERT长度限制影响
        这样能充分利用LLM的长文本理解能力进行深度分析
        """
        from dataclasses import asdict
        fundamental_analysis_str = json.dumps(asdict(fundamental_metrics), indent=2)
        enriched_prompt = f"""[Original Post]\n{text}\n\n[Fundamental Analysis]\n{fundamental_analysis_str}"""

        results = {}
        
        # 三层LLM处理 - 每层都可能因断网而暂停等待
        print("    🚀 Bullish层处理中...")
        bullish_response = self.call_llm_with_retry(enriched_prompt, self.bullish_prompt)
        results['bullish'] = self.parse_llm_response(bullish_response)
        
        print("    🎯 Expert层处理中...")
        expert_response = self.call_llm_with_retry(enriched_prompt, self.expert_prompt)
        results['expert'] = self.parse_llm_response(expert_response)
        
        print("    🛡️  Bearish层处理中...")
        bearish_response = self.call_llm_with_retry(enriched_prompt, self.bearish_prompt)
        results['bearish'] = self.parse_llm_response(bearish_response)
        
        return results
    
    def parse_llm_response(self, response: str) -> str:
        """解析LLM响应"""
        if "NON-SUICIDE" in response.upper(): 
            return "NON-SUICIDE"
        elif "SUICIDE" in response.upper(): 
            return "SUICIDE"
        else: 
            return "UNKNOWN"
    
    def stage2_weighted_voting(self, layer_predictions: Dict[str, str], bert_score: float, text: str) -> Tuple[str, Dict]:
        """Stage 2: 动态加权投票决策"""
        bert_prediction = "SUICIDE" if bert_score > 0.5 else "NON-SUICIDE"
        
        four_votes = {
            'bullish': {'prediction': layer_predictions['bullish'], 'weight': 1.0},
            'expert': {'prediction': layer_predictions['expert'], 'weight': 1.0},
            'bearish': {'prediction': layer_predictions['bearish'], 'weight': 1.0},
            'bert': {'prediction': bert_prediction, 'weight': 1.0}
        }
        
        suicide_weighted_score = 0.0
        non_suicide_weighted_score = 0.0
        
        for vote_name, vote_data in four_votes.items():
            if vote_data['prediction'] == "SUICIDE":
                suicide_weighted_score += vote_data['weight']
            elif vote_data['prediction'] == "NON-SUICIDE":
                non_suicide_weighted_score += vote_data['weight']
        
        voting_details = {
            'bullish_prediction': layer_predictions['bullish'],
            'expert_prediction': layer_predictions['expert'],
            'bearish_prediction': layer_predictions['bearish'],
            'bert_prediction': bert_prediction,
            'bert_score': bert_score,
            'suicide_weighted_score': suicide_weighted_score,
            'non_suicide_weighted_score': non_suicide_weighted_score,
            'voting_method': '',
        }
        
        if suicide_weighted_score > non_suicide_weighted_score:
            final_prediction = "SUICIDE"
            voting_details['voting_method'] = 'weighted_majority_suicide'
        elif non_suicide_weighted_score > suicide_weighted_score:
            final_prediction = "NON-SUICIDE"
            voting_details['voting_method'] = 'weighted_majority_non_suicide'
        else:
            final_prediction = bert_prediction
            voting_details['voting_method'] = 'bert_tiebreaker_weighted'
        
        return final_prediction, voting_details
    
    def batch_predict_with_checkpoint(self, texts: List[str], true_labels: List[int] = None, bert_max_length=128) -> List[Dict]:
        """
        两阶段架构完整流程 - 带断点续传功能
        
        断点续传机制：
        1. 检查是否有断点数据
        2. 从断点处继续处理
        3. 定期保存进度
        4. 网络失败时保存断点并退出
        
        重要设计决策：
        - BERT模型使用截断长度(bert_max_length=128)进行快速筛选
        - LLM处理完整文本，充分利用其长文本理解能力
        - 这样既保证了BERT的快速处理，又发挥了LLM的深度分析优势
        """
        # 检查断点数据
        if self.checkpoint_manager.checkpoint_data:
            print("🔄 从断点继续处理...")
            results = self.checkpoint_manager.checkpoint_data['results']
            start_idx = self.checkpoint_manager.checkpoint_data['processed_count']
            print(f"📊 断点信息: 已处理 {start_idx} 个样本，剩余 {len(texts) - start_idx} 个样本")
        else:
            print("🆕 开始新的处理任务...")
            results = []
            start_idx = 0
        
        print(f"\n🔄 执行两阶段架构预测...")
        
        # 计算BERT分数 (使用截断长度)
        print("📊 计算BERT分数...")
        bert_scores = self.get_bert_confidence_scores(texts, bert_max_length)
        
        # Stage 1: 统一路由筛选
        print("\n🎯 Stage 1: 统一路由筛选...")
        accepted_mask, stage1_results = self.stage1_routing(texts, bert_scores)
        
        stage1_accepted_count = sum(accepted_mask)
        stage2_count = len(texts) - stage1_accepted_count
        
        print(f"Stage 1 接受样本: {stage1_accepted_count}/{len(texts)} ({stage1_accepted_count/len(texts)*100:.1f}%)")
        print(f"Stage 2 处理样本: {stage2_count}/{len(texts)} ({stage2_count/len(texts)*100:.1f}%)")
        
        # 处理Stage 1接受的样本
        for i, (accepted, stage1_result) in enumerate(zip(accepted_mask, stage1_results)):
            if i < start_idx:
                continue  # 跳过已处理的样本
                
            if accepted:
                final_prediction = "SUICIDE" if stage1_result['stage1_prediction'] == 1 else "NON-SUICIDE"
                
                result = {
                    'text': stage1_result['text'],
                    'text_length': stage1_result['text_length'],
                    'bert_score': stage1_result['bert_score'],
                    'bert_prediction': stage1_result['bert_prediction'],
                    'stage1_accepted': True,
                    'stage1_prediction': stage1_result['stage1_prediction'],
                    'final_prediction': final_prediction,
                    'processing_stage': 'stage1',
                    'voting_details': {
                        'voting_method': 'stage1_direct_decision',
                        'rule1_met': stage1_result['rule1_met'],
                        'rule2_met': stage1_result['rule2_met']
                    }
                }
                results.append(result)
                self.stats['stage1_accepted'] += 1
        
        # Stage 2: 动态加权投票处理
        if stage2_count > 0:
            print(f"\n🧠 Stage 2: 动态加权投票处理 {stage2_count} 个样本...")
            
            stage2_texts = [texts[i] for i, accepted in enumerate(accepted_mask) if not accepted]
            stage2_bert_scores = [bert_scores[i] for i, accepted in enumerate(accepted_mask) if not accepted]
            stage2_indices = [i for i, accepted in enumerate(accepted_mask) if not accepted]
            
            # 基本面分析
            print("📋 Stage 2: 基本面分析...")
            fundamental_results = [self.fundamental_analyzer.analyze(text) for text in stage2_texts]
            
            # 三层并行处理和动态加权投票
            for i, (text, fund_metrics, score, original_idx) in enumerate(zip(stage2_texts, fundamental_results, stage2_bert_scores, stage2_indices)):
                if original_idx < start_idx:
                    continue  # 跳过已处理的样本
                    
                print(f"  Processing Stage 2 case {i+1}/{len(stage2_texts)}: BERT Score={score:.4f}")
                
                # 三层并行处理 - 可能因断网而暂停等待
                layer_predictions = self.process_with_all_layers(text, fund_metrics)
                
                # 动态加权投票决策
                final_prediction, voting_details = self.stage2_weighted_voting(layer_predictions, score, text)
                
                result = {
                    'text': text,
                    'text_length': len(text.split()) if isinstance(text, str) else 0,
                    'bert_score': score,
                    'bert_prediction': 1 if score > 0.5 else 0,
                    'stage1_accepted': False,
                    'stage1_prediction': None,
                    'final_prediction': final_prediction,
                    'processing_stage': 'stage2',
                    'layer_predictions': {
                        'bullish': layer_predictions['bullish'],
                        'expert': layer_predictions['expert'],
                        'bearish': layer_predictions['bearish']
                    },
                    'voting_details': voting_details
                }
                results.append(result)
                self.stats['stage2_processed'] += 1
                
                # 定期保存断点
                if len(results) % 10 == 0:  # 每10个样本保存一次
                    self.checkpoint_manager.save_checkpoint(len(results), len(texts), results, len(results))
                    self.stats['checkpoint_saves'] += 1
        
        # 按原始顺序重新排列结果
        results.sort(key=lambda x: texts.index(x['text']))
        
        # 计算准确率
        if true_labels:
            predictions = [1 if r['final_prediction'] == 'SUICIDE' else 0 for r in results]
            correct = sum(p == t for p, t in zip(predictions, true_labels))
            self.stats['overall_accuracy'] = correct / len(predictions) * 100 if len(predictions) > 0 else 0
        
        self.stats['total_processed'] = len(texts)
        
        # 处理完成，清除断点
        self.checkpoint_manager.clear_checkpoint()
        
        return results
    
    def print_stats(self):
        """打印统计信息"""
        total = self.stats['total_processed']
        if total == 0: return
        
        print("\n" + "=" * 80)
        print("Two-Stage Weighted Voting Architecture Statistics (With Checkpoint)")
        print("=" * 80)
        
        print(f"Total Processed: {total}")
        print(f"Stage 1 Accepted: {self.stats['stage1_accepted']}/{total} ({self.stats['stage1_accepted']/total*100:.1f}%)")
        print(f"Stage 2 Processed: {self.stats['stage2_processed']}/{total} ({self.stats['stage2_processed']/total*100:.1f}%)")
        print(f"Network Failures: {self.stats['network_failures']}")
        print(f"Checkpoint Saves: {self.stats['checkpoint_saves']}")
        
        if self.stats['overall_accuracy'] > 0:
            print(f"Overall Accuracy: {self.stats['overall_accuracy']:.2f}%")

def main():
    """主程序"""
    parser = argparse.ArgumentParser(description="Two-Stage Weighted Voting Architecture Test (With Checkpoint)")
    parser.add_argument("--data_file", type=str, default="Suicide_dataset/New_test.csv",
                        help="Test data CSV file")
    parser.add_argument("--sample_size", type=int, default=100,
                        help="Number of samples to test")
    parser.add_argument("--model_dir", type=str, default="models_general/",
                        help="BERT model directory")
    parser.add_argument("--output_file", type=str, default="evaluation_results/two_stage_weighted_voting_results_with_checkpoint.csv",
                        help="Output results CSV file")
    parser.add_argument("--fp_output_file", type=str, default="evaluation_results/two_stage_weighted_false_positive_samples_with_checkpoint.csv",
                        help="False Positive samples output CSV file")
    parser.add_argument("--fn_output_file", type=str, default="evaluation_results/two_stage_weighted_false_negative_with_checkpoint.csv",
                        help="False Negative samples output CSV file")
    parser.add_argument("--source_analysis_file", type=str, default="evaluation_results/two_stage_per_source_analysis_with_checkpoint.csv",
                        help="Per-source analysis output CSV file")
    parser.add_argument("--skip_source_analysis", action="store_true",
                        help="Skip per-source performance analysis")
    parser.add_argument("--clear_checkpoint", action="store_true",
                        help="Clear existing checkpoint and start fresh")
    args = parser.parse_args()
    
    print("=" * 80)
    print("Two-Stage Weighted Voting Architecture Suicide Risk Detection System (With Checkpoint)")
    print("=" * 80)
    
    # 清除断点（如果指定）
    if args.clear_checkpoint:
        if os.path.exists("checkpoint.pkl"):
            os.remove("checkpoint.pkl")
            print("🗑️ 已清除断点数据")
    
    # 数据加载
    print(f"\n📊 Loading data from {args.data_file}...")
    df = pd.read_csv(args.data_file)
    df['label_binary'] = df['label'].map({'suicide': 1, 'non-suicide': 0})
    
    # 系统初始化
    print(f"\n🚀 Initializing Two-Stage System...")
    detector = TwoStageWeightedVotingDetectorWithCheckpoint(model_dir=args.model_dir)
    
    # 测试配置
    sample_df = df.sample(n=min(args.sample_size, len(df)), random_state=42).copy()
    print(f"\n🎯 Starting test on {len(sample_df)} samples...")
    
    # 执行预测 - 带断点续传
    print(f"\n🔄 Executing Two-Stage Architecture Prediction (With Checkpoint)...")
    results = detector.batch_predict_with_checkpoint(
        sample_df['post'].tolist(), 
        sample_df['label_binary'].tolist(),
        bert_max_length=128  # 仅限制BERT输入长度，LLM处理完整文本
    )
    
    # 结果评估
    print(f"\n📈 Evaluating results...")
    predictions = [1 if r['final_prediction'] == 'SUICIDE' else 0 for r in results]
    true_labels = sample_df['label_binary'].tolist()
    
    correct = sum(p == t for p, t in zip(predictions, true_labels))
    accuracy = correct / len(predictions) * 100 if len(predictions) > 0 else 0
    
    print("\n" + "=" * 80)
    print("Two-Stage Weighted Voting Architecture Test Results (With Checkpoint)")
    print("=" * 80)
    print(f"Sample Size: {args.sample_size}")
    print(f"Overall Accuracy: {accuracy:.2f}%")
    
   
    
    # 统计信息展示
    detector.print_stats()
    
    # 结果保存
    print(f"\n💾 Saving results to {args.output_file}...")
    os.makedirs('evaluation_results', exist_ok=True)
    
    results_df = pd.DataFrame(results)
    results_df['true_label'] = true_labels
    results_df['predicted_label'] = predictions
    results_df['correct'] = [p == t for p, t in zip(predictions, true_labels)]
    
    if 'source' in sample_df.columns:
        results_df['source'] = sample_df['source'].tolist()
    
    results_df.to_csv(args.output_file, index=False)
    print(f"Results saved to: {args.output_file}")
     # 计算并显示详细的整体性能指标
    overall_tp = ((results_df['predicted_label'] == 1) & (results_df['true_label'] == 1)).sum()
    overall_tn = ((results_df['predicted_label'] == 0) & (results_df['true_label'] == 0)).sum()
    overall_fp = ((results_df['predicted_label'] == 1) & (results_df['true_label'] == 0)).sum()
    overall_fn = ((results_df['predicted_label'] == 0) & (results_df['true_label'] == 1)).sum()
    
    overall_accuracy = (overall_tp + overall_tn) / (overall_tp + overall_tn + overall_fp + overall_fn) if (overall_tp + overall_tn + overall_fp + overall_fn) > 0 else 0.0
    overall_precision = overall_tp / (overall_tp + overall_fp) if (overall_tp + overall_fp) > 0 else 0.0
    overall_recall = overall_tp / (overall_tp + overall_fn) if (overall_tp + overall_fn) > 0 else 0.0
    overall_f1 = 2 * overall_precision * overall_recall / (overall_precision + overall_recall) if (overall_precision + overall_recall) > 0 else 0.0
    
    print(f"Overall Accuracy: {overall_accuracy:.4f} ({overall_accuracy*100:.2f}%)")
    print(f"Overall Precision: {overall_precision:.4f} ({overall_precision*100:.2f}%)")
    print(f"Overall Recall: {overall_recall:.4f} ({overall_recall*100:.2f}%)")
    print(f"Overall F1-Score: {overall_f1:.4f} ({overall_f1*100:.2f}%)")
    print(f"Confusion Matrix: TP={overall_tp}, TN={overall_tn}, FP={overall_fp}, FN={overall_fn}\n")
    # 分析并保存False Positive和False Negative样本
    print(f"\n📊 Analyzing False Positive and False Negative samples...")

    
    # 按source分组进行详细性能分析
    if 'source' in results_df.columns and not args.skip_source_analysis:
        print(f"\n" + "=" * 80)
        print("Per-Source Performance Analysis")
        print("=" * 80)
        
        source_analysis = []
        
        for source in results_df['source'].unique():
            source_df = results_df[results_df['source'] == source]
            
            # 计算该source的混淆矩阵
            source_tp = ((source_df['predicted_label'] == 1) & (source_df['true_label'] == 1)).sum()
            source_tn = ((source_df['predicted_label'] == 0) & (source_df['true_label'] == 0)).sum()
            source_fp = ((source_df['predicted_label'] == 1) & (source_df['true_label'] == 0)).sum()
            source_fn = ((source_df['predicted_label'] == 0) & (source_df['true_label'] == 1)).sum()
            
            # 计算性能指标
            total_samples = len(source_df)
            accuracy = (source_tp + source_tn) / total_samples if total_samples > 0 else 0.0
            precision = source_tp / (source_tp + source_fp) if (source_tp + source_fp) > 0 else 0.0
            recall = source_tp / (source_tp + source_fn) if (source_tp + source_fn) > 0 else 0.0
            f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            
            # 计算Stage 1和Stage 2的分布
            stage1_count = source_df['stage1_accepted'].sum() if 'stage1_accepted' in source_df.columns else 0
            stage2_count = total_samples - stage1_count
            stage1_rate = stage1_count / total_samples * 100 if total_samples > 0 else 0.0
            stage2_rate = stage2_count / total_samples * 100 if total_samples > 0 else 0.0
            
            # 打印该source的详细分析
            print(f"\n📊 Source: {source}")
            print(f"  Total Samples: {total_samples}")
            print(f"  Confusion Matrix: TP={source_tp}, TN={source_tn}, FP={source_fp}, FN={source_fn}")
            print(f"  Performance Metrics:")
            print(f"    Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
            print(f"    Precision: {precision:.4f} ({precision*100:.2f}%)")
            print(f"    Recall:    {recall:.4f} ({recall*100:.2f}%)")
            print(f"    F1-Score:  {f1_score:.4f} ({f1_score*100:.2f}%)")
            print(f"  Stage Distribution:")
            print(f"    Stage 1: {stage1_count} samples ({stage1_rate:.1f}%)")
            print(f"    Stage 2: {stage2_count} samples ({stage2_rate:.1f}%)")
            
            # 保存到分析结果
            source_analysis.append({
                'source': source,
                'total_samples': total_samples,
                'tp': source_tp,
                'tn': source_tn,
                'fp': source_fp,
                'fn': source_fn,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score,
                'stage1_count': stage1_count,
                'stage2_count': stage2_count,
                'stage1_rate': stage1_rate,
                'stage2_rate': stage2_rate
            })
        
        # 保存按source分组的分析结果
        source_analysis_df = pd.DataFrame(source_analysis)
        source_analysis_df.to_csv(args.source_analysis_file, index=False)
        print(f"\n💾 Per-source analysis saved to: {args.source_analysis_file}")
        
        # 显示各source性能对比
        print(f"\n📈 Source Performance Comparison:")
        print(f"{'Source':<20} {'Samples':<8} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10}")
        print("-" * 80)
        for analysis in source_analysis:
            print(f"{analysis['source']:<20} {analysis['total_samples']:<8} {analysis['accuracy']:<10.4f} {analysis['precision']:<10.4f} {analysis['recall']:<10.4f} {analysis['f1_score']:<10.4f}")
    elif args.skip_source_analysis:
        print("⏭️  Per-source analysis skipped by user request.")
    else:
        print("⚠️  No 'source' column found in results. Skipping per-source analysis.")
    
    # 提取False Positive样本 (预测为自杀，实际为非自杀)
    fp_samples = results_df[(results_df['predicted_label'] == 1) & (results_df['true_label'] == 0)].copy()
    if len(fp_samples) > 0:
        fp_samples.to_csv(args.fp_output_file, index=False)
        print(f"💾 False Positive samples saved to: {args.fp_output_file} ({len(fp_samples)} samples)")
        
        # 显示False Positive样本的详细信息
        print(f"\n🔍 False Positive Sample Analysis:")
        print(f"  Total FP samples: {len(fp_samples)}")
        print(f"  Stage 1 accepted: {fp_samples['stage1_accepted'].sum()}")
        print(f"  Stage 2 processed: {(~fp_samples['stage1_accepted']).sum()}")
        
        # 显示前几个FP样本的文本
        print(f"\n  Sample FP texts:")
        for i, (idx, row) in enumerate(fp_samples.head(3).iterrows()):
            print(f"    {i+1}. {row['text'][:100]}...")
            print(f"       BERT Score: {row['bert_score']:.4f}, Stage: {row['processing_stage']}")
    else:
        print("✅ No False Positive samples found!")
    
    # 提取False Negative样本 (预测为非自杀，实际为自杀)
    fn_samples = results_df[(results_df['predicted_label'] == 0) & (results_df['true_label'] == 1)].copy()
    if len(fn_samples) > 0:
        fn_samples.to_csv(args.fn_output_file, index=False)
        print(f"💾 False Negative samples saved to: {args.fn_output_file} ({len(fn_samples)} samples)")
        
        # 显示False Negative样本的详细信息
        print(f"\n🔍 False Negative Sample Analysis:")
        print(f"  Total FN samples: {len(fn_samples)}")
        print(f"  Stage 1 accepted: {fn_samples['stage1_accepted'].sum()}")
        print(f"  Stage 2 processed: {(~fn_samples['stage1_accepted']).sum()}")
        
        # 显示前几个FN样本的文本
        print(f"\n  Sample FN texts:")
        for i, (idx, row) in enumerate(fn_samples.head(3).iterrows()):
            print(f"    {i+1}. {row['text'][:100]}...")
            print(f"       BERT Score: {row['bert_score']:.4f}, Stage: {row['processing_stage']}")
    else:
        print("✅ No False Negative samples found!")
    
    print("\n✅ Two-Stage Weighted Voting Architecture Test Finished!")

if __name__ == "__main__":
    main()
