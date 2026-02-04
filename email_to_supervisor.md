# Email to Supervisor - Dataset Allocation Strategy

**Subject:** Dataset Allocation Strategy for Two-Stage Suicide Risk Detection Architecture

---

Dear [Supervisor's Name],

I hope this email finds you well. I wanted to explain the rationale behind our dataset allocation strategy for the suicide risk detection project, as it's crucial for demonstrating the effectiveness of our proposed Two-Stage Voting Architecture.

## Current Dataset Configuration

We have two primary datasets:

1. **Reddit SuicideWatch Dataset (185,599 samples)**
   - Source: Authentic Reddit posts from r/SuicideWatch
   - Composition: Mixed explicit and implicit suicide expressions
   - Usage: BERT Stage-1 training/validation/testing
   - Characteristics: Real-world data with natural language patterns

2. **LLM-Generated Implicit Suicide Dataset (1,605 samples)**
   - Source: GPT-generated focused on subtle suicide expressions
   - Composition: 100% implicit suicide cases
   - Usage: **Evaluation-only** test set for architecture validation
   - Characteristics: Specifically designed for implicit detection challenges

## Key Design Decision: Why We Don't Mix the Datasets for BERT Training

**Scientific Rationale:**

1. **Avoiding Data Leakage:** The implicit dataset serves as an independent test set to evaluate our architecture's generalization ability. Including it in BERT training would compromise the validity of our evaluation.

2. **Preventing Artificial Overfitting:** LLM-generated data has distinct linguistic patterns. If we include implicit data in BERT training, the model would quickly memorize these patterns and achieve artificially high (near 100%) accuracy, which doesn't reflect real-world performance.

3. **Simulating Real-World Constraints:** In practice, BERT models are typically trained on available datasets (like Reddit data). Our approach tests whether a standard BERT model can handle the nuanced challenge of implicit suicide detection without specialized training.

## Experimental Hypothesis

**Core Thesis:** We hypothesize that BERT trained solely on Reddit mixed data will show **poor performance** on the implicit suicide test set, thereby demonstrating the necessity of our Two-Stage Architecture with specialized LLM voting.

**Expected Results:**
- BERT Stage-1: Good performance on Reddit test set (~85-90% accuracy)
- BERT Stage-1: Poor performance on implicit test set (~60-70% accuracy)
- Two-Stage Architecture: Significant improvement on implicit test set (~80-85% accuracy)

## Academic Contribution

This dataset configuration allows us to make several key contributions:

1. **Gap Identification:** Quantitatively demonstrate the limitations of traditional BERT models on implicit suicide detection
2. **Architecture Validation:** Prove that our multi-perspective LLM voting approach addresses this specific weakness
3. **Realistic Evaluation:** Test our system under conditions that mirror real deployment scenarios

## Alternative Approaches Considered and Rejected

**Mixed Training Approach:** We considered including implicit data in BERT training but rejected it because:
- It would lead to test data leakage
- LLM-generated patterns would cause unrealistic overfitting
- It wouldn't reflect real-world model deployment conditions
- The evaluation would lose its discriminative power

## Conclusion

Our dataset allocation strategy is designed to provide a rigorous evaluation of our Two-Stage Architecture while maintaining scientific integrity. The separation ensures that our implicit suicide detection claims are validated against truly challenging, unseen data patterns.

I believe this approach will strengthen our paper's contribution by demonstrating clear performance gaps that our architecture specifically addresses. I'm happy to discuss this strategy further or address any concerns you might have.

Thank you for your time and guidance.

Best regards,
[Your Name]

---

**Attachments:**
- Dataset statistics summary
- Preliminary BERT baseline results on Reddit data
- Sample implicit suicide cases for context
