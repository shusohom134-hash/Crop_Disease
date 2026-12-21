# AI Performance Evaluation and Improvement Framework (Week 3)

Project: Early Leaf-Disease Classification and Severity Grading for Smallholder Crops
Name: Sohom Dutta (BTECH/CSE-AIML/25/072)
College: MCKV Institute of Engineering (MAKAUT)

### About This Repository
This repository contains my Week 3 internship deliverable along with a modular Python evaluation and benchmarking toolkit for our smallholder crop leaf-disease detection pipeline (dual-head ConvNeXt-Tiny and MobileNetV3-Large).

While Week 2 focused on architecture design and training setup, Week 3 focuses on measuring real-world performance beyond basic top-1 accuracy—specifically looking at field vs. lab domain shift, minority-class recall, ordinal severity MAE, confidence calibration, and mobile INT8 inference speed.

### Repository Structure
- configs/eval_config.yaml — Evaluation thresholds, class names, perturbation settings, and regression gates.
- src/metrics.py — Computes Field Macro F1, high-consequence blight recall, ordinal severity MAE, and Expected Calibration Error (ECE).
- src/evaluate.py — Runs domain-weighted holdout evaluation (Field vs. Lab split) and synthetic weather/blur stress tests.
- src/error_analysis.py — Slices confusion pairs, identifies low-confidence or misclassified samples, and checks model calibration.
- src/calibrate_and_export.py — Applies post-training temperature scaling and benchmarks FP32 vs. INT8 ONNX inference latency.
- requirements.txt — Python dependencies needed to run the evaluation scripts.
- reports/ — Folder for storing generated JSON scorecards and the Week 3 DOCX report.

### Quick Start
1. Install dependencies:
   pip install -r requirements.txt

2. Run the evaluation and synthetic stress benchmark (supports demo simulation mode out of the box):
   python src/evaluate.py --config configs/eval_config.yaml --demo

3. Run error diagnostics and calibration check:
   python src/error_analysis.py --config configs/eval_config.yaml --demo

4. Run temperature scaling and ONNX latency benchmark:
   python src/calibrate_and_export.py --demo

### Deliverable Document
Upload Week3_AI_Performance_Evaluation_and_Improvement_Framework.docx into the reports/ folder or root directory when pushing to GitHub.
