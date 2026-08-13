# StructureDiscoverySelf-Instruct

Implementation scripts for the paper *Structure Discovery with Self-Instruct for Web-Sensitive Path Generation*.

This repository contains the code needed to reproduce the core pipeline:
seed-dialog extraction, Self-Instruct dataset generation, SLM fine-tuning,
validation, live HTTP emulation, ablation studies, and the metric-analysis
scripts used to produce the paper's tables and figures.

> **Note:** The repository contains code only. Datasets, model weights, logs,
> and generated results are excluded by `.gitignore` and must be produced by
> running the scripts.

## Repository layout

| Directory / File | Purpose |
|------------------|---------|
| `interactive_url_extractor.py` | Interactive tool to extract URL-generation statistics from validation outputs |
| `url_statistics_extractor.py` | Batch/statistical extraction of URL-generation metrics |
| `update_seclist_wordlist.py` | Download/update wordlists from SecLists |
| `SecList_Web/combine_wordlists.py` | Combine downloaded SecList wordlists into a single list |
| `simple_data_loader.py` | Lightweight dialog data loader used by the training scripts |
| `train_models.py` | Fine-tune individual SLM backbones |
| `train_distributed.py` | Fine-tune several models in parallel across GPUs |
| `main.py` | Modular entry point for distributed Spring validation |
| `validation_modules/` | Modular validation library imported by `main.py` |
| `validate_trained_models.py` | Stand-alone validation of a single trained model |
| `generation_based_accuracy.py` | Compute Methods 1–6 and paper-style precision/recall/F1 |
| `compute_accuracy_summary.py` | Aggregate accuracy summaries across experiments |
| `cross_model_accuracy_analyzer.py` | Cross-model/group-based accuracy analysis |
| `calculate_method_averages.py` | Average per-method metrics across models |
| `avg_urls_by_model_method.py` | Average URLs generated per model and training method |
| `uuc_over_avg_url.py` | Merge UUC values with average URLs for Table 5 analysis |
| `show_model_performance.py` | Display parallel-processed model-performance summaries |
| `folder_discovery.py` | Discover and organise `accuracy_calc` folder structures |
| `fuzz_baseline.py` | Traditional static-wordlist fuzzing baseline |
| `live_http_testing/` | Flask-based Spring Boot emulator + live HTTP test runner |
| `ablation/` | Self-contained ablation pipeline for top-k and ROUGE-L thresholds |

## Quick start

1. Install dependencies for each component (training, validation, live HTTP,
   ablation) from the `requirements.txt` files or from the import blocks in
   each script.
2. Prepare the Spring validation set and place it under
   `SpringVaildationSet/spring`.
3. Run extraction/fine-tuning/validation scripts from the repository root.

Example training:

```bash
python train_models.py --model microsoft-phi2 --data-dir datasource --output-dir output
```

Example validation:

```bash
python main.py
```

Example ablation (dry-run first):

```bash
cd ablation
python run_ablation.py --dry-run --stage all
```

## Citation

If you use this code, please cite the accompanying paper.
