<div align="center">

# Efficient Quantized Low-Rank Adaptation of Large Language Models for Financial NLP on the FLARE Benchmark

Prudence Djagba<sup>1</sup>, Abdel Kader Younoussi Saley<sup>2</sup>, Aklilu Zeleke<sup>1</sup>

<sup>1</sup> Michigan State University &nbsp; <sup>2</sup> African Institute for Mathematical Sciences, Rwanda

11th IEEE International Conference on Machine Learning Technologies (ICMLT 2026), Berlin, oral presentation

[![Paper](https://img.shields.io/badge/Paper-IEEE%20Xplore-00629B?style=flat-square)](https://doi.org/10.1109/ICMLT69916.2026.11689433)
[![Slides](https://img.shields.io/badge/Slides-PDF-555555?style=flat-square)](docs/slides_icmlt2026.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)](LICENSE)

</div>

## Abstract

Financial natural language processing (NLP) requires specialized models, but full fine-tuning of large language models (LLMs) is computationally prohibitive for most institutions. While parameter-efficient methods like Low-Rank Adaptation (LoRA) show promise, their effectiveness with 4-bit quantization remains underexplored in the demanding financial domain. We fine-tune Meta-Llama-3.1-8B-Instruct using Quantized LoRA (QLoRA) and present a multi-adapter framework evaluated on five financial tasks from the Financial Language Understanding And Prediction Evaluation (FLARE) benchmark. Our approach, which we call FinQLoRA, achieves competitive performance on conversational financial question answering, matching models with 73 percent fewer parameters, and strong results on stock movement prediction, surpassing comparable baselines. The method uses only 0.17 to 0.69 percent trainable parameters and fits on a single 40GB GPU. These results demonstrate that quantized parameter-efficient fine-tuning provides a viable path for financial NLP deployment in resource-constrained environments.

<p align="center"><img src="docs/radar_multitask.png" width="620" alt="FinQLoRA against FinMA-7B and FinMA-30B, as a percentage of the best baseline on each task"></p>

<p align="center"><em>FinQLoRA (8B, QLoRA) against fully fine-tuned FinMA-7B and FinMA-30B, as a percentage of the best baseline on each task.</em></p>

## Results

Best baselines are the ones reported by the PIXIU benchmark (FinMA and others).

| Task | Dataset | Metric | FinQLoRA | Best baseline | Difference |
|---|---|---|---|---|---|
| Sentiment analysis | FPB | F1 | 84.3 | 88.0 | -3.7 |
| Sentiment analysis | FiQA-SA | F1 | 83.0 | 88.0 | -5.0 |
| Headline classification | Headlines | Accuracy | 92.8 | 98.0 | -5.2 |
| Named entity recognition | FLARE-NER | F1 | 58.1 | 75.0 | -16.9 |
| Question answering | FinQA | Exact match | 12.0 | 11.0 | +1.0 |
| Question answering | ConvFinQA | Exact match | 40.1 | 40.0 | +0.1 |
| Stock movement | Stock-CIKM | Accuracy | 56.08 | 56.0 | +0.08 |
| Stock movement | Stock-BigData | Accuracy | 54.96 | 49.0 | +5.96 |

The model matches FinMA-30B on conversational question answering with 73% fewer parameters,
and stays 4 to 17 points behind on classification and entity recognition. On stock movement,
accuracy is above the baselines but the Matthews correlation is close to zero (0.012 and 0.022):
the model predicts "up" most of the time, so these two scores mostly reflect the class balance.
Scores may vary between runs; the table reports the best run for each task. Same numbers as CSV:
[`results/flare_results.csv`](results/flare_results.csv).

## Method

- **Base model:** Meta-Llama-3.1-8B-Instruct, 4-bit NF4 quantization with double quantization,
  bfloat16 compute ([`configs/model_config.yaml`](configs/model_config.yaml)).
- **One LoRA adapter per task family**, rank and length set by task difficulty
  ([`configs/tasks/`](configs/tasks)).
- **Data:** 8 FLARE datasets, formatted into the Llama 3.1 chat template
  ([`data/llama_template.txt`](data/llama_template.txt)), after text normalization
  ([`scripts/format_datasets.py`](scripts/format_datasets.py), dataset list in
  [`data/dataset_config.json`](data/dataset_config.json)).
- **Evaluation:** task metrics as in PIXIU (F1, accuracy, exact match), with entity-level F1
  for NER and the Matthews correlation for classification.

## Layout

```
configs/      model and per-task adapter settings
data/         dataset list and prompt template (formatted data is written here, not committed)
src/          data loader, QLoRA model, trainer and callbacks, evaluator
scripts/      format, check, train and evaluate, one task or all
notebooks/    the original Colab notebook that produced the paper's runs
docs/         slides of the ICMLT 2026 talk and the summary figure
results/      the paper's results table
```

## Reproduce

Before you start, on Hugging Face: accept the license of
[Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct), and the terms of
[TheFinAI/en-ner](https://huggingface.co/datasets/TheFinAI/en-ner) and
[TheFinAI/en-sm-bigdata](https://huggingface.co/datasets/TheFinAI/en-sm-bigdata) (formerly `flare-ner` and
`flare-sm-bigdata`, the names in `data/dataset_config.json`, which still redirect). The other six
datasets are open. `requirements.txt` pins the library versions of the paper's runs (Python 3.12,
CUDA 12.6).

```bash
pip install -r requirements.txt
huggingface-cli login

python scripts/format_datasets.py        # download and format the 8 FLARE datasets
python scripts/verify_datasets.py        # sizes, splits, examples
python scripts/check_before_training.py  # data, labels, tokenization and model loading

python scripts/train.py --task sa        # sa, hc, ner, qa or smp; or scripts/train_all.py
python scripts/eval_model.py --task sa   # or scripts/eval_all_models.py
```

Adapters are saved in `outputs/adapters/`, evaluations in `outputs/evaluations/`. A run needs
one GPU with 40 GB; the paper used an A100-SXM4-40GB. Trained adapters are not included: training
recreates them. Data formatting uses a fixed seed (42).

Task configurations follow Tables I and II of the paper (rank, alpha, target modules, dropout,
maximum length) and its training protocol (batch size and learning rate).

## Citation

If you use this code or these results, please cite the paper:

```bibtex
@inproceedings{djagba2026finqlora,
  title     = {Efficient Quantized Low-Rank Adaptation of Large Language Models for Financial NLP on the FLARE Benchmark},
  author    = {Djagba, Prudence and Younoussi Saley, Abdel Kader and Zeleke, Aklilu},
  booktitle = {11th International Conference on Machine Learning Technologies (ICMLT)},
  pages     = {242--248},
  publisher = {IEEE},
  year      = {2026},
  doi       = {10.1109/ICMLT69916.2026.11689433}
}
```

## License

MIT, see [`LICENSE`](LICENSE). The base model is under the Llama 3.1 Community License and the
FLARE datasets under their own licenses.
