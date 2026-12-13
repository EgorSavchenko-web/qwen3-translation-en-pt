# English-to-Portuguese translation with a small Qwen3-style model

A 5.07-million-parameter decoder-only Transformer implemented in PyTorch and trained from random initialization on English-Portuguese OPUS-100 pairs.

The implementation includes RMSNorm, rotary position embeddings, grouped-query causal attention with query/key normalization, SwiGLU, pre-norm decoder blocks, and tied token embeddings. This is an educational implementation of the Qwen3 Dense architecture, with a much smaller configuration.

## Contents

| Path | Contents |
|---|---|
| [translation.ipynb](translation.ipynb) | Architecture, training, evaluation, translations, and error analysis. |
| [model.py](model.py) | Importable model components extracted from the notebook. |
| [check_components.py](check_components.py) | The notebook's six existing architecture checks. |
| [assignment2_opus100_artifacts/](assignment2_opus100_artifacts/) | Tokenizer, training history, loss curves, and recorded metrics. |

## Run

```bash
python -m pip install -r requirements.txt
python check_components.py
jupyter lab translation.ipynb
```

The component checks run on CPU without downloading the corpus. Running the complete notebook downloads [OPUS-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100), trains a tokenizer on the training split, and retrains the model. A CUDA GPU is recommended for the full experiment.

## Recorded experiment

| Setting or metric | Value |
|---|---|
| Training pairs after length filtering | 49,567 |
| Validation / test pairs after filtering | 984 / 991 |
| Vocabulary | 8,000 tokens |
| Decoder layers / hidden size | 4 / 256 |
| Query / key-value heads | 8 / 2 |
| Selected epoch | 7 |
| Test loss / perplexity | 3.2966 / 27.02 |
| Test corpus BLEU / chrF | 9.60 / 31.18 |

These results are from the saved training run, not a new benchmark. The small model and training budget limit translation quality; the notebook includes examples and failure analysis.

![Training curves](assignment2_opus100_artifacts/loss_curves.png)

## Saved checkpoint

Download [translation-weights-v1.zip](https://github.com/EgorSavchenko-web/qwen3-translation-en-pt/releases/download/v1.0/translation-weights-v1.zip) and extract it into the repository root. It places `best.pt` under `assignment2_opus100_artifacts/`, matching the notebook's checkpoint path. The tokenizer and experiment configuration are tracked alongside the notebook.

Course: Practical Machine Learning and Deep Learning, Innopolis University.
