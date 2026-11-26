# BERT from Scratch with PyTorch

An educational, notebook-based implementation of a **BERT-style bidirectional Transformer encoder and pretraining pipeline**. The project follows the core ideas in the original BERT paper while using a small, custom training setup for learning and experimentation.

- **Research paper:** [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805)
- **Main notebook:** [Coding_bert_From_Scratch_with_pytorch_in_hindi_urdu.ipynb](https://github.com/AliHassanAbbas/Coding-bert-From-Scratch-with-pytorch-in-hindi-urdu/blob/main/Coding_bert_From_Scratch_with_pytorch_in_hindi_urdu.ipynb)
- **Video lesson:** [BERT from Scratch in PyTorch (Hindi/Urdu)](https://www.youtube.com/watch?v=7ldzoCTQeSM)

## What the notebook implements

1. **Data preparation:** downloads the Cornell Movie Dialogs corpus and creates adjacent-turn sentence pairs.
2. **Tokenizer training:** trains a custom WordPiece tokenizer with a 30,000-token vocabulary and BERT special tokens ([PAD], [CLS], [SEP], [MASK], [UNK]).
3. **Pretraining dataset:** constructs input sequences and labels for Masked Language Modeling (MLM) and Next Sentence Prediction (NSP).
4. **Embeddings:** combines token, segment, and sinusoidal positional representations.
5. **Transformer encoder:** implements multi-head self-attention, scaled dot-product attention, a GELU feed-forward network, residual connections, dropout, and layer normalization.
6. **Pretraining heads:** adds an NSP classification head over the [CLS] representation and an MLM vocabulary-prediction head over token representations.
7. **Optimization and training:** uses PyTorch Dataset / DataLoader, Adam, negative log-likelihood losses, and a warmup/inverse-square-root learning-rate schedule.

## Configuration shown in the notebook

| Setting | Value |
|---|---:|
| WordPiece vocabulary | 30,000 |
| Maximum sequence length | 64 |
| Batch size | 32 |
| Hidden dimension | 768 |
| Attention heads | 12 |
| Encoder layers in the run | 2 |
| Feed-forward dimension | 3,072 |
| Dropout | 0.1 |
| Training epochs in the example | 1 |
| Reported parameter count | 46,699,434 |

## Technology and concepts

- **Framework:** Python, PyTorch
- **Tokenization / NLP tooling:** Hugging Face Tokenizers, Transformers tokenizer utilities
- **Data:** Cornell Movie Dialogs corpus
- **Deep learning:** embeddings, attention, Transformer encoder, GELU, residual connections, layer normalization, dropout
- **Pretraining:** MLM, NSP, batching, Adam optimization, learning-rate warmup

## Running the notebook

The notebook was authored for Google Colab and includes shell commands to install dependencies and download the dataset. Open it in Colab or a Jupyter environment with shell-command support, then execute cells in order.

Main dependencies used in the notebook include:

- torch
- transformers
- tokenizers
- datasets
- numpy
- tqdm

## Implementation review and limitations

This is a **learning-scale BERT-style implementation**, not a reproduction of the original full BERT pretraining run and not a pretrained production checkpoint. In particular:

- The data source is Cornell Movie Dialogs, rather than the original BERT pretraining corpora.
- The example instantiates a 2-layer encoder and runs one training epoch; it does not reproduce BERT Base's 12-layer pretraining setup.
- The notebook builds a training loader but does not define a held-out validation/test pipeline or a downstream fine-tuning benchmark.
- The notebook's current implementation would benefit from several robustness fixes before being treated as a reusable training package: use ast.literal_eval instead of eval for parsing dialogue IDs; flush the final partial tokenizer-training text batch; register positional encodings as a model buffer; use separate layer-normalization modules for the two residual sublayers; move the model explicitly to the selected device; and add proper evaluation mode / no-gradient handling.
- The current random-token masking and sequence-construction logic should be tested carefully for subword alignment, special-token sampling, truncation, and padding edge cases.

These notes describe improvement opportunities in the notebook; they do not claim those fixes have already been applied to the notebook code.

## Author

Ali Hassan Abbas — AI researcher and PyTorch educator.

[GitHub profile](https://github.com/AliHassanAbbas)