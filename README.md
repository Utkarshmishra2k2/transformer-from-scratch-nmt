# Transformer From Scratch: Neural Machine Translation
 
A from-scratch implementation of the Transformer from *"Attention Is All You Need"* (Vaswani et al., 2017), applied to three translation tasks: **German → English**, **Hindi → English**, and **Sanskrit → English**.
 
Everything is written with plain PyTorch tensor operations. There is **no `nn.Module`, no `nn.MultiheadAttention`, no `nn.Transformer`, and no `torch.optim`**. Attention, layer norm, dropout, label-smoothed loss, the Noam learning-rate schedule, Adam, gradient clipping, greedy decoding, and beam search are all written by hand. Autograd is the only PyTorch machinery used.
 
## Results
 
| Task | Dataset | Train pairs | Params | Test sentences | BLEU (greedy / beam) | chrF++ (greedy / beam) |
|---|---|---|---|---|---|---|
| German → English | Multi30k | 29,000 | 7.6M | 1,000 | **39.14** / 38.77 | n/a |
| Hindi → English | IITB | 196,291 | 11.5M | 2,507 | 4.23 / 4.81 | 25.92 / 25.56 |
| Sanskrit → English | Itihasa | 73,865 | 7.6M | 11,721 | 6.06 / 6.14 | 23.90 / 23.21 |
 
All scores are SacreBLEU (beam: k=4, length-penalty α=0.6). Do not compare BLEU across rows: the datasets differ enormously in size, noise, and domain.
 
**German → English** is a clean, small benchmark, and the model reaches 39.1 BLEU with validation perplexity 5.4 at the best epoch (16 of 30). Validation loss then rises slightly while training loss keeps falling, so the best checkpoint is chosen by validation loss.
 
**Hindi → English** and **Sanskrit → English** are much harder (noisy web-scraped text, and free verse-to-prose translation, respectively). These are low-resource baselines, not competitive systems. See [Limitations](#limitations).
 
## What is implemented
 
- **Model:** encoder-decoder Transformer, post-LayerNorm, sinusoidal positions, multi-head attention with padding and causal masks, shared embedding matrix tied to the output projection.
- **Training:** label-smoothed cross-entropy, Noam warmup schedule, hand-written Adam (β = 0.9, 0.98, ε = 1e-9), gradient clipping, validation NLL and perplexity for model selection, early stopping, resumable checkpoints (model and optimizer state).
- **Decoding:** batched greedy search; beam search with the GNMT length penalty. The Sanskrit code path uses a *batched* beam search that freezes finished beams, never emits an empty translation, gives the same output regardless of batch size, and equals greedy decoding at beam size 1.
- **Data:** joint SentencePiece BPE vocabulary per task, length-bucketed batching to limit padding, and per-dataset cleaning:
  - *Hindi (IITB):* whitespace/zero-width cleanup, length-ratio noise filter, deduplication.
  - *Sanskrit (Itihasa):* Unicode NFC normalization for Devanagari, noise filter, deduplication, and removal of training pairs that overlap validation/test.
- **Evaluation:** SacreBLEU and chrF++, with punctuation-aware tokenization for Devanagari output (the danda "।" is split off before BLEU so "है।" and "है" match), sample translations, and cross-attention heatmaps.
 
## Repository layout
 
```
german/     Multi30k, German -> English
hindi/      IITB English-Hindi, Hindi <-> English
sanskrit/   Itihasa, Sanskrit <-> English
  model.py      Transformer, loss, schedule, Adam, decoding
  data.py       dataset download/cleaning, BPE tokenizer, batching
  train.py      training loop with validation and checkpointing
  evaluate.py   BLEU / chrF++, translations, attention heatmap
```
 
Each folder is self-contained and has its own README with full setup details.
 
## Quick start
 
```bash
git clone https://github.com/Utkarshmishra2k2/transformer-from-scratch-nmt.git
cd transformer-from-scratch-nmt/german
pip install -r requirements.txt
python train.py        # downloads Multi30k, trains tokenizer and model
python evaluate.py     # BLEU, sample translations, attention plot
```
 
Hindi and Sanskrit take a direction:
 
```bash
cd hindi                      # or: cd sanskrit
pip install -r requirements.txt
python train.py --src hi --tgt en      # sanskrit: --src sa --tgt en
python evaluate.py --src hi --tgt en
```
 
A GPU is strongly recommended (a free Colab T4 works). Training time per epoch on a GPU: about 15 s (German), 79 s (Sanskrit), 169 s (Hindi). For a quick smoke test:
 
```bash
python train.py --epochs 1 --max_train 5000
python evaluate.py --max_test 100
```
 
Training state is saved every epoch for Hindi and Sanskrit; rerun the same command with `--resume` if a session disconnects.
 
## Limitations
 
- **Sanskrit and Hindi outputs are weak.** Many Sanskrit translations degenerate into repetition loops (for example "the body, the body, the body…"). BLEU of 4 to 6 and chrF++ in the low 20s reflect this; read the sample translations alongside the scores.
- **Both low-resource models are undertrained.** Hindi was trained for 10 epochs with validation loss still decreasing, and Sanskrit reached its 30-epoch cap still improving, so more training would help.
- **Beam search did not clearly help.** On German it scored slightly below greedy (brevity penalty 0.93, outputs about 7% shorter than references), which points to a length penalty that is too weak. Tuning α and beam size on the validation set is the obvious next step.
- **Only one direction per language pair is trained.** The code supports the reverse directions (English → Hindi, English → Sanskrit), but those models have not been trained or reported.
- **Small models by design.** 7 to 11M parameters, trained from random initialization. Pretrained multilingual models would do far better on Hindi and Sanskrit.
 
## Possible improvements
 
- Repetition control at decoding time (repetition penalty or no-repeat-n-gram blocking).
- Longer training, more data, or back-translation for the low-resource pairs.
- Tuning beam size and length penalty on validation data.
- Training the reverse directions and reporting them.
 
## Verification
 
Core components were checked numerically against PyTorch reference implementations (attention vs `F.scaled_dot_product_attention`, layer norm vs `F.layer_norm`, Adam vs `torch.optim.Adam`), with maximum errors on the order of 1e-7.
 
## Data and licenses
 
Datasets are downloaded at run time and are **not** redistributed in this repository. Check each dataset's license before sharing the data itself: [Multi30k](https://github.com/multi30k/dataset), [IITB English-Hindi](https://huggingface.co/datasets/cfilt/iitb-english-hindi), [Itihasa](https://github.com/rahular/itihasa). Code is released under the MIT license.
 
## References
 
- Vaswani, A., et al. *Attention Is All You Need.* NeurIPS 2017. https://arxiv.org/abs/1706.03762
- Wu, Y., et al. *Google's Neural Machine Translation System.* 2016 (length penalty).
- Elliott, D., et al. *Multi30k: Multilingual English-German Image Descriptions.* 2016.
- Kunchukuttan, A., Mehta, P., Bhattacharyya, P. *The IIT Bombay English-Hindi Parallel Corpus.* LREC 2018.
- Aralikatte, R., et al. *Itihasa: A Large-Scale Corpus for Sanskrit to English Translation.* WAT 2021.
 
