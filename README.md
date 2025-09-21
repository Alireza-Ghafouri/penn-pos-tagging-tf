# 🧩 English POS Tagging on Penn Treebank — HMM (Viterbi) & RNNs (TensorFlow)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg?style=flat-square)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00.svg?style=flat-square&logo=TensorFlow&logoColor=white)](https://www.tensorflow.org/)
[![NLTK](https://img.shields.io/badge/NLTK-3.x-green.svg?style=flat-square)](https://www.nltk.org/)
[![Gensim](https://img.shields.io/badge/Gensim-Word%20Vectors-27AE60.svg?style=flat-square)](https://radimrehurek.com/gensim/)
[![OmegaConf](https://img.shields.io/badge/Config-OmegaConf-6C63FF.svg?style=flat-square)](https://omegaconf.readthedocs.io/)
[![License: Academic](https://img.shields.io/badge/License-Academic-lightgrey.svg?style=flat-square)]()

This academic project implements **Part-of-Speech (POS) tagging** for **English** using:
- A **Hidden Markov Model (HMM)** with **Viterbi** decoding
- **Neural models** (Vanilla **RNN**, **LSTM**, **GRU**) implemented in **TensorFlow**

Data comes from **Penn Treebank** via **NLTK**, and embeddings are loaded via **gensim** (GloVe or Google News word2vec). Configuration is centralized in a single YAML file.

---

## 📘 Overview

- **Corpus**: Penn Treebank (via `nltk.corpus.treebank`)
- **Tagset**: `universal` (maps PTB tags to 12 universal tags)
- **Models**:
  - **HMM + Viterbi** (with error analysis of mispredictions)
  - **RNN / LSTM / GRU** (TensorFlow)
- **Embeddings** (via `gensim.downloader`):
  - `"glove-wiki-gigaword-100"` (**100d**; light)
  - `"word2vec-google-news-300"` (**300d**; ~1.5GB download)
- **Splits**: train / valid / test — configurable
- **Evaluation**: Accuracy + misclassification report (top-N wrong tokens)

> 🔎 Example tagged tokens (Penn Treebank, universal tagset):
> ```
> [('The', 'DET'), ('dog', 'NOUN'), ('barked', 'VERB'), ('.', '.')]
> ```

---

## ⚙️ Setup & Installation

### ✅ Requirements
- Python **3.12**
- See `requirements.txt` (generated with `pip-chill`)

### 📦 Installation

```bash
# 1) Clone
git clone https://github.com/Alireza-Ghafouri/penn-pos-tagging-tf.git
cd penn-pos-tagging-tf

# 2) (Optional) Virtualenv
python3 -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate

# 3) Install deps
pip install -r requirements.txt

# 4) NLTK data (first run)
python -c "import nltk; nltk.download('treebank')"
````

> If you choose `word2vec-google-news-300`, gensim will download a **large** model (\~1.5GB) on first use.

---

## 🚀 How to Run

Run everything (HMM + all RNN variants) in one go:

```bash
# Default (runs all models)

## Using Makefile (also suppresses TF noise if configured there)
make run

## or directly
python main.py



# Or edit config/config.yaml:
model: "hmm"   # only run HMM

# Example: run only GRU
model: "gru"

```

The entrypoint:

```python
# main.py
# 1) Loads config from config/config.yaml (OmegaConf)
# 2) Runs HMM (Viterbi) + evaluation
# 3) Prepares data/embeddings for neural models
# 4) Trains & evaluates RNN, LSTM, GRU sequentially
```

---

## 🛠 Configuration (OmegaConf)

All knobs live in `config/config.yaml`:

```yaml
seed: 5

training:
  num_epochs: 10
  batch_size: 128
  word2vec_source: "glove-wiki-gigaword-100"  # or "word2vec-google-news-300"

data:
  tagset: "universal"
  train_ratio: 0.7
  valid_ratio: 0.15
  embed_size: 100        # set 100 for GloVe-100; set 300 for GoogleNews-300
  max_seq_length: 100

analysis:
  words_num: 3           # show top-N misclassified tokens

model: "all"             # options: "hmm", "rnn", "lstm", "gru", "all"
```

**Notes**

* Keep `data.embed_size` **consistent** with `training.word2vec_source` (100 vs 300).
* `train_ratio + valid_ratio + test_ratio (=1 - sum)` cover the split.
* `analysis.words_num` controls how many misclassified tokens are shown in reports.

---

## 🧱 Project Structure

```
.
├── analysis/
│   └── error_analysis.py
├── config/
│   └── config.yaml
├── data_proc.py          
│    └── hmm_data_processing.py  # hmm_process_data
│   └── rnn_data_processing.py   # rnn_process_data
├── models.py             
│    └── hmm_model.py            # viterbi_decode
│    └── rnn_models.py           # RNN_Tagger, LSTM_Tagger, GRU_Tagger (TensorFlow)
├── train_eval
│    └── train_eval.py           # rnn_train_and_evaluate, hmm_train_and_evaluate
├── main.py                      # orchestrates HMM + RNN/LSTM/GRU runs
├── Makefile                     # venv-aware, log-suppressed runner
├── requirements.txt
```

---

## 📊 Outputs

* ✅ **Accuracy** for HMM and each neural model
* 🧐 **Error analysis**: top **N** misclassified tokens (`analysis.words_num`)
---

## 🔉 Logging & Warnings

The Makefile is set up to keep TensorFlow/Abseil noise low (e.g., `TF_CPP_MIN_LOG_LEVEL=3`, `ABSL_LOGGING_MIN_LOG_LEVEL=3`).
You can toggle filters via Makefile variables (see comments in `Makefile`).

---

## 📚 Dataset & Resources

* **Penn Treebank (via NLTK)**: `nltk.corpus.treebank` (`nltk.download('treebank')`)
* **Universal tagset mapping**: via NLTK’s tag conversion utilities
* **Embeddings** (gensim):

  * `glove-wiki-gigaword-100` (100d)
  * `word2vec-google-news-300` (300d; large)

---

## 📜 License

This project was developed as part of an **academic assignment** and is **free to use for educational or research purposes**.

---

## 🙏 Acknowledgments

* Penn Treebank & NLTK
* TensorFlow
* Gensim word vector repositories (GloVe, Google News)
* OmegaConf

---

> 🧪 A clear, modular baseline for **probabilistic** vs **neural** POS tagging on PTB.
> Swap embeddings, tweak splits, or plug in CRF/Transformers for further experiments.
