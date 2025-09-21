# hmm_data_processing.py
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Mapping, Tuple
import numpy as np
import nltk
from nltk.corpus import treebank

Token = Tuple[str, str]  # (word, tag)
Sentence = List[Token]
Corpus = List[Sentence]


def read_data(
    tagset: str = "universal",
    bos_token: Token = ("<BOS>", "<BOS>"),
    eos_token: Token = ("<EOS>", "<EOS>"),
    ensure_download: bool = True,
    quiet_download: bool = True,
    include_bos_eos: bool = True,
    lower: bool = True,
) -> Corpus:
    """
    Load PTB sentences via NLTK and optionally wrap with BOS/EOS.
    """
    if ensure_download:
        nltk.download("treebank", quiet=quiet_download)
        if tagset == "universal":
            nltk.download("universal_tagset", quiet=quiet_download)

    raw = treebank.tagged_sents(tagset=tagset)
    sents: Corpus = []
    for sent in raw:
        seq = [(w.lower(), t) if lower else (w, t) for (w, t) in sent]
        if include_bos_eos:
            seq = [bos_token, *seq, eos_token]
        sents.append(seq)
    return sents


def data_splitting(
    sentences: Corpus,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 4,
    shuffle: bool = True,
):
    """
    Split sentences into train/val/test with reproducible shuffling.
    """
    n = len(sentences)
    if n == 0:
        empty = {
            "train": np.array([], int),
            "val": np.array([], int),
            "test": np.array([], int),
        }
        return [], [], [], empty

    test_frac = 1.0 - train_frac - val_frac
    if test_frac < 0:
        raise ValueError(
            f"Fractions must sum to <= 1.0 (got train={train_frac}, val={val_frac})."
        )

    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    if shuffle:
        rng.shuffle(idx)

    n_train = int(round(train_frac * n))
    n_val = int(round(val_frac * n))
    n_test = n - n_train - n_val

    train_idx = idx[:n_train]
    val_idx = idx[n_train : n_train + n_val]
    test_idx = idx[n_train + n_val : n_train + n_val + n_test]

    train = [sentences[i] for i in train_idx]
    val = [sentences[i] for i in val_idx]
    test = [sentences[i] for i in test_idx]

    return train, val, test, {"train": train_idx, "val": val_idx, "test": test_idx}


def count_tag_word(
    train_data: Corpus, bos: str = "<BOS>", eos: str = "<EOS>"
) -> Dict[str, Counter]:
    """
    Count word frequencies per tag on TRAIN ONLY. Excludes BOS/EOS emissions.
    """
    tag_word: Dict[str, Counter] = defaultdict(Counter)
    for sent in train_data:
        for w, t in sent:
            if w in (bos, eos) or t in (bos, eos):
                continue
            tag_word[t][w] += 1
    return tag_word


def compute_emission_probs(
    tag_word: Dict[str, Counter],
    alpha: float = 0.0,
    use_unk: bool = True,
) -> Dict[str, Dict[str, float]]:
    """
    Compute P(w|t) with optional add-alpha smoothing and UNK bucket.
    """
    vocab = set()
    for cnt in tag_word.values():
        vocab.update(cnt.keys())
    V = len(vocab) + (1 if use_unk else 0)

    emis: Dict[str, Dict[str, float]] = {}
    for t, cnt in tag_word.items():
        total = sum(cnt.values())
        denom = total + alpha * V
        emis[t] = {}
        for w, c in cnt.items():
            emis[t][w] = (c + alpha) / denom
        if use_unk:
            emis[t]["<UNK>"] = (alpha) / denom
    return emis


def count_tag_bigrams(train_data: Corpus) -> Dict[str, Counter]:
    """
    Count tag bigrams (including BOS→tag and tag→EOS transitions).
    """
    bigrams: Dict[str, Counter] = defaultdict(Counter)
    for sent in train_data:
        tags = [t for _, t in sent]
        for t1, t2 in nltk.bigrams(tags):
            bigrams[t1][t2] += 1
    return bigrams


def compute_transition_probs(
    tag_bigrams: Dict[str, Counter],
    alpha: float = 0.0,
) -> Dict[str, Dict[str, float]]:
    """
    Compute P(t2|t1) with optional add-alpha smoothing over tag vocabulary.
    """
    tagset = set(tag_bigrams.keys())
    for nxt in tag_bigrams.values():
        tagset.update(nxt.keys())
    T = len(tagset)

    trans: Dict[str, Dict[str, float]] = {}
    for t1, cnt in tag_bigrams.items():
        total = sum(cnt.values())
        denom = total + alpha * T
        trans[t1] = {}
        for t2, c in cnt.items():
            trans[t1][t2] = (c + alpha) / denom
        # Optionally smooth unseen transitions:
        if alpha > 0:
            for t2 in tagset:
                if t2 not in trans[t1]:
                    trans[t1][t2] = alpha / denom
    return trans


def build_lexicon_tags(train_data: Corpus) -> Dict[str, List[str]]:
    """
    Map token -> list of observed tags (TRAIN ONLY).
    """
    lex: Dict[str, List[str]] = defaultdict(list)
    for sent in train_data:
        for w, t in sent:
            if t not in lex[w]:
                lex[w].append(t)
    return dict(lex)


def extract_words_and_tags(data: Corpus) -> Tuple[List[List[str]], List[List[str]]]:
    """
    Convert a corpus into parallel lists of words and tags.
    """
    words, tags = [], []
    for sent in data:
        w, t = zip(*sent) if sent else ([], [])
        words.append(list(w))
        tags.append(list(t))
    return words, tags


def hmm_process_data(
    config: Mapping,
    alpha_trans: float = 0.0,
    alpha_emit: float = 0.0,
    use_unk: bool = True,
):
    """
    End-to-end preparation pipeline for HMM training & evaluation.
    Expects config keys:
      config["data"]["tagset"], ["train_ratio"], ["valid_ratio"]
      config["seed"]
    """
    sentences = read_data(tagset=config["data"]["tagset"])
    train, val, test, _ = data_splitting(
        sentences,
        train_frac=config["data"]["train_ratio"],
        val_frac=config["data"]["valid_ratio"],
        seed=config["seed"],
    )

    tag_word = count_tag_word(train)
    tag_bi = count_tag_bigrams(train)
    emis = compute_emission_probs(tag_word, alpha=alpha_emit, use_unk=use_unk)
    trans = compute_transition_probs(tag_bi, alpha=alpha_trans)
    lexicon = build_lexicon_tags(train)

    test_words, test_tags = extract_words_and_tags(test)

    return test_words, test_tags, lexicon, trans, emis
