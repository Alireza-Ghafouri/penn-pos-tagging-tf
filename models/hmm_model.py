from __future__ import annotations
from typing import Dict, List, Optional, Tuple, Union
import math


def viterbi_decode(
    test_words: List[List[str]],
    transition_p_train: Dict[str, Dict[str, float]],
    emission_p_train: Dict[str, Dict[str, float]],
    tags_of_tokens: Optional[Dict[str, List[str]]] = None,
    bos_tag: str = "<BOS>",
    eos_tag: str = "<EOS>",
    unk_token: str = "<UNK>",
    log_eps: float = math.log(1e-12),
    return_oov: bool = False,
) -> Union[List[List[str]], Tuple[List[List[str]], List[List[Tuple[int, str]]]]]:
    """
    Viterbi decoding in log-space.

    If return_oov=True, also returns a per-sentence list of (position, word)
    for tokens that were OOV w.r.t. the TRAIN lexicon (tags_of_tokens) or,
    if that isn't provided, w.r.t. the emission vocabulary.
    """

    def logp_trans(prev_t: str, cur_t: str) -> float:
        p = transition_p_train.get(prev_t, {}).get(cur_t, 0.0)
        return math.log(p) if p > 0.0 else log_eps

    def logp_emit(tag: str, word: str) -> float:
        emis = emission_p_train.get(tag, {})
        p = emis.get(word, emis.get(unk_token, 0.0))
        return math.log(p) if p > 0.0 else log_eps

    # Hidden-state set (exclude BOS/EOS if present)
    all_tags = {t for t in emission_p_train.keys() if t not in (bos_tag, eos_tag)}
    # Emission vocabulary (used when tags_of_tokens is None)
    emis_vocab = set()
    for dist in emission_p_train.values():
        emis_vocab.update(w for w in dist.keys() if w != unk_token)

    predictions: List[List[str]] = []
    oov_all: List[List[Tuple[int, str]]] = []

    for sent in test_words:
        if not sent:
            predictions.append([])
            if return_oov:
                oov_all.append([])
            continue

        # positions: 1..len(sent)-2 are real tokens
        T = len(sent) - 2
        if T <= 0:
            predictions.append([bos_tag, eos_tag])
            if return_oov:
                oov_all.append([])
            continue

        V: List[Dict[str, float]] = [{} for _ in range(T + 1)]  # 1..T
        BP: List[Dict[str, str]] = [{} for _ in range(T + 1)]
        oov_this_sent: List[Tuple[int, str]] = []

        # ---------- Initialization ----------
        w1 = sent[1]
        # OOV detection for first word
        is_oov = (
            (w1 not in tags_of_tokens)
            if tags_of_tokens is not None
            else (w1 not in emis_vocab)
        )
        if is_oov:
            oov_this_sent.append((1, w1))

        cand_tags = (
            tags_of_tokens[w1]
            if (tags_of_tokens is not None and w1 in tags_of_tokens)
            else list(all_tags)
        )
        for t in cand_tags:
            V[1][t] = logp_trans(bos_tag, t) + logp_emit(t, w1)
            BP[1][t] = bos_tag

        # ---------- Recursion ----------
        for i in range(2, T + 1):
            wi = sent[i]
            is_oov = (
                (wi not in tags_of_tokens)
                if tags_of_tokens is not None
                else (wi not in emis_vocab)
            )
            if is_oov:
                oov_this_sent.append((i, wi))

            cand_tags_i = (
                tags_of_tokens[wi]
                if (tags_of_tokens is not None and wi in tags_of_tokens)
                else list(all_tags)
            )
            prev_states = V[i - 1].keys()
            for t in cand_tags_i:
                best_score = -float("inf")
                best_prev = None
                emit = logp_emit(t, wi)
                for pt in prev_states:
                    score = V[i - 1][pt] + logp_trans(pt, t) + emit
                    if score > best_score:
                        best_score = score
                        best_prev = pt
                if best_prev is not None:
                    V[i][t] = best_score
                    BP[i][t] = best_prev

        # ---------- Termination ----------
        best_last_score = -float("inf")
        best_last_tag = None
        for pt, s in V[T].items():
            score = s + logp_trans(pt, eos_tag)
            if score > best_last_score:
                best_last_score = score
                best_last_tag = pt

        # ---------- Backtrace ----------
        path = [eos_tag]
        cur = best_last_tag
        for i in range(T, 0, -1):
            path.append(cur)
            cur = BP[i][cur]
        path.append(bos_tag)
        path.reverse()
        predictions.append(path)
        if return_oov:
            oov_all.append(oov_this_sent)

    print()
    print("Viterbi Algorithm Execution Done!")
    return (predictions, oov_all) if return_oov else predictions
