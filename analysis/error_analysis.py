import numpy as np
from termcolor import colored


def error_analysis(
    unknown_words_list, false_idxs, test_words, test_tags, predicted_tags, config
):
    unknown_words = {w for sent_oov in unknown_words_list for (_, w) in sent_oov}
    for a in range(config.analysis.words_num):
        np.random.seed(config.seed + a)
        x = np.random.randint(len(false_idxs))
        sentence_idx = false_idxs[x][0]
        word_idx = false_idxs[x][1]
        print(
            colored("Text:", "blue"),
            test_words[sentence_idx][word_idx - 2],
            test_words[sentence_idx][word_idx - 1],
            colored(test_words[sentence_idx][word_idx], "red"),
            test_words[sentence_idx][word_idx + 1],
            test_words[sentence_idx][word_idx + 2],
        )
        print(colored("True Tag:", "blue"), test_tags[sentence_idx][word_idx])
        print(colored("Predicted Tag:", "blue"), predicted_tags[sentence_idx][word_idx])
        if test_words[sentence_idx][word_idx] in unknown_words:
            print(colored("Is It An Unknown Word?", "blue"), "Yes!")
        else:
            print(colored("Is It An Unknown Word?", "blue"), "No")
        print("---" * 15)


def unk_counter(false_idxs, test_words, unknown_words_list):
    unknown_words = {w for sent_oov in unknown_words_list for (_, w) in sent_oov}
    unk_count = 0
    for x in range(len(false_idxs)):
        sentence_idx = false_idxs[x][0]
        word_idx = false_idxs[x][1]
        if test_words[sentence_idx][word_idx] in unknown_words:
            unk_count += 1
    print(f"Percentage of unknown words: %{round(100 * unk_count/len(false_idxs),2)}")
    print("---" * 15)
