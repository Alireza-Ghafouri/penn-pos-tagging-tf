from omegaconf import OmegaConf
import os
from data_proc import rnn_process_data, hmm_process_data
from models import RNN_Tagger, LSTM_Tagger, GRU_Tagger
from train_eval import rnn_train_and_evaluate, hmm_train_and_evaluate


def main():
    config = OmegaConf.load(os.path.join("config", "config.yaml"))
    model_choice = config.get("model", "all").lower()

    if model_choice in ("hmm", "all"):
        # HMM/Viterbi
        test_words, test_tags, lexicon, trans, emis = hmm_process_data(config)
        hmm_train_and_evaluate(
            test_words,
            trans,
            emis,
            lexicon,
            test_tags,
            config,
        )

    if model_choice in ("rnn", "lstm", "gru", "all"):
        # Shared preprocessing for neural models
        data, vocab_size, embedding_weights, num_classes = rnn_process_data(config)

        if model_choice in ("rnn", "all"):
            rnn_model = RNN_Tagger(
                vocab_size=vocab_size,
                embed_size=config.data.embed_size,
                max_seq_len=config.data.max_seq_length,
                embedding_weights=embedding_weights,
                hidden_size=128,
                num_classes=num_classes,
                summary_print=False,
            )
            rnn_train_and_evaluate(rnn_model, data, config, "RNN")

        if model_choice in ("lstm", "all"):
            lstm_model = LSTM_Tagger(
                vocab_size=vocab_size,
                embed_size=config.data.embed_size,
                max_seq_len=config.data.max_seq_length,
                embedding_weights=embedding_weights,
                hidden_size=128,
                num_classes=num_classes,
                summary_print=False,
            )
            rnn_train_and_evaluate(lstm_model, data, config, "LSTM")

        if model_choice in ("gru", "all"):
            gru_model = GRU_Tagger(
                vocab_size=vocab_size,
                embed_size=config.data.embed_size,
                max_seq_len=config.data.max_seq_length,
                embedding_weights=embedding_weights,
                hidden_size=128,
                num_classes=num_classes,
                summary_print=False,
            )
            rnn_train_and_evaluate(gru_model, data, config, "GRU")


if __name__ == "__main__":
    main()
