from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, LSTM, GRU
from tensorflow.keras.layers import Embedding, TimeDistributed, Dense


def RNN_Tagger(
    vocab_size,
    embed_size,
    max_seq_len,
    embedding_weights,
    hidden_size,
    num_classes,
    summary_print=False,
):

    rnn_model = Sequential()

    rnn_model.add(
        Embedding(
            input_dim=vocab_size,
            output_dim=embed_size,
            input_length=max_seq_len,
            weights=[embedding_weights],
            trainable=True,
        )
    )

    rnn_model.add(SimpleRNN(hidden_size, return_sequences=True))

    rnn_model.add(TimeDistributed(Dense(num_classes, activation="softmax")))
    if summary_print:
        print(rnn_model.summary())

    return rnn_model


def LSTM_Tagger(
    vocab_size,
    embed_size,
    max_seq_len,
    embedding_weights,
    hidden_size,
    num_classes,
    summary_print=False,
):

    lstm_model = Sequential()

    lstm_model.add(
        Embedding(
            input_dim=vocab_size,
            output_dim=embed_size,
            input_length=max_seq_len,
            weights=[embedding_weights],
            trainable=True,
        )
    )

    lstm_model.add(LSTM(hidden_size, return_sequences=True))

    lstm_model.add(TimeDistributed(Dense(num_classes, activation="softmax")))
    if summary_print:
        print(lstm_model.summary())

    return lstm_model


def GRU_Tagger(
    vocab_size,
    embed_size,
    max_seq_len,
    embedding_weights,
    hidden_size,
    num_classes,
    summary_print=False,
):

    gru_model = Sequential()

    gru_model.add(
        Embedding(
            input_dim=vocab_size,
            output_dim=embed_size,
            input_length=max_seq_len,
            weights=[embedding_weights],
            trainable=True,
        )
    )

    gru_model.add(GRU(hidden_size, return_sequences=True))

    gru_model.add(TimeDistributed(Dense(num_classes, activation="softmax")))
    if summary_print:
        print(gru_model.summary())

    return gru_model
