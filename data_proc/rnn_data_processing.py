import nltk
from nltk.corpus import treebank
import tensorflow as tf
import gensim.downloader as api
import numpy as np
from sklearn.model_selection import train_test_split


def read_data():
    X, Y = [], []
    tagged_sentences = treebank.tagged_sents(tagset="universal")
    for sentence in tagged_sentences:
        X_s, Y_s = [], []
        for tpl in sentence:
            X_s.append(tpl[0])
            Y_s.append(tpl[1])
        X.append(X_s)
        Y.append(Y_s)
    return X, Y


def tokenize_data(X, Y):
    word_tokenizer = tf.keras.preprocessing.text.Tokenizer()
    word_tokenizer.fit_on_texts(X)
    X_encoded = word_tokenizer.texts_to_sequences(X)

    tag_tokenizer = tf.keras.preprocessing.text.Tokenizer()
    tag_tokenizer.fit_on_texts(Y)
    Y_encoded = tag_tokenizer.texts_to_sequences(Y)
    return X_encoded, Y_encoded, word_tokenizer


def seq_padding(X_encoded, Y_encoded, config):
    X = tf.keras.preprocessing.sequence.pad_sequences(
        X_encoded, maxlen=config.data.max_seq_length, padding="pre", truncating="post"
    )

    Y = tf.keras.preprocessing.sequence.pad_sequences(
        Y_encoded, maxlen=config.data.max_seq_length, padding="pre", truncating="post"
    )

    return X, Y


def word2vec(word_tokenizer, config):
    word2vec = api.load(config.training.word2vec_source)
    EMBEDDING_SIZE = config.data.embed_size
    VOCABULARY_SIZE = len(word_tokenizer.word_index) + 1
    embedding_weights = np.zeros((VOCABULARY_SIZE, EMBEDDING_SIZE))
    word2id = word_tokenizer.word_index
    for word, index in word2id.items():
        try:
            embedding_weights[index, :] = word2vec[word]
        except KeyError:
            pass
    return embedding_weights


def data_splitting(X, Y, config):

    not_train_ratio = 1 - config.data.train_ratio
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=not_train_ratio, random_state=0
    )

    X_test, X_validation, Y_test, Y_validation = train_test_split(
        X_test,
        Y_test,
        test_size=config.data.valid_ratio / not_train_ratio,
        random_state=0,
    )

    return X_train, Y_train, X_validation, Y_validation, X_test, Y_test


def rnn_process_data(config):

    X, Y = read_data()
    X_encoded, Y_encoded, word_tokenizer = tokenize_data(X, Y)
    X, Y = seq_padding(X_encoded, Y_encoded, config)

    embedding_weights = word2vec(word_tokenizer, config)
    vocab_size = len(word_tokenizer.word_index) + 1

    Y = tf.keras.utils.to_categorical(Y)
    num_classes = Y.shape[2]

    X_train, Y_train, X_validation, Y_validation, X_test, Y_test = data_splitting(
        X, Y, config
    )

    return (
        (X_train, Y_train, X_validation, Y_validation, X_test, Y_test),
        vocab_size,
        embedding_weights,
        num_classes,
    )
