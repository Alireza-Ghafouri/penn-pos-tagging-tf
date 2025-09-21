from .utils import rnn_eval, hmm_eval
from analysis import error_analysis, unk_counter
from models import viterbi_decode


def rnn_train_and_evaluate(model, data, config, tag):

    (X_train, Y_train, X_validation, Y_validation, X_test, Y_test) = data

    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["acc"])
    print(f"{tag} model training...")
    model_training = model.fit(
        X_train,
        Y_train,
        batch_size=config.training.batch_size,
        epochs=config.training.num_epochs,
        validation_data=(X_validation, Y_validation),
    )

    rnn_eval(model, X_test, Y_test, config, tag)


def hmm_train_and_evaluate(
    test_words,
    trans,
    emis,
    lexicon,
    test_tags,
    config,
    err_analyse=True,
    unk_cnt=True,
):

    pred_tags, oov_list = viterbi_decode(
        test_words,  # includes BOS/EOS
        trans,
        emis,
        lexicon,  # train-only word→tags
        return_oov=True,
    )

    false_idxs = hmm_eval(test_tags, pred_tags)

    if err_analyse:
        error_analysis(
            oov_list,
            false_idxs,
            test_words,
            test_tags,
            pred_tags,
            config,
        )
    if unk_cnt:
        unk_counter(false_idxs, test_words, oov_list)
