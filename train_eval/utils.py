def rnn_eval(model, X_test, Y_test, config, tag):
    print()
    print(f"Evaluate best {tag} model on test data:")
    results = model.evaluate(X_test, Y_test, batch_size=config.training.batch_size)
    print(f"Accuracy: %{round(100*results[1],2)}")
    print(f"Loss: {round(results[0],4)}")
    print("---" * 15)


def hmm_eval(test_tags, predicted_tags):
    true_count = 0
    false_count = 0
    false_idxs = []
    for i in range(len(test_tags)):
        true_tag = test_tags[i]
        pred_tag = predicted_tags[i]
        for j in range(len(true_tag)):
            if true_tag[j] == pred_tag[j]:
                true_count += 1
            else:
                false_idxs.append((i, j))
                false_count += 1
    print("---" * 15)
    print(
        f"HMM Accuracy on the test set: %{round(100*true_count/(true_count+false_count),2)}"
    )
    print("---" * 15)
    return false_idxs
