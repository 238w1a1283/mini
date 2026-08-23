from collections import Counter


# Confidence threshold
CONFIDENCE_THRESHOLD = 0.50


def majority_vote(predictions):

    print("\n========== MAJORITY VOTING ==========")

    if len(predictions) == 0:
        raise ValueError("No predictions received.")

    print("Number of predictions:", len(predictions))

    # -------------------------------------------------
    # Extract predicted words
    # -------------------------------------------------

    words = [word for word, confidence in predictions]

    # -------------------------------------------------
    # Count votes
    # -------------------------------------------------

    vote_counts = Counter(words)

    print("Vote counts:", vote_counts)

    # -------------------------------------------------
    # Find majority word
    # -------------------------------------------------

    majority_word, majority_count = vote_counts.most_common(1)[0]

    vote_confidence = majority_count / len(words)

    print("Majority Word:", majority_word)
    print(f"Vote Confidence: {vote_confidence * 100:.2f}%")

    # -------------------------------------------------
    # Calculate average model confidence
    # -------------------------------------------------

    model_confidences = [
        confidence
        for word, confidence in predictions
    ]

    average_model_confidence = sum(
        model_confidences
    ) / len(model_confidences)

    print(
        f"Average Model Confidence: "
        f"{average_model_confidence * 100:.2f}%"
    )

    print(
        f"Confidence Threshold: "
        f"{CONFIDENCE_THRESHOLD * 100:.2f}%"
    )

    # -------------------------------------------------
    # Confidence Check
    # -------------------------------------------------

    if average_model_confidence >= CONFIDENCE_THRESHOLD:

        final_word = majority_word
        status = "accepted"

        print("Confidence Check: PASSED")
        print("Accepted Prediction:", final_word)

    else:

        final_word = "uncertain"
        status = "rejected"

        print("Confidence Check: FAILED")
        print("Rejected Prediction:", majority_word)
        print("Accepted Prediction: uncertain")

    print("========================================")

    # -------------------------------------------------
    # Class-wise average confidence: for every word that
    # received at least one vote, the average of its own
    # per-window confidences. This is real data already
    # produced by predict_windows() (not a full softmax
    # distribution, but a genuine per-class confidence
    # figure) - safe to expose alongside vote_counts.
    # -------------------------------------------------

    class_avg_confidence = {}
    for word, confidence in predictions:
        class_avg_confidence.setdefault(word, []).append(confidence)
    class_avg_confidence = {
        word: sum(confs) / len(confs)
        for word, confs in class_avg_confidence.items()
    }

    # -------------------------------------------------
    # Return complete result
    #
    # NOTE: final_word / top_candidate / vote_confidence /
    # model_confidence / threshold / status are UNCHANGED -
    # same values, same computation as before. Only two new
    # keys are added below, built from data this function
    # already computes internally (vote_counts, per-class
    # confidence averages). No voting/decision logic changed.
    # -------------------------------------------------

    return {
        "final_word": final_word,
        "top_candidate": majority_word,
        "vote_confidence": vote_confidence,
        "model_confidence": average_model_confidence,
        "threshold": CONFIDENCE_THRESHOLD,
        "status": status,
        "vote_counts": dict(vote_counts),
        "class_avg_confidence": class_avg_confidence,
    }