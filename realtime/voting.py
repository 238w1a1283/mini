from collections import Counter

def majority_vote(predictions):

    print("Inside majority_vote")
    print("Length:", len(predictions))

    if len(predictions) == 0:
        raise ValueError("No predictions received.")

    print(predictions[:5])

    words = [word for word, conf in predictions]

    print("Words extracted")

    counter = Counter(words)

    print(counter)

    final_word = counter.most_common(1)[0][0]

    confidence = counter[final_word] / len(words)

    print("Returning result")

    return final_word, confidence