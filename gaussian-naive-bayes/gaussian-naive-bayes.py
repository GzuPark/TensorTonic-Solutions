import math

def gaussian_naive_bayes(X_train: list, y_train: list, X_test: list) -> list:
    """
    Returns a predicted class label for every test sample.
    """
    n = len(X_train)
    d = len(X_train[0])
    eps = 1e-9
    stats = []

    for c in sorted(set(y_train)):
        rows = [x for x, y in zip(X_train, y_train) if y == c]
        n_c = len(rows)
        means = [sum(row[j] for row in rows) / n_c for j in range(d)]
        variances = [
            sum((row[j] - means[j]) ** 2 for row in rows) / n_c + eps for j in range(d)
        ]
        stats.append((int(c), math.log(n_c / n), means, variances))

    predictions = []

    for x in X_test:
        best_class = None
        best_score = -math.inf

        for c, log_prior, means, variances in stats:
            score = log_prior
            for j in range(d):
                score -= 0.5 * math.log(2 * math.pi * variances[j])
                score -= (x[j] - means[j]) ** 2 / (2 * variances[j])

            if score > best_score:
                best_class = c
                best_score = score

        predictions.append(best_class)

    return predictions
