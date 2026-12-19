def decision_tree_split(X: list, y: list) -> list:
    """
    Returns the best feature index and threshold.
    """
    n = len(y)
    totals = {}

    for label in y:
        totals[label] = totals.get(label, 0) + 1

    total_squares = sum(count * count for count in totals.values())
    best_num = -1
    best_den = 1
    best_split = []

    for feature in range(len(X[0])):
        column = [row[feature] for row in X]
        order = sorted(range(n), key=column.__getitem__)
        left_counts = dict.fromkeys(totals, 0)
        left_squares = 0
        right_squares = total_squares

        for position in range(n - 1):
            index = order[position]
            label = y[index]
            count = left_counts[label]
            left_counts[label] = count + 1
            left_squares += 2 * count + 1
            right_squares -= 2 * (totals[label] - count) - 1

            value = column[index]
            next_value = column[order[position + 1]]

            if value == next_value:
                continue

            left_size = position + 1
            right_size = n - left_size
            num = left_squares * right_size + right_squares * left_size
            den = left_size * right_size

            if num * best_den > best_num * den:
                best_num = num
                best_den = den
                best_split = [feature, (value + next_value) / 2]

    return best_split
