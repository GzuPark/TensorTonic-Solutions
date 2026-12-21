def ordinal_encoding(values: list, ordering: list) -> list:
    """
    Returns the ordinal index of every input value.
    """
    rank = {category: index for index, category in enumerate(ordering)}
    return [rank[value] for value in values]
