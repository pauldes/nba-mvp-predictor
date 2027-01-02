import pandas


def share(series: pandas.Series):
    """Compute the share of each value in the series by its share of the series total

    Args:
        series (pandas.Series): Series

    Returns:
        pandas.Series: Series of shares (total is 1)
    """
    return series / series.sum()
