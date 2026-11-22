import numpy
from sklearn import compose, ensemble, neural_network

_ENSEMBLE_SIZE = 5


def get_model():
    # A single small network is unstable across seeds: averaging several stabilizes predictions
    return ensemble.VotingRegressor(
        [(f"mlp_{seed}", _get_regressor(seed)) for seed in range(_ENSEMBLE_SIZE)]
    )


def _get_regressor(random_state=0):
    return neural_network.MLPRegressor(
        hidden_layer_sizes=8,
        learning_rate="adaptive",
        learning_rate_init=0.065,
        random_state=random_state,
    )


def _get_relu_regressor():
    return compose.TransformedTargetRegressor(
        regressor=_get_regressor(), func=None, inverse_func=_relu
    )


def _relu(x):
    return numpy.maximum(x, 0)
