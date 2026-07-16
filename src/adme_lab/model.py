from sklearn.neural_network import MLPClassifier, MLPRegressor

SEED = 0
HIDDEN = (128, 32)


def train_reg(X, y):
    m = MLPRegressor(hidden_layer_sizes=HIDDEN, max_iter=500, early_stopping=True,
                     random_state=SEED)
    m.fit(X, y)
    return m


def train_clf(X, y):
    m = MLPClassifier(hidden_layer_sizes=HIDDEN, max_iter=500, early_stopping=True,
                      random_state=SEED)
    m.fit(X, y)
    return m
