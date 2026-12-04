import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector):
    x = np.asarray(feature_vector, dtype=float)
    y = np.asarray(target_vector)
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    valid = np.flatnonzero(x[:-1] < x[1:])
    if not len(valid):
        return np.array([]), np.array([]), None, None
    n_left = valid + 1
    n_right = len(y) - n_left
    positives_left = np.cumsum(y, dtype=np.int64)[valid]
    positives_right = np.sum(y) - positives_left
    p_left = positives_left / n_left
    p_right = positives_right / n_right
    ginis = -(n_left * (2 * p_left * (1 - p_left)) + n_right * (2 * p_right * (1 - p_right))) / len(y)
    thresholds = x[valid] / 2 + x[valid + 1] / 2
    thresholds = np.where(thresholds <= x[valid], x[valid + 1], thresholds)
    best = np.argmax(ginis)
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or not len(y):
            raise ValueError('Некорректные размеры X или y')
        if len(self.feature_types) != X.shape[1] or not set(self.feature_types) <= {'real', 'categorical'}:
            raise ValueError('Нужно указать тип каждого признака')
        if not np.all(np.isin(y, [0, 1])):
            raise ValueError('Поддерживается бинарная классификация с метками 0 и 1')
        if self.max_depth is not None and (not isinstance(self.max_depth, int) or self.max_depth < 1):
            raise ValueError('max_depth должен быть положительным целым числом')
        for name, minimum in [('min_samples_split', 2), ('min_samples_leaf', 1)]:
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or value < minimum):
                raise ValueError(f'{name} должен быть целым числом не меньше {minimum}')
        self._tree = {}
        self.n_features_in_ = X.shape[1]
        self.classes_ = np.unique(y)
        self._fit_node(X, y.astype(int), self._tree, 0)
        return self

    def _fit_node(self, X, y, node, depth):
        # При равенстве голосов выбираем класс 0.
        node['class'] = int(np.mean(y) > 0.5)
        if (np.all(y == y[0]) or
            (self.max_depth is not None and depth >= self.max_depth) or
            len(y) < (self.min_samples_split or 2)):
            node['type'] = 'terminal'
            return
        best = None
        leaf_size = self.min_samples_leaf or 1
        for feature, kind in enumerate(self.feature_types):
            values = X[:, feature]
            ordered_categories = None
            if kind == 'categorical':
                categories, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
                positives = np.bincount(inverse, weights=y, minlength=len(categories))
                category_order = np.argsort(positives / counts, kind='stable')
                ordered_categories = categories[category_order]
                ranks = np.empty(len(categories), dtype=int)
                ranks[category_order] = np.arange(len(categories))
                values = ranks[inverse]
            thresholds, scores, _, _ = find_best_split(values, y)
            if not len(thresholds):
                continue
            sorted_values = np.sort(values)
            sizes = np.searchsorted(sorted_values, thresholds, side='left')
            valid = (sizes >= leaf_size) & (len(y) - sizes >= leaf_size)
            if not np.any(valid):
                continue
            indices = np.flatnonzero(valid)
            i = indices[np.argmax(scores[valid])]
            if best is None or scores[i] > best[0]:
                left = values < thresholds[i]
                selected = (ordered_categories[np.arange(len(ordered_categories)) < thresholds[i]]
                            if ordered_categories is not None else None)
                best = (scores[i], feature, thresholds[i], left, selected)
        if best is None:
            node['type'] = 'terminal'
            return
        _, feature, threshold, left, categories = best
        node.update(type='nonterminal', feature_split=feature)
        if categories is None:
            node['threshold'] = threshold
        else:
            node['categories_split'] = set(categories.tolist())
        node['left_child'], node['right_child'] = {}, {}
        self._fit_node(X[left], y[left], node['left_child'], depth + 1)
        self._fit_node(X[~left], y[~left], node['right_child'], depth + 1)

    def _predict_node(self, x, node):
        while node['type'] != 'terminal':
            feature = node['feature_split']
            left = (x[feature] < node['threshold'] if 'threshold' in node else x[feature] in node['categories_split'])
            node = node['left_child' if left else 'right_child']
        return node['class']

    def predict(self, X):
        X = np.asarray(X)
        if not hasattr(self, '_tree'):
            raise ValueError('Сначала обучите дерево')
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError('Некорректная форма X')
        return np.array([self._predict_node(x, self._tree) for x in X])

    def get_depth(self):
        def depth(node):
            if node['type'] == 'terminal':
                return 0
            return 1 + max(depth(node['left_child']), depth(node['right_child']))
        return depth(self._tree)
