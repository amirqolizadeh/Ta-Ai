# -*- coding: utf-8 -*-
"""Bernoulli Naive Bayes with Laplace smoothing, from scratch vs sklearn."""
import numpy as np
from sklearn.naive_bayes import BernoulliNB


class ManualBernoulliNB:
    def __init__(self, alpha=1.0):
        if alpha <= 0:
            raise ValueError('alpha must be positive')
        self.alpha = alpha

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_, counts = np.unique(y, return_counts=True)
        self.class_prior_ = counts / len(y)
        # P(x_j=1 | class) = (count + alpha)/(class_count + 2*alpha)
        self.feature_prob_ = np.array([
            (X[y == c].sum(axis=0) + self.alpha) /
            (n + 2 * self.alpha)
            for c, n in zip(self.classes_, counts)
        ])
        return self

    def joint_log_likelihood(self, X):
        X = np.atleast_2d(np.asarray(X))
        p = self.feature_prob_
        return (X @ np.log(p).T + (1-X) @ np.log1p(-p).T
                + np.log(self.class_prior_))

    def predict_proba(self, X):
        scores = self.joint_log_likelihood(X)
        scores = np.exp(scores - scores.max(axis=1, keepdims=True))
        return scores / scores.sum(axis=1, keepdims=True)

    def predict(self, X):
        scores = self.joint_log_likelihood(X)
        return self.classes_[np.isclose(scores, scores.max(axis=1, keepdims=True), rtol=0, atol=1e-12).argmax(axis=1)]


def main():
    # Features: winner, free, meeting (presence=1, absence=0)
    # Labels: 1=Spam, 0=Not Spam
    X_train = np.array([[1, 1, 0], [1, 0, 0],
                        [0, 1, 1], [0, 0, 1]])
    y_train = np.array([1, 1, 0, 0])
    X_test = np.array([[1, 1, 1]])
    names = ['Not Spam', 'Spam']
    features = ['Winner', 'Free', 'Meeting']
    manual = ManualBernoulliNB(alpha=1).fit(X_train, y_train)
    ready = BernoulliNB(alpha=1, binarize=None).fit(X_train, y_train)
    print('Training data:\n', X_train)
    print('Labels:', y_train)
    print('\nClass priors and conditional probabilities:')
    for i, c in enumerate(manual.classes_):
        print(f'\n{names[c]}: prior = {manual.class_prior_[i]:.6f}')
        for f, p in zip(features, manual.feature_prob_[i]):
            print(f'  {f}: P(present)={p:.6f}, P(absent)={1-p:.6f}')
    print('\nNew email:', X_test[0])
    scores = np.exp(manual.joint_log_likelihood(X_test))[0]
    a, b = manual.predict_proba(X_test)[0], ready.predict_proba(X_test)[0]
    for i, c in enumerate(manual.classes_):
        print(f'{names[c]}: joint={scores[i]:.6f}, manual={a[i]:.6f}, sklearn={b[i]:.6f}')
    print('Manual prediction:', names[manual.predict(X_test)[0]])
    print('Sklearn prediction:', names[ready.predict(X_test)[0]])
    # Verify agreement on all eight possible binary feature combinations.
    all_inputs = np.array([[i, j, k] for i in range(2) for j in range(2) for k in range(2)])
    np.testing.assert_allclose(manual.predict_proba(all_inputs), ready.predict_proba(all_inputs))
    probs = manual.predict_proba(all_inputs)
    unique = ~np.isclose(probs[:, 0], probs[:, 1])
    np.testing.assert_array_equal(manual.predict(all_inputs)[unique], ready.predict(all_inputs)[unique])
    print('\nAll 8 inputs: probabilities agree; non-tied predictions agree.')
    print('Note: equal posterior probabilities are resolved by choosing class 0.')


if __name__ == '__main__':
    main()
