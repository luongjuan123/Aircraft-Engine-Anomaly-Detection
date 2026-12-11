import numpy as np
from scipy.stats import multivariate_normal


class GaussianMixtures(object):

    def __init__(self, k=3, max_iter=100, eps=1e-4, reg_cov=1e-6, random_state=None):
        self.k = k
        self.max_iter = max_iter
        self.eps = eps
        self.reg_cov = reg_cov
        self.random_state = random_state

        self.mu = None
        self.sigma = None
        self.phi = None
        self.w = None

    def _weighted_pdfs(self, X):
        pdfs = np.column_stack([
            multivariate_normal.pdf(X, mean=self.mu[j], cov=self.sigma[j])
            for j in range(self.k)
        ])
        return pdfs * self.phi

    def e_step(self, X):
        weighted_pdfs = self._weighted_pdfs(X)
        total_prob = np.sum(weighted_pdfs, axis=1, keepdims=True)
        return weighted_pdfs / total_prob

    def m_step(self, X):
        m, n = X.shape
        w_sum = np.sum(self.w, axis=0)
        self.phi = w_sum / m
        self.mu = (self.w.T @ X) / w_sum[:, None]

        diff = X[:, None, :] - self.mu[None, :, :]
        weighted_cov = np.einsum('ij,ijp,ijq->jpq', self.w, diff, diff)

        self.sigma = (
            weighted_cov / w_sum[:, None, None]
            + self.reg_cov * np.eye(n)
        )

    def fit(self, X):
        m, n = X.shape
        rng = np.random.default_rng(self.random_state)

        random_idx = rng.choice(m, size=self.k, replace=False)
        self.mu = X[random_idx].copy()
        self.sigma = np.tile(np.eye(n), (self.k, 1, 1))
        self.phi = np.full(self.k, 1.0 / self.k)

        prev_log_likelihood = -np.inf

        for _ in range(self.max_iter):
            self.w = self.e_step(X)
            self.m_step(X)

            current_log_likelihood = np.sum(np.log(self.pred(X) + 1e-12))

            if abs(current_log_likelihood - prev_log_likelihood) < self.eps:
                break

            prev_log_likelihood = current_log_likelihood

        return self

    def pred(self, X):
        return np.sum(self._weighted_pdfs(X), axis=1)
