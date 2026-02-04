#include "models/lda.hpp"

#include "utils/linalg.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

void LDAClassifier::fit(const Dataset& train) {
  if (train.empty()) throw std::runtime_error("LDAClassifier::fit: empty training set");
  if (train.X.size() != train.y.size()) throw std::runtime_error("LDAClassifier::fit: X/y size mismatch");
  if (train.n_features <= 0) throw std::runtime_error("LDAClassifier::fit: invalid n_features");
  if (train.n_classes <= 1) throw std::runtime_error("LDAClassifier::fit: invalid n_classes");
  if (p_.cov_reg < 0.0) throw std::runtime_error("LDAClassifier::fit: cov_reg must be >= 0");

  d_ = train.n_features;
  K_ = train.n_classes;
  const size_t n = train.size();

  std::vector<int> counts(static_cast<size_t>(K_), 0);
  mu_.assign(static_cast<size_t>(K_), std::vector<double>(static_cast<size_t>(d_), 0.0));

  for (size_t i = 0; i < n; ++i) {
    const auto& x = train.X[i];
    const int y = train.y[i];

    if (static_cast<int>(x.size()) != d_) throw std::runtime_error("LDAClassifier::fit: feature size mismatch");
    if (y < 0 || y >= K_) throw std::runtime_error("LDAClassifier::fit: label out of range");

    counts[static_cast<size_t>(y)] += 1;
    for (int j = 0; j < d_; ++j) {
      mu_[static_cast<size_t>(y)][static_cast<size_t>(j)] += x[static_cast<size_t>(j)];
    }
  }

  for (int k = 0; k < K_; ++k) {
    int nk = counts[static_cast<size_t>(k)];
    if (nk <= 0) throw std::runtime_error("LDAClassifier::fit: a class has zero samples");
    const double inv_nk = 1.0 / static_cast<double>(nk);
    for (int j = 0; j < d_; ++j) {
      mu_[static_cast<size_t>(k)][static_cast<size_t>(j)] *= inv_nk;
    }
  }

  utils::Matrix cov = utils::make_matrix(d_, d_, 0.0);
  std::vector<double> diff(static_cast<size_t>(d_), 0.0);

  for (size_t i = 0; i < n; ++i) {
    const auto& x = train.X[i];
    const int y = train.y[i];
    const auto& mu = mu_[static_cast<size_t>(y)];

    for (int a = 0; a < d_; ++a) {
      diff[static_cast<size_t>(a)] = x[static_cast<size_t>(a)] - mu[static_cast<size_t>(a)];
    }

    for (int a = 0; a < d_; ++a) {
      for (int b = 0; b < d_; ++b) {
        cov[static_cast<size_t>(a)][static_cast<size_t>(b)] +=
            diff[static_cast<size_t>(a)] * diff[static_cast<size_t>(b)];
      }
    }
  }

  double denom = static_cast<double>(static_cast<int>(n) - K_);
  if (denom <= 0.0) denom = static_cast<double>(n);
  for (int a = 0; a < d_; ++a) {
    for (int b = 0; b < d_; ++b) {
      cov[static_cast<size_t>(a)][static_cast<size_t>(b)] /= denom;
    }
  }

  for (int a = 0; a < d_; ++a) {
    cov[static_cast<size_t>(a)][static_cast<size_t>(a)] += p_.cov_reg;
  }

  utils::Matrix inv_cov;
  double log_det = 0.0;
  if (!utils::invert_matrix(cov, inv_cov, log_det)) {
    throw std::runtime_error("LDAClassifier::fit: covariance matrix is singular (try increasing --cov_reg)");
  }

  w_.assign(static_cast<size_t>(K_), std::vector<double>(static_cast<size_t>(d_), 0.0));
  intercept_.assign(static_cast<size_t>(K_), 0.0);

  for (int k = 0; k < K_; ++k) {
    const double log_prior = std::log(static_cast<double>(counts[static_cast<size_t>(k)]) / static_cast<double>(n));
    w_[static_cast<size_t>(k)] = utils::mat_vec(inv_cov, mu_[static_cast<size_t>(k)]);
    const double quad = utils::dot(mu_[static_cast<size_t>(k)], w_[static_cast<size_t>(k)]);
    intercept_[static_cast<size_t>(k)] = -0.5 * quad + log_prior;
  }
}

std::vector<int> LDAClassifier::predict(const Dataset& ds) const {
  if (ds.empty()) return {};
  if (d_ <= 0 || K_ <= 0) throw std::runtime_error("LDAClassifier::predict: model not fitted");
  if (ds.n_features != d_) throw std::runtime_error("LDAClassifier::predict: feature count mismatch");

  std::vector<int> pred;
  pred.reserve(ds.size());

  for (const auto& x : ds.X) {
    if (static_cast<int>(x.size()) != d_) throw std::runtime_error("LDAClassifier::predict: feature size mismatch");

    int best_k = 0;
    double best_score = -std::numeric_limits<double>::infinity();

    for (int k = 0; k < K_; ++k) {
      double s = utils::dot(x, w_[static_cast<size_t>(k)]) + intercept_[static_cast<size_t>(k)];
      if (s > best_score) {
        best_score = s;
        best_k = k;
      }
    }

    pred.push_back(best_k);
  }

  return pred;
}
