#include "models/gaussian_nb.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

void GaussianNBClassifier::fit(const Dataset& train) {
  if (train.empty()) throw std::runtime_error("GaussianNBClassifier::fit: empty training set");
  if (train.X.size() != train.y.size()) throw std::runtime_error("GaussianNBClassifier::fit: X/y size mismatch");
  if (train.n_features <= 0) throw std::runtime_error("GaussianNBClassifier::fit: invalid n_features");
  if (train.n_classes <= 1) throw std::runtime_error("GaussianNBClassifier::fit: invalid n_classes");
  if (p_.var_smoothing < 0.0) throw std::runtime_error("GaussianNBClassifier::fit: var_smoothing must be >= 0");

  d_ = train.n_features;
  K_ = train.n_classes;

  const size_t n = train.size();

  std::vector<int> counts(static_cast<size_t>(K_), 0);
  mean_.assign(static_cast<size_t>(K_), std::vector<double>(static_cast<size_t>(d_), 0.0));
  std::vector<std::vector<double>> sumsq(static_cast<size_t>(K_),
                                         std::vector<double>(static_cast<size_t>(d_), 0.0));

  for (size_t i = 0; i < n; ++i) {
    const auto& x = train.X[i];
    const int y = train.y[i];

    if (static_cast<int>(x.size()) != d_) throw std::runtime_error("GaussianNBClassifier::fit: feature size mismatch");
    if (y < 0 || y >= K_) throw std::runtime_error("GaussianNBClassifier::fit: label out of range");

    counts[static_cast<size_t>(y)] += 1;
    for (int j = 0; j < d_; ++j) {
      const double v = x[static_cast<size_t>(j)];
      mean_[static_cast<size_t>(y)][static_cast<size_t>(j)] += v;
      sumsq[static_cast<size_t>(y)][static_cast<size_t>(j)] += v * v;
    }
  }

  log_prior_.assign(static_cast<size_t>(K_), -std::numeric_limits<double>::infinity());
  var_.assign(static_cast<size_t>(K_), std::vector<double>(static_cast<size_t>(d_), 0.0));

  for (int k = 0; k < K_; ++k) {
    const int nk = counts[static_cast<size_t>(k)];
    if (nk <= 0) throw std::runtime_error("GaussianNBClassifier::fit: a class has zero samples");
    const double inv_nk = 1.0 / static_cast<double>(nk);

    log_prior_[static_cast<size_t>(k)] = std::log(static_cast<double>(nk) / static_cast<double>(n));

    for (int j = 0; j < d_; ++j) {
      const double m = mean_[static_cast<size_t>(k)][static_cast<size_t>(j)] * inv_nk;
      double v = sumsq[static_cast<size_t>(k)][static_cast<size_t>(j)] * inv_nk - m * m;
      if (v < 0.0) v = 0.0;
      v += p_.var_smoothing;
      mean_[static_cast<size_t>(k)][static_cast<size_t>(j)] = m;
      var_[static_cast<size_t>(k)][static_cast<size_t>(j)] = v;
    }
  }
}

std::vector<int> GaussianNBClassifier::predict(const Dataset& ds) const {
  if (ds.empty()) return {};
  if (d_ <= 0 || K_ <= 0) throw std::runtime_error("GaussianNBClassifier::predict: model not fitted");
  if (ds.n_features != d_) throw std::runtime_error("GaussianNBClassifier::predict: feature count mismatch");

  const double pi = std::acos(-1.0);
  const double log2pi = std::log(2.0 * pi);

  std::vector<int> pred;
  pred.reserve(ds.size());

  for (const auto& x : ds.X) {
    if (static_cast<int>(x.size()) != d_) throw std::runtime_error("GaussianNBClassifier::predict: feature size mismatch");

    int best_k = 0;
    double best_score = -std::numeric_limits<double>::infinity();

    for (int k = 0; k < K_; ++k) {
      double s = log_prior_.at(static_cast<size_t>(k));

      for (int j = 0; j < d_; ++j) {
        const double mu = mean_[static_cast<size_t>(k)][static_cast<size_t>(j)];
        const double var = var_[static_cast<size_t>(k)][static_cast<size_t>(j)];
        const double diff = x[static_cast<size_t>(j)] - mu;
        s += -0.5 * (log2pi + std::log(var) + (diff * diff) / var);
      }

      if (s > best_score) {
        best_score = s;
        best_k = k;
      }
    }

    pred.push_back(best_k);
  }

  return pred;
}
