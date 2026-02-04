#include "models/softmax_regression.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>

static std::vector<double> softmax(const std::vector<double>& logits) {
  if (logits.empty()) return {};

  double max_logit = *std::max_element(logits.begin(), logits.end());
  std::vector<double> exps(logits.size(), 0.0);
  double sum = 0.0;
  for (size_t k = 0; k < logits.size(); ++k) {
    exps[k] = std::exp(logits[k] - max_logit);
    sum += exps[k];
  }
  if (sum <= 0.0) sum = 1.0;
  for (double& v : exps) v /= sum;
  return exps;
}

static double cross_entropy_sample(const std::vector<double>& probs, int y) {
  const double eps = 1e-12;
  double p = probs.at(static_cast<size_t>(y));
  if (p < eps) p = eps;
  if (p > 1.0 - eps) p = 1.0 - eps;
  return -std::log(p);
}

void SoftmaxRegression::fit(const Dataset& train) {
  if (train.empty()) throw std::runtime_error("SoftmaxRegression::fit: empty training set");
  if (train.n_features <= 0) throw std::runtime_error("SoftmaxRegression::fit: invalid n_features");
  if (train.n_classes <= 1) throw std::runtime_error("SoftmaxRegression::fit: invalid n_classes");
  if (train.X.size() != train.y.size()) throw std::runtime_error("SoftmaxRegression::fit: X/y size mismatch");

  d_ = train.n_features;
  K_ = train.n_classes;

  std::mt19937 rng(p_.seed);
  std::normal_distribution<double> nd(0.0, 0.01);

  W_.assign(d_, std::vector<double>(K_, 0.0));
  b_.assign(K_, 0.0);

  for (int j = 0; j < d_; ++j) {
    for (int k = 0; k < K_; ++k) {
      W_[j][k] = nd(rng);
    }
  }

  const size_t n = train.size();

  std::vector<std::vector<double>> dW(d_, std::vector<double>(K_, 0.0));
  std::vector<double> db(K_, 0.0);

  for (int epoch = 1; epoch <= p_.epochs; ++epoch) {
    for (int j = 0; j < d_; ++j) std::fill(dW[j].begin(), dW[j].end(), 0.0);
    std::fill(db.begin(), db.end(), 0.0);
    double loss = 0.0;

    for (size_t i = 0; i < n; ++i) {
      const auto& x = train.X[i];
      const int y = train.y[i];

      if (static_cast<int>(x.size()) != d_) {
        throw std::runtime_error("SoftmaxRegression::fit: row has wrong feature count");
      }
      if (y < 0 || y >= K_) {
        throw std::runtime_error("SoftmaxRegression::fit: label out of range");
      }

      std::vector<double> logits(K_, 0.0);
      for (int k = 0; k < K_; ++k) logits[k] = b_[k];
      for (int j = 0; j < d_; ++j) {
        double xj = x[j];
        for (int k = 0; k < K_; ++k) {
          logits[k] += xj * W_[j][k];
        }
      }

      std::vector<double> p = softmax(logits);
      loss += cross_entropy_sample(p, y);

      for (int k = 0; k < K_; ++k) {
        double diff = p[k] - ((k == y) ? 1.0 : 0.0);
        db[k] += diff;
        for (int j = 0; j < d_; ++j) {
          dW[j][k] += x[j] * diff;
        }
      }
    }

    for (int j = 0; j < d_; ++j) {
      for (int k = 0; k < K_; ++k) {
        dW[j][k] /= static_cast<double>(n);
      }
    }
    for (int k = 0; k < K_; ++k) db[k] /= static_cast<double>(n);

    if (p_.l2 > 0.0) {
      for (int j = 0; j < d_; ++j) {
        for (int k = 0; k < K_; ++k) {
          dW[j][k] += p_.l2 * W_[j][k];
        }
      }
    }

    for (int j = 0; j < d_; ++j) {
      for (int k = 0; k < K_; ++k) {
        W_[j][k] -= p_.learning_rate * dW[j][k];
      }
    }
    for (int k = 0; k < K_; ++k) {
      b_[k] -= p_.learning_rate * db[k];
    }

    if (p_.verbose_every > 0 && (epoch == 1 || epoch == p_.epochs || (epoch % p_.verbose_every == 0))) {
      double avg_loss = loss / static_cast<double>(n);

      double reg = 0.0;
      if (p_.l2 > 0.0) {
        double sumsq = 0.0;
        for (int j = 0; j < d_; ++j) {
          for (int k = 0; k < K_; ++k) sumsq += W_[j][k] * W_[j][k];
        }
        reg = 0.5 * p_.l2 * sumsq;
      }

      std::cout << "epoch " << std::setw(4) << epoch
                << " | loss=" << std::fixed << std::setprecision(6) << (avg_loss + reg)
                << "\n";
    }
  }
}

std::vector<int> SoftmaxRegression::predict(const Dataset& ds) const {
  if (ds.empty()) return {};
  if (d_ <= 0 || K_ <= 0) throw std::runtime_error("SoftmaxRegression::predict: model not fitted");
  if (ds.n_features != d_) throw std::runtime_error("SoftmaxRegression::predict: feature count mismatch");

  std::vector<int> pred;
  pred.reserve(ds.size());

  for (const auto& x : ds.X) {
    if (static_cast<int>(x.size()) != d_) {
      throw std::runtime_error("SoftmaxRegression::predict: row has wrong feature count");
    }

    std::vector<double> logits(K_, 0.0);
    for (int k = 0; k < K_; ++k) logits[k] = b_[k];
    for (int j = 0; j < d_; ++j) {
      double xj = x[j];
      for (int k = 0; k < K_; ++k) {
        logits[k] += xj * W_[j][k];
      }
    }

    int best_k = 0;
    double best_v = logits[0];
    for (int k = 1; k < K_; ++k) {
      if (logits[k] > best_v) {
        best_v = logits[k];
        best_k = k;
      }
    }
    pred.push_back(best_k);
  }

  return pred;
}
