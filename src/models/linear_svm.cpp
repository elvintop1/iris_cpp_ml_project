#include "models/linear_svm.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>

static double dot_vec(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) throw std::runtime_error("LinearSVM: dot size mismatch");
  double s = 0.0;
  for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
  return s;
}

static double hinge(double margin) {
  const double v = 1.0 - margin;
  return (v > 0.0) ? v : 0.0;
}

void LinearSVMClassifier::fit(const Dataset& train) {
  if (train.empty()) throw std::runtime_error("LinearSVMClassifier::fit: empty training set");
  if (train.X.size() != train.y.size()) throw std::runtime_error("LinearSVMClassifier::fit: X/y size mismatch");
  if (train.n_features <= 0) throw std::runtime_error("LinearSVMClassifier::fit: invalid n_features");
  if (train.n_classes <= 1) throw std::runtime_error("LinearSVMClassifier::fit: invalid n_classes");
  if (p_.learning_rate <= 0.0) throw std::runtime_error("LinearSVMClassifier::fit: learning_rate must be > 0");
  if (p_.epochs <= 0) throw std::runtime_error("LinearSVMClassifier::fit: epochs must be > 0");
  if (p_.lambda < 0.0) throw std::runtime_error("LinearSVMClassifier::fit: lambda must be >= 0");

  d_ = train.n_features;
  K_ = train.n_classes;

  W_.assign(static_cast<size_t>(K_), std::vector<double>(static_cast<size_t>(d_), 0.0));
  b_.assign(static_cast<size_t>(K_), 0.0);

  std::mt19937 rng(p_.seed);

  const size_t n = train.size();
  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);

  for (int epoch = 1; epoch <= p_.epochs; ++epoch) {
    std::shuffle(order.begin(), order.end(), rng);

    for (size_t oi = 0; oi < n; ++oi) {
      const int i = order[oi];
      const auto& x = train.X.at(static_cast<size_t>(i));
      const int y = train.y.at(static_cast<size_t>(i));

      if (static_cast<int>(x.size()) != d_) throw std::runtime_error("LinearSVMClassifier::fit: feature size mismatch");
      if (y < 0 || y >= K_) throw std::runtime_error("LinearSVMClassifier::fit: label out of range");

      for (int k = 0; k < K_; ++k) {
        const int ybin = (y == k) ? 1 : -1;
        const double score = dot_vec(W_[static_cast<size_t>(k)], x) + b_[static_cast<size_t>(k)];
        const double margin = static_cast<double>(ybin) * score;

        const double lr = p_.learning_rate;
        const double lam = p_.lambda;

        if (margin >= 1.0) {
          if (lam > 0.0) {
            for (int j = 0; j < d_; ++j) {
              W_[static_cast<size_t>(k)][static_cast<size_t>(j)] -= lr * lam * W_[static_cast<size_t>(k)][static_cast<size_t>(j)];
            }
          }
        } else {
          for (int j = 0; j < d_; ++j) {
            double w = W_[static_cast<size_t>(k)][static_cast<size_t>(j)];
            const double grad = (lam * w) - static_cast<double>(ybin) * x[static_cast<size_t>(j)];
            W_[static_cast<size_t>(k)][static_cast<size_t>(j)] = w - lr * grad;
          }
          b_[static_cast<size_t>(k)] += lr * static_cast<double>(ybin);
        }
      }
    }

    if (p_.verbose_every > 0 && (epoch == 1 || epoch == p_.epochs || (epoch % p_.verbose_every == 0))) {
      double reg = 0.0;
      if (p_.lambda > 0.0) {
        double sumsq = 0.0;
        for (int k = 0; k < K_; ++k) {
          for (int j = 0; j < d_; ++j) {
            const double w = W_[static_cast<size_t>(k)][static_cast<size_t>(j)];
            sumsq += w * w;
          }
        }
        reg = 0.5 * p_.lambda * sumsq;
      }

      double loss = 0.0;
      for (size_t i = 0; i < n; ++i) {
        const auto& x = train.X[i];
        const int y = train.y[i];
        for (int k = 0; k < K_; ++k) {
          const int ybin = (y == k) ? 1 : -1;
          const double score = dot_vec(W_[static_cast<size_t>(k)], x) + b_[static_cast<size_t>(k)];
          loss += hinge(static_cast<double>(ybin) * score);
        }
      }
      const double avg_loss = loss / (static_cast<double>(n) * static_cast<double>(K_));
      const double obj = reg + avg_loss;

      std::cout << "epoch " << std::setw(4) << epoch
                << " | obj=" << std::fixed << std::setprecision(6) << obj
                << " (hinge=" << avg_loss << ", reg=" << reg << ")\n";
    }
  }
}

std::vector<int> LinearSVMClassifier::predict(const Dataset& ds) const {
  if (ds.empty()) return {};
  if (d_ <= 0 || K_ <= 0) throw std::runtime_error("LinearSVMClassifier::predict: model not fitted");
  if (ds.n_features != d_) throw std::runtime_error("LinearSVMClassifier::predict: feature count mismatch");

  std::vector<int> pred;
  pred.reserve(ds.size());

  for (const auto& x : ds.X) {
    if (static_cast<int>(x.size()) != d_) throw std::runtime_error("LinearSVMClassifier::predict: feature size mismatch");

    int best_k = 0;
    double best_score = dot_vec(W_[0], x) + b_[0];
    for (int k = 1; k < K_; ++k) {
      const double s = dot_vec(W_[static_cast<size_t>(k)], x) + b_[static_cast<size_t>(k)];
      if (s > best_score) {
        best_score = s;
        best_k = k;
      }
    }
    pred.push_back(best_k);
  }

  return pred;
}
