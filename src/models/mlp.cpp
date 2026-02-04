#include "models/mlp.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>

static std::vector<double> softmax_vec(const std::vector<double>& logits) {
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

void MLPClassifier::fit(const Dataset& train) {
  if (train.empty()) throw std::runtime_error("MLPClassifier::fit: empty training set");
  if (train.X.size() != train.y.size()) throw std::runtime_error("MLPClassifier::fit: X/y size mismatch");
  if (train.n_features <= 0) throw std::runtime_error("MLPClassifier::fit: invalid n_features");
  if (train.n_classes <= 1) throw std::runtime_error("MLPClassifier::fit: invalid n_classes");
  if (p_.hidden_size <= 0) throw std::runtime_error("MLPClassifier::fit: hidden_size must be > 0");
  if (p_.learning_rate <= 0.0) throw std::runtime_error("MLPClassifier::fit: learning_rate must be > 0");
  if (p_.epochs <= 0) throw std::runtime_error("MLPClassifier::fit: epochs must be > 0");

  d_ = train.n_features;
  K_ = train.n_classes;
  H_ = p_.hidden_size;

  std::mt19937 rng(p_.seed);

  double std1 = std::sqrt(2.0 / static_cast<double>(d_));
  double std2 = std::sqrt(2.0 / static_cast<double>(H_));
  std::normal_distribution<double> nd1(0.0, std1);
  std::normal_distribution<double> nd2(0.0, std2);

  W1_.assign(static_cast<size_t>(d_), std::vector<double>(static_cast<size_t>(H_), 0.0));
  b1_.assign(static_cast<size_t>(H_), 0.0);
  W2_.assign(static_cast<size_t>(H_), std::vector<double>(static_cast<size_t>(K_), 0.0));
  b2_.assign(static_cast<size_t>(K_), 0.0);

  for (int j = 0; j < d_; ++j) {
    for (int h = 0; h < H_; ++h) {
      W1_[static_cast<size_t>(j)][static_cast<size_t>(h)] = nd1(rng);
    }
  }
  for (int h = 0; h < H_; ++h) {
    for (int k = 0; k < K_; ++k) {
      W2_[static_cast<size_t>(h)][static_cast<size_t>(k)] = nd2(rng);
    }
  }

  const size_t n = train.size();
  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);

  std::vector<double> z1(static_cast<size_t>(H_), 0.0);
  std::vector<double> a1(static_cast<size_t>(H_), 0.0);
  std::vector<double> logits(static_cast<size_t>(K_), 0.0);
  std::vector<double> probs;
  std::vector<double> delta2(static_cast<size_t>(K_), 0.0);
  std::vector<double> delta1(static_cast<size_t>(H_), 0.0);

  for (int epoch = 1; epoch <= p_.epochs; ++epoch) {
    std::shuffle(order.begin(), order.end(), rng);

    double loss = 0.0;

    for (size_t oi = 0; oi < n; ++oi) {
      const int i = order[oi];
      const auto& x = train.X.at(static_cast<size_t>(i));
      const int y = train.y.at(static_cast<size_t>(i));

      if (static_cast<int>(x.size()) != d_) throw std::runtime_error("MLPClassifier: feature size mismatch");
      if (y < 0 || y >= K_) throw std::runtime_error("MLPClassifier: label out of range");

      for (int h = 0; h < H_; ++h) {
        double s = b1_[static_cast<size_t>(h)];
        for (int j = 0; j < d_; ++j) {
          s += x[static_cast<size_t>(j)] * W1_[static_cast<size_t>(j)][static_cast<size_t>(h)];
        }
        z1[static_cast<size_t>(h)] = s;
        a1[static_cast<size_t>(h)] = (s > 0.0) ? s : 0.0;
      }

      for (int k = 0; k < K_; ++k) {
        double s = b2_[static_cast<size_t>(k)];
        for (int h = 0; h < H_; ++h) {
          s += a1[static_cast<size_t>(h)] * W2_[static_cast<size_t>(h)][static_cast<size_t>(k)];
        }
        logits[static_cast<size_t>(k)] = s;
      }

      probs = softmax_vec(logits);
      loss += cross_entropy_sample(probs, y);

      for (int k = 0; k < K_; ++k) {
        delta2[static_cast<size_t>(k)] = probs[static_cast<size_t>(k)] - ((k == y) ? 1.0 : 0.0);
      }

      for (int h = 0; h < H_; ++h) {
        double s = 0.0;
        for (int k = 0; k < K_; ++k) {
          s += W2_[static_cast<size_t>(h)][static_cast<size_t>(k)] * delta2[static_cast<size_t>(k)];
        }
        const double grad_relu = (z1[static_cast<size_t>(h)] > 0.0) ? 1.0 : 0.0;
        delta1[static_cast<size_t>(h)] = s * grad_relu;
      }

      const double lr = p_.learning_rate;
      const double l2 = p_.l2;

      for (int k = 0; k < K_; ++k) {
        b2_[static_cast<size_t>(k)] -= lr * delta2[static_cast<size_t>(k)];
      }
      for (int h = 0; h < H_; ++h) {
        for (int k = 0; k < K_; ++k) {
          double grad = a1[static_cast<size_t>(h)] * delta2[static_cast<size_t>(k)];
          if (l2 > 0.0) grad += l2 * W2_[static_cast<size_t>(h)][static_cast<size_t>(k)];
          W2_[static_cast<size_t>(h)][static_cast<size_t>(k)] -= lr * grad;
        }
      }

      for (int h = 0; h < H_; ++h) {
        b1_[static_cast<size_t>(h)] -= lr * delta1[static_cast<size_t>(h)];
      }
      for (int j = 0; j < d_; ++j) {
        for (int h = 0; h < H_; ++h) {
          double grad = x[static_cast<size_t>(j)] * delta1[static_cast<size_t>(h)];
          if (l2 > 0.0) grad += l2 * W1_[static_cast<size_t>(j)][static_cast<size_t>(h)];
          W1_[static_cast<size_t>(j)][static_cast<size_t>(h)] -= lr * grad;
        }
      }
    }

    if (p_.verbose_every > 0 && (epoch == 1 || epoch == p_.epochs || (epoch % p_.verbose_every == 0))) {
      double avg_loss = loss / static_cast<double>(n);

      double reg = 0.0;
      if (p_.l2 > 0.0) {
        double sumsq = 0.0;
        for (int j = 0; j < d_; ++j) {
          for (int h = 0; h < H_; ++h) {
            double w = W1_[static_cast<size_t>(j)][static_cast<size_t>(h)];
            sumsq += w * w;
          }
        }
        for (int h = 0; h < H_; ++h) {
          for (int k = 0; k < K_; ++k) {
            double w = W2_[static_cast<size_t>(h)][static_cast<size_t>(k)];
            sumsq += w * w;
          }
        }
        reg = 0.5 * p_.l2 * sumsq;
      }

      std::cout << "epoch " << std::setw(4) << epoch
                << " | loss=" << std::fixed << std::setprecision(6) << (avg_loss + reg)
                << "\n";
    }
  }
}

std::vector<int> MLPClassifier::predict(const Dataset& ds) const {
  if (ds.empty()) return {};
  if (W1_.empty() || W2_.empty()) throw std::runtime_error("MLPClassifier::predict: model not fitted");
  if (ds.n_features != d_) throw std::runtime_error("MLPClassifier::predict: feature count mismatch");

  std::vector<int> pred;
  pred.reserve(ds.size());

  std::vector<double> z1(static_cast<size_t>(H_), 0.0);
  std::vector<double> a1(static_cast<size_t>(H_), 0.0);
  std::vector<double> logits(static_cast<size_t>(K_), 0.0);

  for (const auto& x : ds.X) {
    if (static_cast<int>(x.size()) != d_) throw std::runtime_error("MLPClassifier::predict: feature size mismatch");

    for (int h = 0; h < H_; ++h) {
      double s = b1_[static_cast<size_t>(h)];
      for (int j = 0; j < d_; ++j) {
        s += x[static_cast<size_t>(j)] * W1_[static_cast<size_t>(j)][static_cast<size_t>(h)];
      }
      z1[static_cast<size_t>(h)] = s;
      a1[static_cast<size_t>(h)] = (s > 0.0) ? s : 0.0;
    }

    for (int k = 0; k < K_; ++k) {
      double s = b2_[static_cast<size_t>(k)];
      for (int h = 0; h < H_; ++h) {
        s += a1[static_cast<size_t>(h)] * W2_[static_cast<size_t>(h)][static_cast<size_t>(k)];
      }
      logits[static_cast<size_t>(k)] = s;
    }

    int best_k = 0;
    double best_v = logits[0];
    for (int k = 1; k < K_; ++k) {
      if (logits[static_cast<size_t>(k)] > best_v) {
        best_v = logits[static_cast<size_t>(k)];
        best_k = k;
      }
    }
    pred.push_back(best_k);
  }

  return pred;
}
