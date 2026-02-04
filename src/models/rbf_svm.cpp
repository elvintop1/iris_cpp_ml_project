#include "models/rbf_svm.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

namespace {

double squared_dist(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) throw std::runtime_error("squared_dist: size mismatch");
  double s = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    double d = a[i] - b[i];
    s += d * d;
  }
  return s;
}

 double decision_at(int i,
                    const std::vector<double>& alpha,
                    const std::vector<int>& y,
                    double b,
                    const std::vector<std::vector<double>>& K) {
  const int n = static_cast<int>(alpha.size());
  double s = b;
  for (int j = 0; j < n; ++j) {
    const double aj = alpha[static_cast<size_t>(j)];
    if (aj <= 0.0) continue;
    s += aj * static_cast<double>(y[static_cast<size_t>(j)]) * K[static_cast<size_t>(i)][static_cast<size_t>(j)];
  }
  return s;
}

void train_binary_smo(const std::vector<int>& y,
                      const std::vector<std::vector<double>>& K,
                      const RBFSVMClassifier::Params& p,
                      std::mt19937& rng,
                      std::vector<double>& alpha_out,
                      double& b_out) {
  const int n = static_cast<int>(y.size());
  if (n <= 0) throw std::runtime_error("train_binary_smo: empty y");
  if (static_cast<int>(K.size()) != n) throw std::runtime_error("train_binary_smo: kernel size mismatch");
  for (int i = 0; i < n; ++i) {
    if (static_cast<int>(K[static_cast<size_t>(i)].size()) != n) {
      throw std::runtime_error("train_binary_smo: kernel matrix must be square");
    }
  }

  std::vector<double> alpha(static_cast<size_t>(n), 0.0);
  double b = 0.0;

  std::uniform_int_distribution<int> uni(0, n - 1);

  int passes = 0;
  int iters = 0;

  while (passes < p.max_passes && iters < p.max_iters) {
    int num_changed = 0;

    for (int i = 0; i < n; ++i) {
      const double Ei = decision_at(i, alpha, y, b, K) - static_cast<double>(y[static_cast<size_t>(i)]);
      const double yi = static_cast<double>(y[static_cast<size_t>(i)]);
      const double ai = alpha[static_cast<size_t>(i)];

      const bool violates = ((yi * Ei < -p.tol) && (ai < p.C)) || ((yi * Ei > p.tol) && (ai > 0.0));
      if (!violates) continue;

      int j = uni(rng);
      while (j == i) j = uni(rng);

      const double Ej = decision_at(j, alpha, y, b, K) - static_cast<double>(y[static_cast<size_t>(j)]);

      const double aj = alpha[static_cast<size_t>(j)];
      const double yj = static_cast<double>(y[static_cast<size_t>(j)]);

      const double ai_old = ai;
      const double aj_old = aj;

      double L = 0.0;
      double H = 0.0;

      if (y[i] != y[j]) {
        L = std::max(0.0, aj_old - ai_old);
        H = std::min(p.C, p.C + aj_old - ai_old);
      } else {
        L = std::max(0.0, ai_old + aj_old - p.C);
        H = std::min(p.C, ai_old + aj_old);
      }

      if (std::abs(H - L) < 1e-12) continue;

      const double eta = 2.0 * K[static_cast<size_t>(i)][static_cast<size_t>(j)]
                       - K[static_cast<size_t>(i)][static_cast<size_t>(i)]
                       - K[static_cast<size_t>(j)][static_cast<size_t>(j)];
      if (eta >= 0.0) continue;

      double aj_new = aj_old - yj * (Ei - Ej) / eta;
      if (aj_new > H) aj_new = H;
      else if (aj_new < L) aj_new = L;

      if (std::abs(aj_new - aj_old) < p.eps) continue;

      const double ai_new = ai_old + yi * yj * (aj_old - aj_new);

      const double b1 = b - Ei
        - yi * (ai_new - ai_old) * K[static_cast<size_t>(i)][static_cast<size_t>(i)]
        - yj * (aj_new - aj_old) * K[static_cast<size_t>(i)][static_cast<size_t>(j)];

      const double b2 = b - Ej
        - yi * (ai_new - ai_old) * K[static_cast<size_t>(i)][static_cast<size_t>(j)]
        - yj * (aj_new - aj_old) * K[static_cast<size_t>(j)][static_cast<size_t>(j)];

      if (ai_new > 0.0 && ai_new < p.C) b = b1;
      else if (aj_new > 0.0 && aj_new < p.C) b = b2;
      else b = 0.5 * (b1 + b2);

      alpha[static_cast<size_t>(i)] = ai_new;
      alpha[static_cast<size_t>(j)] = aj_new;

      num_changed += 1;
    }

    if (num_changed == 0) {
      passes += 1;
    } else {
      passes = 0;
    }

    iters += 1;
  }

  alpha_out = std::move(alpha);
  b_out = b;
}

}

void RBFSVMClassifier::fit(const Dataset& train) {
  if (train.empty()) throw std::runtime_error("RBFSVMClassifier::fit: empty training set");
  if (train.X.size() != train.y.size()) throw std::runtime_error("RBFSVMClassifier::fit: X/y size mismatch");
  if (train.n_features <= 0) throw std::runtime_error("RBFSVMClassifier::fit: invalid n_features");
  if (train.n_classes <= 1) throw std::runtime_error("RBFSVMClassifier::fit: invalid n_classes");
  if (p_.C <= 0.0) throw std::runtime_error("RBFSVMClassifier::fit: C must be > 0");
  if (p_.gamma <= 0.0) throw std::runtime_error("RBFSVMClassifier::fit: gamma must be > 0");

  d_ = train.n_features;
  K_ = train.n_classes;
  X_ = train.X;

  const int n = static_cast<int>(train.size());
  for (const auto& row : X_) {
    if (static_cast<int>(row.size()) != d_) throw std::runtime_error("RBFSVMClassifier::fit: feature size mismatch");
  }

  std::vector<std::vector<double>> Kmat(static_cast<size_t>(n), std::vector<double>(static_cast<size_t>(n), 0.0));
  for (int i = 0; i < n; ++i) {
    Kmat[static_cast<size_t>(i)][static_cast<size_t>(i)] = 1.0;
    for (int j = i + 1; j < n; ++j) {
      const double d2 = squared_dist(X_[static_cast<size_t>(i)], X_[static_cast<size_t>(j)]);
      const double kij = std::exp(-p_.gamma * d2);
      Kmat[static_cast<size_t>(i)][static_cast<size_t>(j)] = kij;
      Kmat[static_cast<size_t>(j)][static_cast<size_t>(i)] = kij;
    }
  }

  y_bin_.assign(static_cast<size_t>(K_), std::vector<int>(static_cast<size_t>(n), -1));
  alpha_.assign(static_cast<size_t>(K_), std::vector<double>(static_cast<size_t>(n), 0.0));
  b_.assign(static_cast<size_t>(K_), 0.0);
  support_idx_.assign(static_cast<size_t>(K_), {});

  for (int k = 0; k < K_; ++k) {
    for (int i = 0; i < n; ++i) {
      y_bin_[static_cast<size_t>(k)][static_cast<size_t>(i)] = (train.y[static_cast<size_t>(i)] == k) ? +1 : -1;
    }
  }

  for (int k = 0; k < K_; ++k) {
    std::mt19937 rng(static_cast<uint32_t>(p_.seed + 101u * static_cast<uint32_t>(k)));

    std::vector<double> alpha;
    double b = 0.0;
    train_binary_smo(y_bin_[static_cast<size_t>(k)], Kmat, p_, rng, alpha, b);

    alpha_[static_cast<size_t>(k)] = std::move(alpha);
    b_[static_cast<size_t>(k)] = b;

    std::vector<int> supp;
    for (int i = 0; i < n; ++i) {
      if (alpha_[static_cast<size_t>(k)][static_cast<size_t>(i)] > 1e-8) supp.push_back(i);
    }
    support_idx_[static_cast<size_t>(k)] = std::move(supp);
  }

  fitted_ = true;
}

std::vector<int> RBFSVMClassifier::predict(const Dataset& ds) const {
  if (!fitted_) throw std::runtime_error("RBFSVMClassifier::predict: model not fitted");
  if (ds.empty()) return {};
  if (ds.n_features != d_) throw std::runtime_error("RBFSVMClassifier::predict: feature count mismatch");

  std::vector<int> pred;
  pred.reserve(ds.size());

  for (const auto& x : ds.X) {
    if (static_cast<int>(x.size()) != d_) throw std::runtime_error("RBFSVMClassifier::predict: feature size mismatch");

    int best_k = 0;
    double best_score = -std::numeric_limits<double>::infinity();

    for (int k = 0; k < K_; ++k) {
      double s = b_[static_cast<size_t>(k)];
      const auto& alpha = alpha_[static_cast<size_t>(k)];
      const auto& yb = y_bin_[static_cast<size_t>(k)];
      const auto& supp = support_idx_[static_cast<size_t>(k)];

      for (int idx : supp) {
        const double d2 = squared_dist(X_[static_cast<size_t>(idx)], x);
        const double kij = std::exp(-p_.gamma * d2);
        s += alpha[static_cast<size_t>(idx)] * static_cast<double>(yb[static_cast<size_t>(idx)]) * kij;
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
