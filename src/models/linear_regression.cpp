#include "models/linear_regression.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

static double dot(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) throw std::runtime_error("dot: size mismatch");
  double s = 0.0;
  for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
  return s;
}

void LinearRegression::fit(const RegressionDataset& train) {
  if (train.empty()) throw std::runtime_error("LinearRegression::fit: empty training set");
  if (train.X.size() != train.y.size()) throw std::runtime_error("LinearRegression::fit: X/y size mismatch");
  if (train.n_features <= 0) throw std::runtime_error("LinearRegression::fit: invalid n_features");
  if (p_.learning_rate <= 0.0) throw std::runtime_error("LinearRegression::fit: learning_rate must be > 0");
  if (p_.epochs <= 0) throw std::runtime_error("LinearRegression::fit: epochs must be > 0");

  d_ = train.n_features;
  w_.assign(static_cast<size_t>(d_), 0.0);
  b_ = 0.0;

  const size_t n = train.size();

  for (int epoch = 1; epoch <= p_.epochs; ++epoch) {
    std::vector<double> grad_w(static_cast<size_t>(d_), 0.0);
    double grad_b = 0.0;
    double loss = 0.0;

    for (size_t i = 0; i < n; ++i) {
      const auto& x = train.X[i];
      if (static_cast<int>(x.size()) != d_) throw std::runtime_error("LinearRegression: feature size mismatch");

      double pred = dot(w_, x) + b_;
      double err = pred - train.y[i];
      loss += err * err;

      grad_b += err;
      for (int j = 0; j < d_; ++j) {
        grad_w[static_cast<size_t>(j)] += err * x[static_cast<size_t>(j)];
      }
    }

    const double inv_n = 1.0 / static_cast<double>(n);
    loss *= inv_n;

    for (int j = 0; j < d_; ++j) {
      grad_w[static_cast<size_t>(j)] = 2.0 * inv_n * grad_w[static_cast<size_t>(j)] + 2.0 * p_.l2 * w_[static_cast<size_t>(j)];
    }
    grad_b = 2.0 * inv_n * grad_b;

    for (int j = 0; j < d_; ++j) {
      w_[static_cast<size_t>(j)] -= p_.learning_rate * grad_w[static_cast<size_t>(j)];
    }
    b_ -= p_.learning_rate * grad_b;

    if (p_.verbose_every > 0 && (epoch == 1 || epoch == p_.epochs || (epoch % p_.verbose_every == 0))) {
      double reg = 0.0;
      if (p_.l2 > 0.0) {
        double sumsq = 0.0;
        for (double w : w_) sumsq += w * w;
        reg = p_.l2 * sumsq;
      }

      std::cout << "epoch " << std::setw(4) << epoch
                << " | mse=" << std::fixed << std::setprecision(6) << (loss + reg)
                << "\n";
    }
  }
}

std::vector<double> LinearRegression::predict(const RegressionDataset& ds) const {
  if (ds.empty()) return {};
  if (w_.empty() && d_ == 0) throw std::runtime_error("LinearRegression::predict: model not fitted");
  if (ds.n_features != d_) throw std::runtime_error("LinearRegression::predict: feature count mismatch");

  std::vector<double> pred;
  pred.reserve(ds.size());

  for (const auto& x : ds.X) {
    if (static_cast<int>(x.size()) != d_) throw std::runtime_error("LinearRegression::predict: feature size mismatch");
    pred.push_back(dot(w_, x) + b_);
  }

  return pred;
}
