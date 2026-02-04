#include "models/pca.hpp"

#include "utils/linalg.hpp"

#include <cmath>
#include <random>
#include <stdexcept>

namespace {

double l2_norm(const std::vector<double>& v) {
  double s = 0.0;
  for (double x : v) s += x * x;
  return std::sqrt(s);
}

void normalize(std::vector<double>& v) {
  const double n = l2_norm(v);
  if (n < 1e-15) return;
  for (double& x : v) x /= n;
}

std::vector<double> random_unit_vector(int d, std::mt19937& rng) {
  std::normal_distribution<double> nd(0.0, 1.0);
  std::vector<double> v(static_cast<size_t>(d), 0.0);
  for (int i = 0; i < d; ++i) v[static_cast<size_t>(i)] = nd(rng);
  normalize(v);
  if (l2_norm(v) < 1e-15) {
    v.assign(static_cast<size_t>(d), 0.0);
    if (d > 0) v[0] = 1.0;
  }
  return v;
}

void orthogonalize(std::vector<double>& v, const std::vector<std::vector<double>>& basis) {
  for (const auto& u : basis) {
    if (u.size() != v.size()) continue;
    const double proj = utils::dot(v, u);
    for (size_t i = 0; i < v.size(); ++i) {
      v[i] -= proj * u[i];
    }
  }
}

}

void PCA::fit(const std::vector<std::vector<double>>& X) {
  if (X.empty()) throw std::runtime_error("PCA::fit: empty dataset");

  const int n = static_cast<int>(X.size());
  d_ = static_cast<int>(X[0].size());
  if (d_ <= 0) throw std::runtime_error("PCA::fit: invalid feature dimension");

  for (const auto& row : X) {
    if (static_cast<int>(row.size()) != d_) {
      throw std::runtime_error("PCA::fit: inconsistent row feature size");
    }
  }

  k_ = p_.n_components;
  if (k_ <= 0) throw std::runtime_error("PCA::fit: n_components must be > 0");
  if (k_ > d_) k_ = d_;

  mean_.assign(static_cast<size_t>(d_), 0.0);
  for (const auto& row : X) {
    for (int j = 0; j < d_; ++j) {
      mean_[static_cast<size_t>(j)] += row[static_cast<size_t>(j)];
    }
  }
  for (int j = 0; j < d_; ++j) mean_[static_cast<size_t>(j)] /= static_cast<double>(n);

  utils::Matrix C0 = utils::make_matrix(d_, d_, 0.0);
  for (const auto& row : X) {
    for (int i = 0; i < d_; ++i) {
      const double xi = row[static_cast<size_t>(i)] - mean_[static_cast<size_t>(i)];
      for (int j = 0; j < d_; ++j) {
        const double xj = row[static_cast<size_t>(j)] - mean_[static_cast<size_t>(j)];
        C0[static_cast<size_t>(i)][static_cast<size_t>(j)] += xi * xj;
      }
    }
  }
  const double denom = (n > 1) ? static_cast<double>(n - 1) : static_cast<double>(n);
  for (int i = 0; i < d_; ++i) {
    for (int j = 0; j < d_; ++j) {
      C0[static_cast<size_t>(i)][static_cast<size_t>(j)] /= denom;
    }
  }

  double total_var = 0.0;
  for (int j = 0; j < d_; ++j) total_var += C0[static_cast<size_t>(j)][static_cast<size_t>(j)];
  if (total_var < 1e-15) total_var = 1.0;

  utils::Matrix C = C0;

  std::mt19937 rng(p_.seed);

  components_.clear();
  explained_variance_.clear();
  explained_variance_ratio_.clear();

  components_.reserve(static_cast<size_t>(k_));
  explained_variance_.reserve(static_cast<size_t>(k_));
  explained_variance_ratio_.reserve(static_cast<size_t>(k_));

  for (int c = 0; c < k_; ++c) {
    std::vector<double> v = random_unit_vector(d_, rng);

    for (int it = 0; it < p_.n_iter; ++it) {
      v = utils::mat_vec(C, v);
      orthogonalize(v, components_);
      normalize(v);
      if (l2_norm(v) < 1e-15) break;
    }

    const double eig = utils::quad_form(C0, v);

    components_.push_back(v);
    explained_variance_.push_back(eig);
    explained_variance_ratio_.push_back(eig / total_var);

    for (int i = 0; i < d_; ++i) {
      for (int j = 0; j < d_; ++j) {
        C[static_cast<size_t>(i)][static_cast<size_t>(j)] -= eig * v[static_cast<size_t>(i)] * v[static_cast<size_t>(j)];
      }
    }
  }

  fitted_ = true;
}

std::vector<std::vector<double>> PCA::transform(const std::vector<std::vector<double>>& X) const {
  if (!fitted_) throw std::runtime_error("PCA::transform: model not fitted");
  if (X.empty()) return {};

  std::vector<std::vector<double>> Z;
  Z.reserve(X.size());

  for (const auto& row : X) {
    if (static_cast<int>(row.size()) != d_) {
      throw std::runtime_error("PCA::transform: feature dimension mismatch");
    }

    std::vector<double> centered(static_cast<size_t>(d_), 0.0);
    for (int j = 0; j < d_; ++j) centered[static_cast<size_t>(j)] = row[static_cast<size_t>(j)] - mean_[static_cast<size_t>(j)];

    std::vector<double> out(static_cast<size_t>(k_), 0.0);
    for (int c = 0; c < k_; ++c) {
      out[static_cast<size_t>(c)] = utils::dot(components_[static_cast<size_t>(c)], centered);
    }

    Z.push_back(std::move(out));
  }

  return Z;
}

Dataset PCA::transform(const Dataset& ds) const {
  Dataset out = ds;
  out.X = transform(ds.X);
  out.n_features = k_;
  return out;
}
