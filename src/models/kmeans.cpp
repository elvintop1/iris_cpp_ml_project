#include "models/kmeans.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

double KMeans::squared_dist(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) throw std::runtime_error("KMeans::squared_dist: size mismatch");
  double s = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = a[i] - b[i];
    s += d * d;
  }
  return s;
}

std::vector<std::vector<double>> KMeans::init_centroids(const std::vector<std::vector<double>>& X) {
  const int n = static_cast<int>(X.size());
  if (n <= 0) throw std::runtime_error("KMeans::init_centroids: empty X");
  if (p_.k <= 0) throw std::runtime_error("KMeans::init_centroids: k must be > 0");

  std::uniform_int_distribution<int> uni(0, n - 1);
  std::vector<std::vector<double>> centers;
  centers.reserve(static_cast<size_t>(p_.k));

  centers.push_back(X[static_cast<size_t>(uni(rng_))]);

  if (!p_.kmeans_pp) {
    while (static_cast<int>(centers.size()) < p_.k) {
      centers.push_back(X[static_cast<size_t>(uni(rng_))]);
    }
    return centers;
  }

  std::vector<double> dist2(static_cast<size_t>(n), 0.0);
  for (int c = 1; c < p_.k; ++c) {
    for (int i = 0; i < n; ++i) {
      double best = std::numeric_limits<double>::infinity();
      for (const auto& ctr : centers) {
        best = std::min(best, squared_dist(X[static_cast<size_t>(i)], ctr));
      }
      dist2[static_cast<size_t>(i)] = best;
    }

    double sum = 0.0;
    for (double d : dist2) sum += d;

    if (sum <= 1e-15) {
      centers.push_back(X[static_cast<size_t>(uni(rng_))]);
      continue;
    }

    std::uniform_real_distribution<double> ur(0.0, sum);
    double r = ur(rng_);
    double acc = 0.0;
    int chosen = n - 1;
    for (int i = 0; i < n; ++i) {
      acc += dist2[static_cast<size_t>(i)];
      if (acc >= r) {
        chosen = i;
        break;
      }
    }
    centers.push_back(X[static_cast<size_t>(chosen)]);
  }

  return centers;
}

KMeans::RunResult KMeans::run_once(const std::vector<std::vector<double>>& X) {
  const int n = static_cast<int>(X.size());
  if (n <= 0) throw std::runtime_error("KMeans::run_once: empty X");
  const int d = static_cast<int>(X[0].size());
  for (const auto& row : X) {
    if (static_cast<int>(row.size()) != d) throw std::runtime_error("KMeans::run_once: inconsistent feature size");
  }

  std::vector<std::vector<double>> centers = init_centroids(X);
  std::vector<int> assign(static_cast<size_t>(n), -1);

  for (int iter = 0; iter < p_.max_iters; ++iter) {
    bool changed = false;

    for (int i = 0; i < n; ++i) {
      int best_k = 0;
      double best_d = squared_dist(X[static_cast<size_t>(i)], centers[0]);
      for (int k = 1; k < p_.k; ++k) {
        double dd = squared_dist(X[static_cast<size_t>(i)], centers[static_cast<size_t>(k)]);
        if (dd < best_d) {
          best_d = dd;
          best_k = k;
        }
      }
      if (assign[static_cast<size_t>(i)] != best_k) {
        assign[static_cast<size_t>(i)] = best_k;
        changed = true;
      }
    }

    std::vector<std::vector<double>> new_centers(static_cast<size_t>(p_.k), std::vector<double>(static_cast<size_t>(d), 0.0));
    std::vector<int> counts(static_cast<size_t>(p_.k), 0);

    for (int i = 0; i < n; ++i) {
      int k = assign[static_cast<size_t>(i)];
      if (k < 0 || k >= p_.k) continue;
      counts[static_cast<size_t>(k)] += 1;
      for (int j = 0; j < d; ++j) {
        new_centers[static_cast<size_t>(k)][static_cast<size_t>(j)] += X[static_cast<size_t>(i)][static_cast<size_t>(j)];
      }
    }

    std::uniform_int_distribution<int> uni(0, n - 1);

    for (int k = 0; k < p_.k; ++k) {
      if (counts[static_cast<size_t>(k)] == 0) {
        new_centers[static_cast<size_t>(k)] = X[static_cast<size_t>(uni(rng_))];
        continue;
      }
      const double inv = 1.0 / static_cast<double>(counts[static_cast<size_t>(k)]);
      for (int j = 0; j < d; ++j) {
        new_centers[static_cast<size_t>(k)][static_cast<size_t>(j)] *= inv;
      }
    }

    centers.swap(new_centers);

    if (!changed) break;
  }

  double inertia = 0.0;
  for (int i = 0; i < n; ++i) {
    int k = assign[static_cast<size_t>(i)];
    if (k < 0 || k >= p_.k) continue;
    inertia += squared_dist(X[static_cast<size_t>(i)], centers[static_cast<size_t>(k)]);
  }

  return RunResult{centers, assign, inertia};
}

void KMeans::fit(const std::vector<std::vector<double>>& X) {
  if (X.empty()) throw std::runtime_error("KMeans::fit: empty X");
  if (p_.k <= 0) throw std::runtime_error("KMeans::fit: k must be > 0");
  if (p_.max_iters <= 0) throw std::runtime_error("KMeans::fit: max_iters must be > 0");

  d_ = static_cast<int>(X[0].size());
  if (d_ <= 0) throw std::runtime_error("KMeans::fit: invalid feature dimension");
  for (const auto& row : X) {
    if (static_cast<int>(row.size()) != d_) throw std::runtime_error("KMeans::fit: inconsistent feature size");
  }

  k_ = p_.k;

  rng_ = std::mt19937(p_.seed);

  const int n_init = std::max(1, p_.n_init);
  RunResult best;
  best.inertia = std::numeric_limits<double>::infinity();

  for (int t = 0; t < n_init; ++t) {
    RunResult res = run_once(X);
    if (res.inertia < best.inertia) {
      best = std::move(res);
    }
  }

  centroids_ = std::move(best.centroids);
  inertia_ = best.inertia;
  fitted_ = true;
}

std::vector<int> KMeans::predict(const std::vector<std::vector<double>>& X) const {
  if (!fitted_) throw std::runtime_error("KMeans::predict: model not fitted");
  if (X.empty()) return {};

  std::vector<int> assign;
  assign.reserve(X.size());

  for (const auto& row : X) {
    if (static_cast<int>(row.size()) != d_) throw std::runtime_error("KMeans::predict: feature size mismatch");

    int best_k = 0;
    double best_d = squared_dist(row, centroids_[0]);
    for (int k = 1; k < k_; ++k) {
      double dd = squared_dist(row, centroids_[static_cast<size_t>(k)]);
      if (dd < best_d) {
        best_d = dd;
        best_k = k;
      }
    }
    assign.push_back(best_k);
  }

  return assign;
}
