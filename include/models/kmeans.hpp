#pragma once

#include <cstdint>
#include <random>
#include <vector>


class KMeans {
public:
  struct Params {
    int k = 3;
    int max_iters = 200;
    int n_init = 10;          
    bool kmeans_pp = true;
    uint32_t seed = 123;
  };

  KMeans() = default;
  explicit KMeans(const Params& p) : p_(p), rng_(p.seed) {}

  void fit(const std::vector<std::vector<double>>& X);
  std::vector<int> predict(const std::vector<std::vector<double>>& X) const;

  const std::vector<std::vector<double>>& centroids() const { return centroids_; }
  double inertia() const { return inertia_; }

  int num_clusters() const { return k_; }
  int num_features() const { return d_; }

private:
  Params p_;
  bool fitted_ = false;

  int k_ = 0;
  int d_ = 0;

  std::vector<std::vector<double>> centroids_;
  double inertia_ = 0.0;

  std::mt19937 rng_;

  static double squared_dist(const std::vector<double>& a, const std::vector<double>& b);
  std::vector<std::vector<double>> init_centroids(const std::vector<std::vector<double>>& X);

  struct RunResult {
    std::vector<std::vector<double>> centroids;
    std::vector<int> assignments;
    double inertia = 0.0;
  };

  RunResult run_once(const std::vector<std::vector<double>>& X);
};
