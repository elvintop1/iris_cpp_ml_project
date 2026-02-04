#pragma once

#include "dataset.hpp"

#include <cstdint>
#include <vector>


class PCA {
public:
  struct Params {
    int n_components = 2;
    int n_iter = 500;      
    uint32_t seed = 123;
  };

  PCA() = default;
  explicit PCA(const Params& p) : p_(p) {}

  void fit(const std::vector<std::vector<double>>& X);
  void fit(const Dataset& ds) { fit(ds.X); }

  std::vector<std::vector<double>> transform(const std::vector<std::vector<double>>& X) const;
  Dataset transform(const Dataset& ds) const;

  const std::vector<double>& mean() const { return mean_; }

  const std::vector<std::vector<double>>& components() const { return components_; }

  const std::vector<double>& explained_variance() const { return explained_variance_; }

  const std::vector<double>& explained_variance_ratio() const { return explained_variance_ratio_; }

  int num_components() const { return k_; }
  int num_features() const { return d_; }

private:
  Params p_;
  bool fitted_ = false;

  int d_ = 0;
  int k_ = 0;

  std::vector<double> mean_;
  std::vector<std::vector<double>> components_;  
  std::vector<double> explained_variance_;
  std::vector<double> explained_variance_ratio_;
};
