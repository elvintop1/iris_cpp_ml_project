#pragma once

#include "dataset.hpp"

#include <cstdint>
#include <vector>


class RBFSVMClassifier {
public:
  struct Params {
    double C = 1.0;      
    double gamma = 0.5;
    double tol = 1e-3;
    double eps = 1e-5;
    int max_passes = 10;
    int max_iters = 20000;
    uint32_t seed = 123;
  };

  RBFSVMClassifier() = default;
  explicit RBFSVMClassifier(const Params& p) : p_(p) {}

  void fit(const Dataset& train);
  std::vector<int> predict(const Dataset& ds) const;

  int num_classes() const { return K_; }
  int num_features() const { return d_; }

private:
  Params p_;
  bool fitted_ = false;

  int d_ = 0;
  int K_ = 0;

  std::vector<std::vector<double>> X_;

  std::vector<std::vector<int>> y_bin_;          
  std::vector<std::vector<double>> alpha_;        
  std::vector<double> b_;     
  std::vector<std::vector<int>> support_idx_;
};
