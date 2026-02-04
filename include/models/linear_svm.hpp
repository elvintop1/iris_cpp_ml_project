#pragma once

#include "dataset.hpp"

#include <cstdint>
#include <vector>

class LinearSVMClassifier {
public:
  struct Params {
    double learning_rate = 0.01;
    double lambda = 1e-3;
    int epochs = 2000;
    int verbose_every = 200;
    uint32_t seed = 123;
  };

  LinearSVMClassifier() = default;
  explicit LinearSVMClassifier(const Params& p) : p_(p) {}

  void fit(const Dataset& train);
  std::vector<int> predict(const Dataset& ds) const;

  int num_classes() const { return K_; }
  int num_features() const { return d_; }

private:
  Params p_;

  int d_ = 0;
  int K_ = 0;

  std::vector<std::vector<double>> W_;
  std::vector<double> b_;
};
