#pragma once

#include "dataset.hpp"

#include <vector>



class LDAClassifier {
public:
  struct Params {
    double cov_reg = 1e-6;
  };

  LDAClassifier() = default;
  explicit LDAClassifier(const Params& p) : p_(p) {}

  void fit(const Dataset& train);
  std::vector<int> predict(const Dataset& ds) const;

  int num_classes() const { return K_; }
  int num_features() const { return d_; }

private:
  Params p_;

  int d_ = 0;
  int K_ = 0;

  std::vector<std::vector<double>> mu_;
  std::vector<std::vector<double>> w_;
  std::vector<double> intercept_;
};
