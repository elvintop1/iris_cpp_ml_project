#pragma once

#include "dataset.hpp"

#include <vector>

class QDAClassifier {
public:
  struct Params {
    double cov_reg = 1e-6;
  };

  QDAClassifier() = default;
  explicit QDAClassifier(const Params& p) : p_(p) {}

  void fit(const Dataset& train);
  std::vector<int> predict(const Dataset& ds) const;

  int num_classes() const { return K_; }
  int num_features() const { return d_; }

private:
  Params p_;

  int d_ = 0;
  int K_ = 0;

  std::vector<std::vector<double>> mu_;
  std::vector<std::vector<std::vector<double>>> inv_cov_;
  std::vector<double> const_;
};
