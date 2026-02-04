#pragma once

#include "dataset.hpp"

#include <vector>



class GaussianNBClassifier {
public:
  struct Params {
    double var_smoothing = 1e-9;
  };

  GaussianNBClassifier() = default;
  explicit GaussianNBClassifier(const Params& p) : p_(p) {}

  void fit(const Dataset& train);
  std::vector<int> predict(const Dataset& ds) const;

  int num_classes() const { return K_; }
  int num_features() const { return d_; }

private:
  Params p_;
  int d_ = 0;
  int K_ = 0;

  std::vector<double> log_prior_;
  std::vector<std::vector<double>> mean_;
  std::vector<std::vector<double>> var_;
};
