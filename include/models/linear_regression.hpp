#pragma once
#include "regression_dataset.hpp"

#include <vector>

class LinearRegression {
public:
  struct Params {
    double learning_rate = 0.05;
    double l2 = 0.0;
    int epochs = 2000;
    int verbose_every = 200; 
  };

  LinearRegression() = default;
  explicit LinearRegression(const Params& p) : p_(p) {}

  void fit(const RegressionDataset& train);
  std::vector<double> predict(const RegressionDataset& ds) const;

  int num_features() const { return d_; }

private:
  Params p_;
  int d_ = 0;
  std::vector<double> w_;
  double b_ = 0.0;
};
