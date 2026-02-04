#pragma once
#include <cstddef>
#include <vector>

struct RegressionDataset {
  std::vector<std::vector<double>> X;
  std::vector<double> y;

  int n_features = 0;

  std::size_t size() const { return X.size(); }
  bool empty() const { return X.empty(); }
};
