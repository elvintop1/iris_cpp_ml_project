#pragma once
#include <string>
#include <vector>

struct Dataset {
  std::vector<std::vector<double>> X;
  std::vector<int> y;

  int n_features = 0;
  int n_classes = 0;

  size_t size() const { return X.size(); }
  bool empty() const { return X.empty(); }
};


Dataset load_iris_csv(const std::string& path);
