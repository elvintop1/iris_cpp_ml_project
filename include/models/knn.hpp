#pragma once
#include "dataset.hpp"
#include <vector>

class KNNClassifier {
public:
  explicit KNNClassifier(int k = 5) : k_(k) {}

  void fit(const Dataset& train);
  std::vector<int> predict(const Dataset& ds) const;

  int k() const { return k_; }

private:
  int k_ = 5;
  Dataset train_;
};
