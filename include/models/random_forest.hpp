#pragma once
#include "dataset.hpp"
#include "models/decision_tree.hpp"

#include <cstdint>
#include <vector>

class RandomForestClassifier {
public:
  struct Params {
    int n_estimators = 50;
    int max_depth = 5;
    int min_samples_split = 2;
    int min_samples_leaf = 1;
    int max_features = 0;

    bool bootstrap = true;
    uint32_t seed = 123;
  };

  RandomForestClassifier() = default;
  explicit RandomForestClassifier(const Params& p) : p_(p) {}

  void fit(const Dataset& train);
  std::vector<int> predict(const Dataset& ds) const;

  int num_trees() const { return static_cast<int>(trees_.size()); }
  int num_features() const { return d_; }
  int num_classes() const { return K_; }

private:
  Params p_;
  int d_ = 0;
  int K_ = 0;
  std::vector<DecisionTreeClassifier> trees_;
};
