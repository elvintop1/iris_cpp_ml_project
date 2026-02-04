#pragma once
#include "dataset.hpp"

#include <cstdint>
#include <memory>
#include <random>
#include <vector>

class DecisionTreeClassifier {
public:
  struct Params {
    int max_depth = 5;            
    int min_samples_split = 2;
    int min_samples_leaf = 1;
    int max_features = 0;       
    uint32_t seed = 123;
  };

  DecisionTreeClassifier() = default;
  explicit DecisionTreeClassifier(const Params& p) : p_(p), rng_(p.seed) {}

  void fit(const Dataset& train);


  void fit(const Dataset& train, const std::vector<int>& indices);

  std::vector<int> predict(const Dataset& ds) const;

  int num_features() const { return d_; }
  int num_classes() const { return K_; }

private:
  struct Node {
    bool is_leaf = true;
    int predicted_class = 0;
    int feature_index = -1;
    double threshold = 0.0;
    std::unique_ptr<Node> left;
    std::unique_ptr<Node> right;
  };

  Params p_;
  int d_ = 0;
  int K_ = 0;
  std::unique_ptr<Node> root_;
  std::mt19937 rng_;

  std::unique_ptr<Node> build_node(const Dataset& train, const std::vector<int>& idx, int depth);
  double gini_from_counts(const std::vector<int>& counts, int n) const;
  int majority_class(const std::vector<int>& idx, const std::vector<int>& y) const;
};
