#pragma once

#include "dataset.hpp"

#include <cstdint>
#include <memory>
#include <vector>


class GradientBoostedTreesClassifier {
public:
  struct Params {
    int n_estimators = 100;
    double learning_rate = 0.1;
    int max_depth = 3;
    int min_samples_split = 2;
    int min_samples_leaf = 1;
    double subsample = 1.0;    
    int verbose_every = 0; 
    uint32_t seed = 123;
  };

  GradientBoostedTreesClassifier() = default;
  explicit GradientBoostedTreesClassifier(const Params& p) : p_(p) {}

  void fit(const Dataset& train);
  std::vector<int> predict(const Dataset& ds) const;

  int num_classes() const { return K_; }
  int num_features() const { return d_; }

private:
  struct RegressionTree {
    struct Node {
      bool is_leaf = true;
      double value = 0.0;
      int feature_index = -1;
      double threshold = 0.0;
      std::unique_ptr<Node> left;
      std::unique_ptr<Node> right;
    };

    int d = 0;
    int max_depth = 3;
    int min_samples_split = 2;
    int min_samples_leaf = 1;

    std::unique_ptr<Node> root;

    void fit(const std::vector<std::vector<double>>& X,
             const std::vector<double>& y,
             const std::vector<int>& indices);

    double predict_row(const std::vector<double>& x) const;

  private:
    std::unique_ptr<Node> build_node(const std::vector<std::vector<double>>& X,
                                     const std::vector<double>& y,
                                     const std::vector<int>& idx,
                                     int depth);
  };

  Params p_;
  bool fitted_ = false;

  int d_ = 0;
  int K_ = 0;

  std::vector<double> init_bias_;                        
  std::vector<std::vector<RegressionTree>> trees_;      
};
