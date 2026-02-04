#pragma once
#include "dataset.hpp"

#include <cstdint>
#include <vector>


class MLPClassifier {
public:
  struct Params {
    int hidden_size = 16;
    double learning_rate = 0.05;
    double l2 = 1e-4;
    int epochs = 2000;
    int verbose_every = 200;  
    uint32_t seed = 123;
  };

  MLPClassifier() = default;
  explicit MLPClassifier(const Params& p) : p_(p) {}

  void fit(const Dataset& train);
  std::vector<int> predict(const Dataset& ds) const;

  int num_features() const { return d_; }
  int num_classes() const { return K_; }
  int hidden_size() const { return H_; }

private:
  Params p_;

  int d_ = 0;
  int K_ = 0;
  int H_ = 0;

  std::vector<std::vector<double>> W1_;
  std::vector<double> b1_;

  std::vector<std::vector<double>> W2_;
  std::vector<double> b2_;
};
