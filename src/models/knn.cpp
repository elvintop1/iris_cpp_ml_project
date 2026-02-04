#include "models/knn.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

static double squared_l2(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) throw std::runtime_error("squared_l2: size mismatch");
  double s = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    double d = a[i] - b[i];
    s += d * d;
  }
  return s;
}

void KNNClassifier::fit(const Dataset& train) {
  if (train.empty()) throw std::runtime_error("KNNClassifier::fit: empty training set");
  if (k_ <= 0) throw std::runtime_error("KNNClassifier::fit: k must be > 0");
  train_ = train;
}

std::vector<int> KNNClassifier::predict(const Dataset& ds) const {
  if (train_.empty()) throw std::runtime_error("KNNClassifier::predict: model not fitted");
  if (ds.empty()) return {};
  if (ds.n_features != train_.n_features) throw std::runtime_error("KNNClassifier::predict: feature mismatch");

  const int K = train_.n_classes;
  const size_t n_train = train_.size();
  const int k_eff = std::min<int>(k_, static_cast<int>(n_train));

  std::vector<int> pred;
  pred.reserve(ds.size());

  std::vector<std::pair<double, int>> dist_label;
  dist_label.reserve(n_train);

  for (const auto& x : ds.X) {
    dist_label.clear();
    for (size_t i = 0; i < n_train; ++i) {
      double dist = squared_l2(x, train_.X[i]);
      dist_label.push_back({dist, train_.y[i]});
    }

    std::nth_element(dist_label.begin(), dist_label.begin() + k_eff, dist_label.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first; });

    std::vector<int> votes(K, 0);
    for (int i = 0; i < k_eff; ++i) {
      int lbl = dist_label[i].second;
      if (0 <= lbl && lbl < K) votes[lbl] += 1;
    }

    int best = 0;
    for (int c = 1; c < K; ++c) {
      if (votes[c] > votes[best]) best = c;
    }

    pred.push_back(best);
  }

  return pred;
}
