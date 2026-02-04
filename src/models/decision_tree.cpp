#include "models/decision_tree.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace {
struct ValLbl {
  double v;
  int y;
};
} 

double DecisionTreeClassifier::gini_from_counts(const std::vector<int>& counts, int n) const {
  if (n <= 0) return 0.0;
  double sum_sq = 0.0;
  for (int c = 0; c < static_cast<int>(counts.size()); ++c) {
    double p = static_cast<double>(counts[c]) / static_cast<double>(n);
    sum_sq += p * p;
  }
  return 1.0 - sum_sq;
}

int DecisionTreeClassifier::majority_class(const std::vector<int>& idx, const std::vector<int>& y) const {
  std::vector<int> counts(K_, 0);
  for (int id : idx) {
    int lbl = y.at(static_cast<size_t>(id));
    if (0 <= lbl && lbl < K_) counts[lbl] += 1;
  }
  int best = 0;
  for (int c = 1; c < K_; ++c) {
    if (counts[c] > counts[best]) best = c;
  }
  return best;
}

void DecisionTreeClassifier::fit(const Dataset& train) {
  std::vector<int> idx;
  idx.reserve(train.size());
  for (size_t i = 0; i < train.size(); ++i) idx.push_back(static_cast<int>(i));
  fit(train, idx);
}

void DecisionTreeClassifier::fit(const Dataset& train, const std::vector<int>& indices) {
  if (train.empty()) throw std::runtime_error("DecisionTreeClassifier::fit: empty training set");
  if (train.X.size() != train.y.size()) throw std::runtime_error("DecisionTreeClassifier::fit: X/y size mismatch");
  if (train.n_features <= 0) throw std::runtime_error("DecisionTreeClassifier::fit: invalid n_features");
  if (train.n_classes <= 1) throw std::runtime_error("DecisionTreeClassifier::fit: invalid n_classes");

  d_ = train.n_features;
  K_ = train.n_classes;

  rng_ = std::mt19937(p_.seed);

  std::vector<int> idx = indices;
  if (idx.empty()) {
    idx.reserve(train.size());
    for (size_t i = 0; i < train.size(); ++i) idx.push_back(static_cast<int>(i));
  }

  for (int id : idx) {
    if (id < 0 || static_cast<size_t>(id) >= train.size()) {
      throw std::runtime_error("DecisionTreeClassifier::fit: index out of range");
    }
  }

  root_ = build_node(train, idx, 0);
}

std::unique_ptr<DecisionTreeClassifier::Node>
DecisionTreeClassifier::build_node(const Dataset& train, const std::vector<int>& idx, int depth) {
  auto node = std::make_unique<Node>();
  if (idx.empty()) {
    node->is_leaf = true;
    node->predicted_class = 0;
    return node;
  }

  std::vector<int> counts(K_, 0);
  for (int id : idx) {
    int lbl = train.y.at(static_cast<size_t>(id));
    if (lbl < 0 || lbl >= K_) throw std::runtime_error("DecisionTreeClassifier: label out of range");
    counts[lbl] += 1;
  }

  node->predicted_class = 0;
  for (int c = 1; c < K_; ++c) {
    if (counts[c] > counts[node->predicted_class]) node->predicted_class = c;
  }

  const int n = static_cast<int>(idx.size());
  const double impurity = gini_from_counts(counts, n);

  if (impurity <= 1e-12) {
    node->is_leaf = true;
    return node;
  }
  if (p_.max_depth > 0 && depth >= p_.max_depth) {
    node->is_leaf = true;
    return node;
  }
  if (n < p_.min_samples_split) {
    node->is_leaf = true;
    return node;
  }

  int m = p_.max_features;
  if (m <= 0 || m > d_) m = d_;
  if (m < 1) m = 1;

  std::vector<int> features(d_);
  std::iota(features.begin(), features.end(), 0);
  if (m < d_) {
    std::shuffle(features.begin(), features.end(), rng_);
    features.resize(static_cast<size_t>(m));
  }

  int best_feat = -1;
  double best_thresh = 0.0;
  double best_gini = std::numeric_limits<double>::infinity();

  for (int feat : features) {
    std::vector<ValLbl> vals;
    vals.reserve(idx.size());
    for (int id : idx) {
      const auto& x = train.X.at(static_cast<size_t>(id));
      if (static_cast<int>(x.size()) != d_) throw std::runtime_error("DecisionTreeClassifier: feature size mismatch");
      vals.push_back({x[static_cast<size_t>(feat)], train.y.at(static_cast<size_t>(id))});
    }

    std::sort(vals.begin(), vals.end(), [](const ValLbl& a, const ValLbl& b) {
      return a.v < b.v;
    });

    std::vector<int> right_counts = counts;
    std::vector<int> left_counts(K_, 0);

    for (int i = 0; i < n - 1; ++i) {
      int lbl = vals[static_cast<size_t>(i)].y;
      left_counts[lbl] += 1;
      right_counts[lbl] -= 1;

      const double v1 = vals[static_cast<size_t>(i)].v;
      const double v2 = vals[static_cast<size_t>(i + 1)].v;
      if (v1 == v2) continue;

      const int n_left = i + 1;
      const int n_right = n - n_left;
      if (n_left < p_.min_samples_leaf || n_right < p_.min_samples_leaf) continue;

      const double g_left = gini_from_counts(left_counts, n_left);
      const double g_right = gini_from_counts(right_counts, n_right);
      const double g_split = (static_cast<double>(n_left) * g_left + static_cast<double>(n_right) * g_right) /
                             static_cast<double>(n);

      if (g_split < best_gini) {
        best_gini = g_split;
        best_feat = feat;
        best_thresh = (v1 + v2) / 2.0;
      }
    }
  }

  if (best_feat < 0 || !std::isfinite(best_gini)) {
    node->is_leaf = true;
    return node;
  }

  std::vector<int> left_idx;
  std::vector<int> right_idx;
  left_idx.reserve(idx.size());
  right_idx.reserve(idx.size());

  for (int id : idx) {
    const auto& x = train.X.at(static_cast<size_t>(id));
    if (x[static_cast<size_t>(best_feat)] <= best_thresh) {
      left_idx.push_back(id);
    } else {
      right_idx.push_back(id);
    }
  }

  if (static_cast<int>(left_idx.size()) < p_.min_samples_leaf || static_cast<int>(right_idx.size()) < p_.min_samples_leaf) {
    node->is_leaf = true;
    return node;
  }

  node->is_leaf = false;
  node->feature_index = best_feat;
  node->threshold = best_thresh;
  node->left = build_node(train, left_idx, depth + 1);
  node->right = build_node(train, right_idx, depth + 1);
  return node;
}

std::vector<int> DecisionTreeClassifier::predict(const Dataset& ds) const {
  if (ds.empty()) return {};
  if (!root_) throw std::runtime_error("DecisionTreeClassifier::predict: model not fitted");
  if (ds.n_features != d_) throw std::runtime_error("DecisionTreeClassifier::predict: feature count mismatch");

  std::vector<int> pred;
  pred.reserve(ds.size());

  for (const auto& x : ds.X) {
    const Node* cur = root_.get();
    while (cur && !cur->is_leaf) {
      int f = cur->feature_index;
      if (f < 0 || f >= d_) break;
      double v = x.at(static_cast<size_t>(f));
      if (v <= cur->threshold) {
        cur = cur->left.get();
      } else {
        cur = cur->right.get();
      }
    }
    if (!cur) {
      pred.push_back(0);
    } else {
      pred.push_back(cur->predicted_class);
    }
  }

  return pred;
}
