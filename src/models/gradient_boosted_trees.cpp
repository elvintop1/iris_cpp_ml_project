#include "models/gradient_boosted_trees.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace {

double sigmoid(double z) {
  if (z >= 0) {
    double e = std::exp(-z);
    return 1.0 / (1.0 + e);
  }
  double e = std::exp(z);
  return e / (1.0 + e);
}

double sse_from_sums(double sum, double sumsq, int n) {
  if (n <= 0) return 0.0;
  return sumsq - (sum * sum) / static_cast<double>(n);
}

}


void GradientBoostedTreesClassifier::RegressionTree::fit(
    const std::vector<std::vector<double>>& X,
    const std::vector<double>& y,
    const std::vector<int>& indices) {
  if (X.empty()) throw std::runtime_error("RegressionTree::fit: empty X");
  if (X.size() != y.size()) throw std::runtime_error("RegressionTree::fit: X/y size mismatch");
  if (indices.empty()) throw std::runtime_error("RegressionTree::fit: empty indices");

  d = static_cast<int>(X[0].size());
  if (d <= 0) throw std::runtime_error("RegressionTree::fit: invalid feature dimension");
  for (const auto& row : X) {
    if (static_cast<int>(row.size()) != d) throw std::runtime_error("RegressionTree::fit: inconsistent feature size");
  }

  root = build_node(X, y, indices, 0);
}

double GradientBoostedTreesClassifier::RegressionTree::predict_row(const std::vector<double>& x) const {
  if (!root) throw std::runtime_error("RegressionTree::predict_row: tree not fitted");
  if (static_cast<int>(x.size()) != d) throw std::runtime_error("RegressionTree::predict_row: feature size mismatch");

  const Node* cur = root.get();
  while (cur && !cur->is_leaf) {
    const int f = cur->feature_index;
    if (f < 0 || f >= d) break;
    const double v = x[static_cast<size_t>(f)];
    if (v <= cur->threshold) {
      cur = cur->left.get();
    } else {
      cur = cur->right.get();
    }
  }
  if (!cur) return 0.0;
  return cur->value;
}

std::unique_ptr<GradientBoostedTreesClassifier::RegressionTree::Node>
GradientBoostedTreesClassifier::RegressionTree::build_node(
    const std::vector<std::vector<double>>& X,
    const std::vector<double>& y,
    const std::vector<int>& idx,
    int depth) {
  auto node = std::make_unique<Node>();
  if (idx.empty()) {
    node->is_leaf = true;
    node->value = 0.0;
    return node;
  }

  const int n = static_cast<int>(idx.size());

  double sum = 0.0;
  double sumsq = 0.0;
  for (int id : idx) {
    double v = y.at(static_cast<size_t>(id));
    sum += v;
    sumsq += v * v;
  }
  node->value = sum / static_cast<double>(n);

  if (depth >= max_depth) {
    node->is_leaf = true;
    return node;
  }
  if (n < min_samples_split) {
    node->is_leaf = true;
    return node;
  }

  const double parent_sse = sse_from_sums(sum, sumsq, n);

  int best_feat = -1;
  double best_thresh = 0.0;
  double best_sse = std::numeric_limits<double>::infinity();

  for (int f = 0; f < d; ++f) {
    struct XV {
      double x;
      double y;
      int id;
    };
    std::vector<XV> vals;
    vals.reserve(idx.size());

    for (int id : idx) {
      const auto& row = X.at(static_cast<size_t>(id));
      vals.push_back({row[static_cast<size_t>(f)], y.at(static_cast<size_t>(id)), id});
    }

    std::sort(vals.begin(), vals.end(), [](const XV& a, const XV& b) { return a.x < b.x; });

    std::vector<double> pref_sum(vals.size(), 0.0);
    std::vector<double> pref_sumsq(vals.size(), 0.0);
    for (size_t i = 0; i < vals.size(); ++i) {
      const double yy = vals[i].y;
      pref_sum[i] = yy + (i ? pref_sum[i - 1] : 0.0);
      pref_sumsq[i] = yy * yy + (i ? pref_sumsq[i - 1] : 0.0);
    }

    const double total_sum = pref_sum.back();
    const double total_sumsq = pref_sumsq.back();

    for (int i = 0; i < n - 1; ++i) {
      const double x1 = vals[static_cast<size_t>(i)].x;
      const double x2 = vals[static_cast<size_t>(i + 1)].x;
      if (x1 == x2) continue;

      const int n_left = i + 1;
      const int n_right = n - n_left;
      if (n_left < min_samples_leaf || n_right < min_samples_leaf) continue;

      const double sum_left = pref_sum[static_cast<size_t>(i)];
      const double sumsq_left = pref_sumsq[static_cast<size_t>(i)];
      const double sum_right = total_sum - sum_left;
      const double sumsq_right = total_sumsq - sumsq_left;

      const double sse_left = sse_from_sums(sum_left, sumsq_left, n_left);
      const double sse_right = sse_from_sums(sum_right, sumsq_right, n_right);
      const double sse_split = sse_left + sse_right;

      if (sse_split < best_sse) {
        best_sse = sse_split;
        best_feat = f;
        best_thresh = (x1 + x2) / 2.0;
      }
    }
  }

  const double gain = parent_sse - best_sse;
  if (best_feat < 0 || !std::isfinite(best_sse) || gain <= 1e-12) {
    node->is_leaf = true;
    return node;
  }

  std::vector<int> left_idx;
  std::vector<int> right_idx;
  left_idx.reserve(idx.size());
  right_idx.reserve(idx.size());

  for (int id : idx) {
    const auto& row = X.at(static_cast<size_t>(id));
    if (row.at(static_cast<size_t>(best_feat)) <= best_thresh) left_idx.push_back(id);
    else right_idx.push_back(id);
  }

  if (static_cast<int>(left_idx.size()) < min_samples_leaf || static_cast<int>(right_idx.size()) < min_samples_leaf) {
    node->is_leaf = true;
    return node;
  }

  node->is_leaf = false;
  node->feature_index = best_feat;
  node->threshold = best_thresh;
  node->left = build_node(X, y, left_idx, depth + 1);
  node->right = build_node(X, y, right_idx, depth + 1);
  return node;
}


void GradientBoostedTreesClassifier::fit(const Dataset& train) {
  if (train.empty()) throw std::runtime_error("GradientBoostedTreesClassifier::fit: empty training set");
  if (train.X.size() != train.y.size()) throw std::runtime_error("GradientBoostedTreesClassifier::fit: X/y size mismatch");
  if (train.n_features <= 0) throw std::runtime_error("GradientBoostedTreesClassifier::fit: invalid n_features");
  if (train.n_classes <= 1) throw std::runtime_error("GradientBoostedTreesClassifier::fit: invalid n_classes");
  if (p_.n_estimators <= 0) throw std::runtime_error("GradientBoostedTreesClassifier::fit: n_estimators must be > 0");
  if (p_.learning_rate <= 0.0) throw std::runtime_error("GradientBoostedTreesClassifier::fit: learning_rate must be > 0");
  if (p_.max_depth <= 0) throw std::runtime_error("GradientBoostedTreesClassifier::fit: max_depth must be > 0");

  d_ = train.n_features;
  K_ = train.n_classes;
  const int n = static_cast<int>(train.size());

  init_bias_.assign(static_cast<size_t>(K_), 0.0);
  for (int k = 0; k < K_; ++k) {
    int pos = 0;
    for (int yi : train.y) if (yi == k) pos++;
    const double p = (static_cast<double>(pos) + 0.5) / (static_cast<double>(n) + 1.0);
    init_bias_[static_cast<size_t>(k)] = std::log(p / (1.0 - p));
  }

  trees_.clear();
  trees_.resize(static_cast<size_t>(K_));
  for (int k = 0; k < K_; ++k) {
    trees_[static_cast<size_t>(k)].reserve(static_cast<size_t>(p_.n_estimators));
  }

  std::vector<std::vector<double>> F(static_cast<size_t>(n), std::vector<double>(static_cast<size_t>(K_), 0.0));
  for (int i = 0; i < n; ++i) {
    for (int k = 0; k < K_; ++k) {
      F[static_cast<size_t>(i)][static_cast<size_t>(k)] = init_bias_[static_cast<size_t>(k)];
    }
  }

  std::mt19937 rng(p_.seed);

  std::vector<int> all_idx(n);
  std::iota(all_idx.begin(), all_idx.end(), 0);

  for (int m = 0; m < p_.n_estimators; ++m) {
    for (int k = 0; k < K_; ++k) {
      std::vector<double> r(static_cast<size_t>(n), 0.0);
      for (int i = 0; i < n; ++i) {
        const int yi = train.y[static_cast<size_t>(i)];
        const double ybin = (yi == k) ? 1.0 : 0.0;
        const double p = sigmoid(F[static_cast<size_t>(i)][static_cast<size_t>(k)]);
        r[static_cast<size_t>(i)] = ybin - p;
      }

      std::vector<int> idx = all_idx;
      if (p_.subsample < 1.0) {
        const int take = std::max(1, static_cast<int>(std::floor(p_.subsample * static_cast<double>(n))));
        std::shuffle(idx.begin(), idx.end(), rng);
        idx.resize(static_cast<size_t>(take));
      }

      RegressionTree tree;
      tree.max_depth = p_.max_depth;
      tree.min_samples_split = p_.min_samples_split;
      tree.min_samples_leaf = p_.min_samples_leaf;
      tree.fit(train.X, r, idx);

      for (int i = 0; i < n; ++i) {
        F[static_cast<size_t>(i)][static_cast<size_t>(k)] += p_.learning_rate * tree.predict_row(train.X[static_cast<size_t>(i)]);
      }

      trees_[static_cast<size_t>(k)].push_back(std::move(tree));
    }

    if (p_.verbose_every > 0 && ((m + 1) % p_.verbose_every == 0 || m == 0 || m == p_.n_estimators - 1)) {
      double loss = 0.0;
      for (int i = 0; i < n; ++i) {
        for (int k = 0; k < K_; ++k) {
          const double ybin = (train.y[static_cast<size_t>(i)] == k) ? 1.0 : 0.0;
          double p = sigmoid(F[static_cast<size_t>(i)][static_cast<size_t>(k)]);
          p = std::min(1.0 - 1e-12, std::max(1e-12, p));
          loss += -(ybin * std::log(p) + (1.0 - ybin) * std::log(1.0 - p));
        }
      }
      loss /= static_cast<double>(n * K_);

      int correct = 0;
      for (int i = 0; i < n; ++i) {
        int best_k = 0;
        double best = F[static_cast<size_t>(i)][0];
        for (int k = 1; k < K_; ++k) {
          const double s = F[static_cast<size_t>(i)][static_cast<size_t>(k)];
          if (s > best) {
            best = s;
            best_k = k;
          }
        }
        if (best_k == train.y[static_cast<size_t>(i)]) correct++;
      }
      double acc = static_cast<double>(correct) / static_cast<double>(n);

      std::cout << "iter " << (m + 1) << "/" << p_.n_estimators
                << " | loss=" << loss
                << " | train_acc=" << acc << "\n";
    }
  }

  fitted_ = true;
}

std::vector<int> GradientBoostedTreesClassifier::predict(const Dataset& ds) const {
  if (!fitted_) throw std::runtime_error("GradientBoostedTreesClassifier::predict: model not fitted");
  if (ds.empty()) return {};
  if (ds.n_features != d_) throw std::runtime_error("GradientBoostedTreesClassifier::predict: feature count mismatch");

  std::vector<int> pred;
  pred.reserve(ds.size());

  for (const auto& x : ds.X) {
    int best_k = 0;
    double best = init_bias_[0];
    for (const auto& tree : trees_[0]) {
      best += p_.learning_rate * tree.predict_row(x);
    }

    for (int k = 1; k < K_; ++k) {
      double s = init_bias_[static_cast<size_t>(k)];
      for (const auto& tree : trees_[static_cast<size_t>(k)]) {
        s += p_.learning_rate * tree.predict_row(x);
      }
      if (s > best) {
        best = s;
        best_k = k;
      }
    }

    pred.push_back(best_k);
  }

  return pred;
}
