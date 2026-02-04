#include "models/random_forest.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>

void RandomForestClassifier::fit(const Dataset& train) {
  if (train.empty()) throw std::runtime_error("RandomForestClassifier::fit: empty training set");
  if (train.X.size() != train.y.size()) throw std::runtime_error("RandomForestClassifier::fit: X/y size mismatch");
  if (train.n_features <= 0) throw std::runtime_error("RandomForestClassifier::fit: invalid n_features");
  if (train.n_classes <= 1) throw std::runtime_error("RandomForestClassifier::fit: invalid n_classes");
  if (p_.n_estimators <= 0) throw std::runtime_error("RandomForestClassifier::fit: n_estimators must be > 0");

  d_ = train.n_features;
  K_ = train.n_classes;

  int m = p_.max_features;
  if (m <= 0) {
    m = static_cast<int>(std::sqrt(static_cast<double>(d_)));
    if (m < 1) m = 1;
  }
  if (m > d_) m = d_;

  trees_.clear();
  trees_.reserve(static_cast<size_t>(p_.n_estimators));

  std::mt19937 rng(p_.seed);
  std::uniform_int_distribution<int> uni(0, static_cast<int>(train.size()) - 1);

  const int n = static_cast<int>(train.size());

  for (int t = 0; t < p_.n_estimators; ++t) {
    std::vector<int> idx;
    idx.reserve(static_cast<size_t>(n));

    if (p_.bootstrap) {
      for (int i = 0; i < n; ++i) idx.push_back(uni(rng));
    } else {
      idx.resize(static_cast<size_t>(n));
      std::iota(idx.begin(), idx.end(), 0);
    }

    DecisionTreeClassifier::Params tp;
    tp.max_depth = p_.max_depth;
    tp.min_samples_split = p_.min_samples_split;
    tp.min_samples_leaf = p_.min_samples_leaf;
    tp.max_features = m;
    tp.seed = static_cast<uint32_t>(p_.seed + 101u * static_cast<uint32_t>(t));

    DecisionTreeClassifier tree(tp);
    tree.fit(train, idx);
    trees_.push_back(std::move(tree));
  }
}

std::vector<int> RandomForestClassifier::predict(const Dataset& ds) const {
  if (ds.empty()) return {};
  if (trees_.empty()) throw std::runtime_error("RandomForestClassifier::predict: model not fitted");
  if (ds.n_features != d_) throw std::runtime_error("RandomForestClassifier::predict: feature count mismatch");

  const size_t n = ds.size();
  std::vector<int> vote_counts(n * static_cast<size_t>(K_), 0);

  for (const auto& tree : trees_) {
    std::vector<int> p = tree.predict(ds);
    for (size_t i = 0; i < n; ++i) {
      int lbl = p[i];
      if (0 <= lbl && lbl < K_) {
        vote_counts[i * static_cast<size_t>(K_) + static_cast<size_t>(lbl)] += 1;
      }
    }
  }

  std::vector<int> pred;
  pred.reserve(n);

  for (size_t i = 0; i < n; ++i) {
    int best = 0;
    int best_count = vote_counts[i * static_cast<size_t>(K_) + 0];
    for (int c = 1; c < K_; ++c) {
      int cnt = vote_counts[i * static_cast<size_t>(K_) + static_cast<size_t>(c)];
      if (cnt > best_count) {
        best_count = cnt;
        best = c;
      }
    }
    pred.push_back(best);
  }

  return pred;
}
