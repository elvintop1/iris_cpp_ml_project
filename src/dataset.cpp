#include "dataset.hpp"

#include "utils/parse.hpp"
#include "utils/str.hpp"

#include <fstream>
#include <stdexcept>
#include <unordered_map>

static int iris_label_to_id(std::string label_raw) {
  using utils::starts_with;
  using utils::to_lower;
  using utils::trim;

  std::string s = to_lower(trim(std::move(label_raw)));

  if (starts_with(s, "iris-")) s = s.substr(5);

  if (s == "setosa") return 0;
  if (s == "versicolor") return 1;
  if (s == "virginica") return 2;

  throw std::runtime_error("Unknown Iris label: '" + s + "'");
}

Dataset load_iris_csv(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("Failed to open dataset file: " + path);

  Dataset ds;
  ds.n_features = 4;
  ds.n_classes = 3;

  std::string line;
  size_t line_no = 0;

  while (std::getline(in, line)) {
    ++line_no;
    line = utils::trim(line);
    if (line.empty()) continue;

    auto tokens = utils::split(line, ',');
    if (tokens.size() < 5) continue;

    double tmp = 0.0;


    bool looks_like_kaggle_with_id = false;
    if (tokens.size() >= 6) {
      int id = 0;
      looks_like_kaggle_with_id = utils::try_parse_int(tokens[0], id) &&
                                  utils::try_parse_double(tokens[1], tmp);
    }

    int feature_start = looks_like_kaggle_with_id ? 1 : 0;
    int label_index = static_cast<int>(tokens.size()) - 1;

    if (!utils::try_parse_double(tokens[feature_start], tmp)) {
      continue;
    }

    std::vector<double> x(ds.n_features, 0.0);
    for (int j = 0; j < ds.n_features; ++j) {
      const int idx = feature_start + j;
      if (idx >= static_cast<int>(tokens.size())) {
        throw std::runtime_error("Bad row (not enough columns) at line " + std::to_string(line_no));
      }
      double v = 0.0;
      if (!utils::try_parse_double(tokens[idx], v)) {
        throw std::runtime_error("Non-numeric feature at line " + std::to_string(line_no) + ": '" +
                                 tokens[idx] + "'");
      }
      x[j] = v;
    }

    int y = iris_label_to_id(tokens[label_index]);

    ds.X.push_back(std::move(x));
    ds.y.push_back(y);
  }

  if (ds.X.empty()) {
    throw std::runtime_error("No data rows parsed from: " + path + "\n"
                             "Make sure the file is Iris CSV-like.");
  }

  if (ds.X.size() != ds.y.size()) {
    throw std::runtime_error("Parsed X and y size mismatch (this should not happen).");
  }

  return ds;
}
