#pragma once
#include "dataset.hpp"
#include "regression_dataset.hpp"

#include <vector>

class StandardScaler {
public:
  void fit(const std::vector<std::vector<double>>& X);
  std::vector<std::vector<double>> transform(const std::vector<std::vector<double>>& X) const;
  void transform_in_place(std::vector<std::vector<double>>& X) const;

  void fit(const Dataset& ds) { fit(ds.X); }
  Dataset transform(const Dataset& ds) const;

  void fit(const RegressionDataset& ds) { fit(ds.X); }
  RegressionDataset transform(const RegressionDataset& ds) const;

  const std::vector<double>& mean() const { return mean_; }
  const std::vector<double>& stdev() const { return stdev_; }

private:
  std::vector<double> mean_;
  std::vector<double> stdev_;
  bool fitted_ = false;
};
