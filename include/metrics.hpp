#pragma once
#include <vector>


double accuracy(const std::vector<int>& y_true, const std::vector<int>& y_pred);

std::vector<std::vector<int>> confusion_matrix(const std::vector<int>& y_true,
                                               const std::vector<int>& y_pred,
                                               int K);


double mean_squared_error(const std::vector<double>& y_true, const std::vector<double>& y_pred);

double mean_absolute_error(const std::vector<double>& y_true, const std::vector<double>& y_pred);

double r2_score(const std::vector<double>& y_true, const std::vector<double>& y_pred);
