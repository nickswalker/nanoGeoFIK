#include <cmath>
#include <cstdlib>
#include <iostream>

#include "nanogeofik.h"

namespace {

std::array<double, 3> position(const Eigen::Matrix4d& transform) {
  return {transform(0, 3), transform(1, 3), transform(2, 3)};
}

std::array<double, 9> rotation(const Eigen::Matrix4d& transform) {
  return {transform(0, 0), transform(0, 1), transform(0, 2),
          transform(1, 0), transform(1, 1), transform(1, 2),
          transform(2, 0), transform(2, 1), transform(2, 2)};
}

}  // namespace

int main() {
  const std::array<double, 7> q = {
      -2.526588954372651,   0.37982109339531389,  1.1727048070838824,
      -0.55445291520266915, -0.76197192059044294, 2.22097825087608,
      2.5836651767904724,
  };
  const Eigen::Matrix4d target = franka_fk(q);
  std::array<std::array<double, 7>, 8> solutions;
  const unsigned int count =
      franka_ik_q7(position(target), rotation(target), q[6], solutions);

  bool found_valid = false;
  for (unsigned int i = 0; i < count; ++i) {
    bool finite = true;
    for (double value : solutions[i]) finite = finite && std::isfinite(value);
    if (!finite) continue;
    if ((franka_fk(solutions[i]) - target).cwiseAbs().maxCoeff() > 1e-6) {
      std::cerr << "franka_ik_q7 returned a pose-invalid branch\n";
      return EXIT_FAILURE;
    }
    found_valid = true;
  }
  if (!found_valid) {
    std::cerr << "franka_ik_q7 returned no finite branch\n";
    return EXIT_FAILURE;
  }
}
