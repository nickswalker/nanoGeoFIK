#include <cmath>
#include <cstdlib>
#include <iostream>

#include "nanogeofik.h"

namespace {

constexpr double kTolerance = 1e-6;

std::array<double, 3> position(const Eigen::Matrix4d& transform) {
  return {transform(0, 3), transform(1, 3), transform(2, 3)};
}

std::array<double, 9> row_major_rotation(const Eigen::Matrix4d& transform) {
  return {transform(0, 0), transform(0, 1), transform(0, 2),
          transform(1, 0), transform(1, 1), transform(1, 2),
          transform(2, 0), transform(2, 1), transform(2, 2)};
}

void require_requested_value(
    const char* name, const std::array<std::array<double, 7>, 8>& solutions,
    const unsigned int count, const unsigned int index,
    const double requested) {
  if (count == 0) {
    std::cerr << name << " returned no solutions\n";
    std::exit(EXIT_FAILURE);
  }
  for (unsigned int i = 0; i < count; ++i) {
    if (!std::isfinite(solutions[i][index]) ||
        std::abs(std::remainder(solutions[i][index] - requested, 2.0 * PI)) >
            kTolerance) {
      std::cerr << name << " did not retain the requested joint value\n";
      std::exit(EXIT_FAILURE);
    }
  }
}

}  // namespace

int main() {
  const std::array<double, 7> q = {
      -2.3798747637, -1.1002443987, 1.2588944681,  -0.8114087926,
      0.0069633049,  3.6374100440,  -2.8281965719,
  };
  const Eigen::Matrix4d target = franka_fk(q);
  const std::array<double, 3> r = position(target);
  const std::array<double, 9> roe = row_major_rotation(target);
  std::array<std::array<double, 7>, 8> solutions;

  unsigned int count = franka_ik_q4(r, roe, q[3], solutions);
  require_requested_value("franka_ik_q4", solutions, count, 3, q[3]);

  count = franka_ik_q6(r, roe, q[5], solutions);
  require_requested_value("franka_ik_q6", solutions, count, 5, q[5]);
}
