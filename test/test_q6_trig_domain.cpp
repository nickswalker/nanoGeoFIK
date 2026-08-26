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

void require_pose_valid(const char* name,
                        const std::array<std::array<double, 7>, 8>& solutions,
                        unsigned int count, const Eigen::Matrix4d& target) {
  bool found_valid = false;
  for (unsigned int i = 0; i < count; ++i) {
    bool finite = true;
    for (double value : solutions[i]) finite = finite && std::isfinite(value);
    if (!finite) continue;
    if ((franka_fk(solutions[i]) - target).cwiseAbs().maxCoeff() > 1e-6) {
      std::cerr << name << " returned a pose-invalid branch\n";
      std::exit(EXIT_FAILURE);
    }
    found_valid = true;
  }
  if (!found_valid) {
    std::cerr << name << " returned no finite branch\n";
    std::exit(EXIT_FAILURE);
  }
}

}  // namespace

int main() {
  const std::array<double, 7> q = {
      0.32438517684598178, 0.80536738252067019,   0.58889046387096489,
      -1.9078856003720273, -0.082791214139717795, -0.005612445096538082,
      2.355673670776119,
  };
  const Eigen::Matrix4d target = franka_fk(q);
  const auto r = position(target);
  const auto roe = rotation(target);
  std::array<std::array<double, 7>, 8> solutions;
  std::array<std::array<std::array<double, 6>, 7>, 8> jacobians;

  unsigned int count = franka_ik_q6(r, roe, q[5], solutions);
  require_pose_valid("franka_ik_q6", solutions, count, target);
  count = franka_J_ik_q6(r, roe, q[5], jacobians, solutions,
                         Output::JointsAndJacobian);
  require_pose_valid("franka_J_ik_q6", solutions, count, target);
}
