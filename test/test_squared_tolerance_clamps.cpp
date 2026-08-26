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
  bool found_finite = false;
  for (unsigned int i = 0; i < count; ++i) {
    bool finite = true;
    for (double value : solutions[i]) finite = finite && std::isfinite(value);
    if (!finite) continue;
    found_finite = true;
    if ((franka_fk(solutions[i]) - target).cwiseAbs().maxCoeff() > 1e-6) {
      std::cerr << name << " returned a pose-invalid branch\n";
      std::exit(EXIT_FAILURE);
    }
  }
  if (!found_finite) {
    std::cerr << name << " returned no finite branch\n";
    std::exit(EXIT_FAILURE);
  }
}

}  // namespace

int main() {
  std::array<std::array<double, 7>, 8> solutions;
  std::array<std::array<std::array<double, 6>, 7>, 8> jacobians;

  const std::array<double, 7> q6_parallel = {
      -1.05464711848,  1.3345002574, -0.576589147925, -1.81405501765,
      0.0917277918689, PI,           -2.21299863104,
  };
  Eigen::Matrix4d target = franka_fk(q6_parallel);
  auto r = position(target);
  auto roe = rotation(target);
  unsigned int count = franka_ik_q6(r, roe, q6_parallel[5], solutions);
  require_pose_valid("franka_ik_q6", solutions, count, target);
  count = franka_J_ik_q6(r, roe, q6_parallel[5], jacobians, solutions,
                         Output::JointsAndJacobian);
  require_pose_valid("franka_J_ik_q6", solutions, count, target);

  const std::array<double, 7> swivel = {
      1.03731590442,  1.09383203991,  -2.02746013595,
      -1.21662628079, -1.60025184426, PI,
      1.13012511257,
  };
  target = franka_fk(swivel);
  r = position(target);
  roe = rotation(target);
  count = franka_ik_swivel(r, roe, franka_swivel(swivel), solutions,
                           SolverTuning{PI / 2, 0, 600, 3});
  require_pose_valid("franka_ik_swivel", solutions, count, target);
}
