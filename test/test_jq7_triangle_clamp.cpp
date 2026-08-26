#include <cmath>
#include <cstdlib>
#include <iostream>

#include "nanogeofik.h"

int main() {
  const std::array<double, 7> q = {
      -0.238463930613, -0.663926920168, -1.01501061811, -0.467002043653,
      -2.1676313079,   0.286166553673,  1.10908550651,
  };
  Eigen::Matrix4d target = franka_fk(q);
  target.block<3, 1>(0, 3) +=
      0.00106034468217 *
      Eigen::Vector3d(-0.313387625231, 0.846205326848, 0.430957934336);
  const std::array<double, 3> r = {target(0, 3), target(1, 3), target(2, 3)};
  const std::array<double, 9> roe = {target(0, 0), target(0, 1), target(0, 2),
                                     target(1, 0), target(1, 1), target(1, 2),
                                     target(2, 0), target(2, 1), target(2, 2)};
  std::array<std::array<double, 7>, 8> solutions;
  std::array<std::array<std::array<double, 6>, 7>, 8> jacobians;
  const unsigned int count = franka_J_ik_q7(r, roe, q[6], jacobians, solutions,
                                            Output::JointsAndJacobian);

  for (unsigned int i = 0; i < count; ++i) {
    bool finite = true;
    for (double value : solutions[i]) finite = finite && std::isfinite(value);
    if (finite &&
        (franka_fk(solutions[i]) - target).cwiseAbs().maxCoeff() > 1e-6) {
      std::cerr << "franka_J_ik_q7 returned a pose-invalid branch\n";
      return EXIT_FAILURE;
    }
  }
}
