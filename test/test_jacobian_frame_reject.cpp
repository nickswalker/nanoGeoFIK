// The franka_J_ik_* solvers assemble Jacobians for EndEffector, Flange and
// Link6 only. Any other frame used to fall through to the EndEffector
// Jacobian; it must now return 0 solutions with both outputs NaN.

#include <cmath>
#include <cstdlib>
#include <iostream>

#include "nanogeofik.h"

namespace {

using Q = std::array<double, 7>;
using Rows = std::array<Q, 8>;
using Js = std::array<std::array<std::array<double, 6>, 7>, 8>;

unsigned solve(int solver, const std::array<double, 3>& r,
               const std::array<double, 9>& R, const Q& q, Frame frame, Js& J,
               Rows& rows) {
  const Output out = Output::JointsAndJacobian;
  switch (solver) {
    case 0: return franka_J_ik_q4(r, R, q[3], J, rows, out, frame);
    case 1: return franka_J_ik_q5(r, R, q[4], J, rows, out, frame);
    case 2: return franka_J_ik_q6(r, R, q[5], J, rows, out, frame);
    case 3: return franka_J_ik_q7(r, R, q[6], J, rows, out, frame);
    default:
      return franka_J_ik_swivel(r, R, franka_swivel(q), J, rows, out, frame);
  }
}

}  // namespace

int main() {
  const Q q = {0.1, -0.5, 0.2, -2.0, 0.3, 1.8, 0.4};
  const Eigen::Matrix4d T = franka_fk(q);
  const std::array<double, 3> r = {T(0, 3), T(1, 3), T(2, 3)};
  const std::array<double, 9> R = {T(0, 0), T(0, 1), T(0, 2),
                                   T(1, 0), T(1, 1), T(1, 2),
                                   T(2, 0), T(2, 1), T(2, 2)};
  int failures = 0;
  for (int solver = 0; solver < 5; ++solver) {
    for (const Frame frame :
         {Frame::Link1, Frame::Link2, Frame::Link3, Frame::Link4,
          Frame::Link5, Frame::Link7}) {
      Js J;
      Rows rows;
      const unsigned n = solve(solver, r, R, q, frame, J, rows);
      bool all_nan = true;
      for (int i = 0; i < 8; ++i) {
        for (double v : rows[i]) all_nan = all_nan && std::isnan(v);
        for (const auto& row : J[i])
          for (double v : row) all_nan = all_nan && std::isnan(v);
      }
      if (n != 0 || !all_nan) {
        std::cerr << "solver " << solver << " frame "
                  << static_cast<int>(frame) << ": " << n
                  << " rows, outputs not all NaN\n";
        ++failures;
      }
    }
    for (const Frame frame :
         {Frame::EndEffector, Frame::Flange, Frame::Link6}) {
      Js J;
      Rows rows;
      const unsigned n = solve(solver, r, R, q, frame, J, rows);
      if (n == 0) {
        std::cerr << "solver " << solver << " frame "
                  << static_cast<int>(frame) << ": no rows\n";
        ++failures;
      }
    }
  }
  if (failures) {
    std::cerr << "FAIL\n";
    return EXIT_FAILURE;
  }
  std::cout << "PASS\n";
  return EXIT_SUCCESS;
}
