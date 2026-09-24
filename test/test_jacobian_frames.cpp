// Regression test: J_from_q() at every frame agrees with differentiating
// franka_fk() at that frame.  For Link1 .. Link6 it used to take the moments
// about the link-7 origin, so its linear rows were off by up to ~0.5 m/rad.
// Also checks that franka_J_ik_q7() at link 6 agrees with J_from_q() of its
// own rows.
//
//   g++ -std=c++17 -O3 -march=native -I. -I/usr/include/eigen3 test/test_jacobian_frames.cpp nanogeofik.cpp -o test_jacobian_frames

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>

#include "nanogeofik.h"

namespace {

using Q7 = std::array<double, 7>;

// Angular and linear velocity of frame `ee` per unit rate of joint j, by
// central differences of franka_fk().
std::array<double, 6> numerical_twist(const Q7& q, const int j,
                                      const Frame ee) {
  constexpr double h = 1e-6;
  Q7 plus = q, minus = q;
  plus[j] += h;
  minus[j] -= h;
  const Eigen::Matrix4d Tp = franka_fk(plus, ee), Tm = franka_fk(minus, ee);
  const Eigen::Matrix3d R = franka_fk(q, ee).block<3, 3>(0, 0);
  // dR/dq * R^T is the skew matrix of the angular velocity.
  const Eigen::Matrix3d W =
      (Tp.block<3, 3>(0, 0) - Tm.block<3, 3>(0, 0)) / (2 * h) * R.transpose();
  const Eigen::Vector3d v = (Tp.block<3, 1>(0, 3) - Tm.block<3, 1>(0, 3)) / (2 * h);
  return {W(2, 1), W(0, 2), W(1, 0), v[0], v[1], v[2]};
}

}  // namespace

int main() {
  const Q7 lower = {-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175,
                    -2.8973};
  const Q7 upper = {2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973};
  const Frame frames[] = {Frame::Link1, Frame::Link2, Frame::Link3,
                          Frame::Link4, Frame::Link5, Frame::Link6,
                          Frame::Link7, Frame::Flange, Frame::EndEffector};
  const char* names[] = {"Link1", "Link2", "Link3",  "Link4", "Link5",
                         "Link6", "Link7", "Flange", "EndEffector"};
  std::mt19937_64 rng(20260924);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  constexpr double kTol = 1e-7;  // finite-difference accuracy at h = 1e-6
  bool ok = true;

  for (int f = 0; f < 9; ++f) {
    double worst = 0.0;
    for (int trial = 0; trial < 200; ++trial) {
      Q7 q;
      for (int j = 0; j < 7; ++j) q[j] = lower[j] + (upper[j] - lower[j]) * U(rng);
      const auto J = J_from_q(q, frames[f]);
      for (int j = 0; j < 7; ++j) {
        const auto expected = numerical_twist(q, j, frames[f]);
        for (int k = 0; k < 6; ++k)
          worst = std::max(worst, std::fabs(J[j][k] - expected[k]));
      }
    }
    std::cout << names[f] << ": max |J_from_q - d(franka_fk)/dq| = " << worst
              << "\n";
    ok &= worst < kTol;
  }

  // franka_J_ik_q7 at link 6 must describe the rows it returns.
  double worst_ik = 0.0;
  for (int trial = 0; trial < 200; ++trial) {
    Q7 q;
    for (int j = 0; j < 7; ++j) q[j] = lower[j] + (upper[j] - lower[j]) * U(rng);
    const Eigen::Matrix4d T = franka_fk(q);
    const std::array<double, 3> r = {T(0, 3), T(1, 3), T(2, 3)};
    const std::array<double, 9> R = {T(0, 0), T(0, 1), T(0, 2), T(1, 0), T(1, 1),
                                     T(1, 2), T(2, 0), T(2, 1), T(2, 2)};
    std::array<std::array<std::array<double, 6>, 7>, 8> Jsols;
    std::array<std::array<double, 7>, 8> qsols;
    const unsigned int count = franka_J_ik_q7(
        r, R, q[6], Jsols, qsols, Output::JointsAndJacobian, Frame::Link6);
    for (unsigned int row = 0; row < count; ++row) {
      bool finite = true;
      for (double v : qsols[row]) finite &= std::isfinite(v);
      if (!finite) continue;
      const auto J = J_from_q(qsols[row], Frame::Link6);
      for (int j = 0; j < 7; ++j)
        for (int k = 0; k < 6; ++k)
          worst_ik = std::max(worst_ik, std::fabs(J[j][k] - Jsols[row][j][k]));
    }
  }
  std::cout << "franka_J_ik_q7 at Link6 vs J_from_q of its rows: " << worst_ik
            << "\n";
  ok &= worst_ik < 1e-9;

  if (!ok) {
    std::cerr << "FAIL\n";
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
