#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>

#include "nanogeofik.h"

namespace {

constexpr double kJointTol = 1e-6;
constexpr double kLockTol = 1e-6;
constexpr double kPosTol = 1e-9;
constexpr double kRotTol = 1e-7;

std::array<double, 3> position(const Eigen::Matrix4d& transform) {
  return {transform(0, 3), transform(1, 3), transform(2, 3)};
}

std::array<double, 9> row_major_rotation(const Eigen::Matrix4d& transform) {
  return {transform(0, 0), transform(0, 1), transform(0, 2),
          transform(1, 0), transform(1, 1), transform(1, 2),
          transform(2, 0), transform(2, 1), transform(2, 2)};
}

double wrap_diff(double a, double b) {
  return std::fabs(std::remainder(a - b, 2.0 * PI));
}

void validate_solutions(const char* name,
                        const std::array<std::array<double, 7>, 8>& qsols,
                        unsigned int count, const Eigen::Matrix4d& target,
                        double q7_requested) {
  if (count > 8) {
    std::cerr << name << " reported " << count << " solutions\n";
    std::exit(EXIT_FAILURE);
  }
  for (unsigned int i = 0; i < count; ++i) {
    const auto& q = qsols[i];
    bool finite = true;
    for (int j = 0; j < 7; ++j) finite &= std::isfinite(q[j]);
    if (!finite) continue;
    if (wrap_diff(q[6], q7_requested) > kLockTol) {
      std::cerr << name << " solution " << i << " has q7 " << q[6]
                << " instead of " << q7_requested << "\n";
      std::exit(EXIT_FAILURE);
    }
    const Eigen::Matrix4d achieved = franka_fk(q);
    const double dp[3] = {achieved(0, 3) - target(0, 3),
                          achieved(1, 3) - target(1, 3),
                          achieved(2, 3) - target(2, 3)};
    const double pos_err =
        std::sqrt(dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]);
    const Eigen::Matrix3d rrel =
        target.block<3, 3>(0, 0).transpose() * achieved.block<3, 3>(0, 0);
    const double rot_err =
        std::acos(std::fmax(-1.0, std::fmin(1.0, (rrel.trace() - 1.0) / 2.0)));
    if (pos_err > kPosTol || rot_err > kRotTol) {
      std::cerr << name << " solution " << i << " pose error: pos " << pos_err
                << " m, rot " << rot_err << " rad\n";
      std::exit(EXIT_FAILURE);
    }
  }
}

bool contains(const std::array<std::array<double, 7>, 8>& qsols,
              unsigned int count, const std::array<double, 7>& q) {
  for (unsigned int i = 0; i < count; ++i) {
    bool match = true;
    for (int j = 0; j < 7; ++j)
      if (!std::isfinite(qsols[i][j]) ||
          wrap_diff(qsols[i][j], q[j]) > kJointTol) {
        match = false;
        break;
      }
    if (match) return true;
  }
  return false;
}

// Kinematically valid elbow-down configuration with l < d3+d5. Its alpha2
// is negative, forcing q4 = +0.3 and q6 = -0.4, both outside the Panda
// limits -- an example of why the flat-window enumeration gate never drops
// a limit-valid solution.
const std::array<double, 7> kBeyondGateConfig = {-0.4, 0.6,  -1.8, 0.3,
                                                 0.9,  -0.4, 1.2};

}  // namespace

int main() {
  // Note: configurations outside the flat window with an elbow-down
  // assembly (l < d3+d5) structurally carry q4 >= 0 and violate the Panda
  // q4 limit; check_limits() NaNs those joints and such rows are skipped
  // by the matchers below.
  // kBeyondGateConfig documents such a configuration.

  // 2. Random round-trip over joint-limit-sampled configurations, plus a
  // mutual cross-check against the independent q5 scan path: every fully
  // finite q7 solution must be reproduced by franka_ik_q5() at the
  // solution's own q5 value.
  std::mt19937_64 rng(20260822);
  std::uniform_real_distribution<double> U(-1.0, 1.0);
  const std::array<double, 7> lower = {-2.8973, -1.7628, -2.8973, -3.0718,
                                       -2.8973, -0.0175, -2.8973};
  const std::array<double, 7> upper = {2.8973, 1.7628, 2.8973, -0.0698,
                                       2.8973, 3.7525, 2.8973};
  constexpr int kTrials = 4000;
  int recovered = 0;
  for (int trial = 0; trial < kTrials; ++trial) {
    std::array<double, 7> q;
    for (int j = 0; j < 7; ++j)
      q[j] = lower[j] + (upper[j] - lower[j]) * 0.5 * (U(rng) + 1.0);
    const Eigen::Matrix4d target = franka_fk(q);
    const std::array<double, 3> r = position(target);
    const std::array<double, 9> roe = row_major_rotation(target);

    std::array<std::array<double, 7>, 8> qsols;
    const unsigned int count = franka_ik_q7(r, roe, q[6], qsols);
    validate_solutions("franka_ik_q7", qsols, count, target, q[6]);
    if (!contains(qsols, count, q)) {
      std::cerr << "trial " << trial << ": source configuration lost\n";
      std::exit(EXIT_FAILURE);
    }
    ++recovered;

    for (unsigned int i = 0; i < count; ++i) {
      bool all_finite = true;
      for (int j = 0; j < 7; ++j) all_finite &= std::isfinite(qsols[i][j]);
      if (!all_finite) continue;
      std::array<std::array<double, 7>, 8> qsol5;
      const unsigned int n5 = franka_ik_q5(r, roe, qsols[i][4], qsol5);
      bool reproduced = false;
      for (unsigned int m = 0; m < n5 && !reproduced; ++m) {
        bool match = true;
        for (int j = 0; j < 7; ++j)
          if (!std::isfinite(qsol5[m][j]) ||
              wrap_diff(qsol5[m][j], qsols[i][j]) > kJointTol) {
            match = false;
            break;
          }
        reproduced = match;
      }
      if (!reproduced) {
        std::cerr << "trial " << trial << ": q7 solution " << i
                  << " not reproduced by franka_ik_q5\n";
        std::exit(EXIT_FAILURE);
      }
    }
  }
  std::cout << "round-trip: " << recovered << "/" << kTrials
            << " trials recovered the source configuration\n";

  // 3. Jacobian variant consistency on a smaller batch.
  constexpr int kJTrials = 500;
  for (int trial = 0; trial < kJTrials; ++trial) {
    std::array<double, 7> q;
    for (int j = 0; j < 7; ++j)
      q[j] = lower[j] + (upper[j] - lower[j]) * 0.5 * (U(rng) + 1.0);
    const Eigen::Matrix4d target = franka_fk(q);
    const std::array<double, 3> r = position(target);
    const std::array<double, 9> roe = row_major_rotation(target);

    std::array<std::array<std::array<double, 6>, 7>, 8> jsols;
    std::array<std::array<double, 7>, 8> qsols;
    const unsigned int count =
        franka_J_ik_q7(r, roe, q[6], jsols, qsols, Output::JointsAndJacobian,
                       Frame::EndEffector);
    validate_solutions("franka_J_ik_q7", qsols, count, target, q[6]);
    if (!contains(qsols, count, q)) {
      std::cerr << "J variant lost source configuration\n";
      std::exit(EXIT_FAILURE);
    }
    for (unsigned int i = 0; i < count; ++i) {
      if (!std::isfinite(qsols[i][0])) continue;
      const auto jref = J_from_q(qsols[i], Frame::EndEffector);
      for (int row = 0; row < 7; ++row)
        for (int col = 0; col < 6; ++col)
          if (std::fabs(jsols[i][row][col] - jref[row][col]) > 1e-9) {
            std::cerr << "Jacobian mismatch at solution " << i << "\n";
            std::exit(EXIT_FAILURE);
          }
    }
  }
  std::cout << "Jacobian variant consistent\n";
  return 0;
}
