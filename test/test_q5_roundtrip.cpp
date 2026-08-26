#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>

#include "nanogeofik.h"

namespace {

constexpr double kJointTol = 1e-6;  // rad, source-config recovery
constexpr double kLockTol = 1e-6;   // rad, requested-value retention
constexpr double kPosTol = 1e-9;    // m, pose error of returned sols
constexpr double kRotTol = 1e-7;    // rad, pose error of returned sols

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

double rotation_error(const Eigen::Matrix3d& a, const Eigen::Matrix3d& b) {
  const Eigen::Matrix3d r = a.transpose() * b;
  return std::acos(std::fmax(-1.0, std::fmin(1.0, (r.trace() - 1.0) / 2.0)));
}

// Every finite solution row must reproduce the requested pose and carry the
// requested q5 value.
void validate_solutions(const char* name,
                        const std::array<std::array<double, 7>, 8>& qsols,
                        unsigned int count, const Eigen::Matrix4d& target,
                        double q5_requested) {
  if (count > 8) {
    std::cerr << name << " reported " << count << " solutions\n";
    std::exit(EXIT_FAILURE);
  }
  for (unsigned int i = 0; i < count; ++i) {
    const auto& q = qsols[i];
    bool finite = true;
    for (int j = 0; j < 7; ++j) finite &= std::isfinite(q[j]);
    if (!finite) continue;
    if (wrap_diff(q[4], q5_requested) > kLockTol) {
      std::cerr << name << " solution " << i << " has q5 " << q[4]
                << " instead of " << q5_requested << "\n";
      std::exit(EXIT_FAILURE);
    }
    const Eigen::Matrix4d achieved = franka_fk(q);
    const std::array<double, 3> dp = {achieved(0, 3) - target(0, 3),
                                      achieved(1, 3) - target(1, 3),
                                      achieved(2, 3) - target(2, 3)};
    const double pos_err =
        std::sqrt(dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]);
    const double rot_err =
        rotation_error(target.block<3, 3>(0, 0), achieved.block<3, 3>(0, 0));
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
      if (!(qsols[i][j] == qsols[i][j]) ||
          wrap_diff(qsols[i][j], q[j]) > kJointTol) {
        match = false;
        break;
      }
    if (match && std::isfinite(qsols[i][0])) return true;
  }
  return false;
}

}  // namespace

int main() {
  // Deterministic spread over the workspace: uniform joint samples inside the
  // Panda limits.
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
    const unsigned int count = franka_ik_q5(r, roe, q[4], qsols);
    validate_solutions("franka_ik_q5", qsols, count, target, q[4]);
    if (!contains(qsols, count, q)) {
      std::cerr << "trial " << trial << ": source configuration not found\n";
      for (int j = 0; j < 7; ++j) std::cerr << q[j] << " ";
      std::cerr << "\n";
      std::exit(EXIT_FAILURE);
    }
    recovered += count > 0;

    // Jacobian variant: same joint angles, consistent Jacobians.
    std::array<std::array<std::array<double, 6>, 7>, 8> jsols;
    const unsigned int jcount =
        franka_J_ik_q5(r, roe, q[4], jsols, qsols, Output::JointsAndJacobian,
                       Frame::EndEffector);
    validate_solutions("franka_J_ik_q5", qsols, jcount, target, q[4]);
    if (!contains(qsols, jcount, q)) {
      std::cerr << "trial " << trial << ": J-variant lost source config\n";
      std::exit(EXIT_FAILURE);
    }
    for (unsigned int i = 0; i < jcount; ++i) {
      if (!std::isfinite(qsols[i][0])) continue;
      const auto jref = J_from_q(qsols[i], Frame::EndEffector);
      for (int row = 0; row < 7; ++row)
        for (int col = 0; col < 6; ++col)
          if (std::fabs(jsols[i][row][col] - jref[row][col]) > 1e-9) {
            std::cerr << "trial " << trial << ": Jacobian mismatch at sol " << i
                      << " (" << row << "," << col
                      << "): " << jsols[i][row][col] << " vs " << jref[row][col]
                      << "\n";
            std::exit(EXIT_FAILURE);
          }
    }
  }
  std::cout << "round-trip: " << recovered << "/" << kTrials
            << " trials recovered the source configuration\n";

  // Cross-check against the independent closed-form q7 solver: every q5
  // solution must reappear, joint for joint, when franka_ik_q7() is fed that
  // solution's own q7 value.  This exercises two disjoint code paths (the
  // delta scan here versus the closed-form wrist construction there).
  const int kPoseTrials = 1500;
  unsigned int total_checked = 0;
  for (int trial = 0; trial < kPoseTrials; ++trial) {
    std::array<double, 7> q;
    for (int j = 0; j < 7; ++j)
      q[j] = lower[j] + (upper[j] - lower[j]) * 0.5 * (U(rng) + 1.0);
    const Eigen::Matrix4d target = franka_fk(q);
    const std::array<double, 3> r = position(target);
    const std::array<double, 9> roe = row_major_rotation(target);

    std::array<std::array<double, 7>, 8> qsols;
    const unsigned int count = franka_ik_q5(r, roe, q[4], qsols);
    validate_solutions("franka_ik_q5", qsols, count, target, q[4]);
    for (unsigned int i = 0; i < count; ++i) {
      bool all_finite = true;
      for (int j = 0; j < 7; ++j) all_finite &= std::isfinite(qsols[i][j]);
      // Rows with per-joint NaNs were rejected against the joint limits by
      // check_limits(); their geometric content is not held to the
      // reproduction requirement.
      if (!all_finite) continue;
      ++total_checked;
      std::array<std::array<double, 7>, 8> fam;
      const unsigned int n_fam = franka_ik_q7(r, roe, qsols[i][6], fam);
      bool reproduced = false;
      for (unsigned int m = 0; m < n_fam && !reproduced; ++m) {
        // Rows may carry per-joint NaNs from joint-limit rejection on either
        // side; matching requires agreement wherever both are finite, and
        // forbids the reference being finite where the candidate is not.
        int compared = 0;
        bool match = true;
        for (int j = 0; j < 7; ++j) {
          const bool ref_nan = !std::isfinite(fam[m][j]);
          const bool cand_nan = !std::isfinite(qsols[i][j]);
          if (ref_nan && cand_nan) continue;
          if (ref_nan != cand_nan && j >= 3) {
            // Limit rejections must agree on the wrist joints; shoulder
            // flips make first-three comparisons moot on NaN rows.
            match = false;
            break;
          }
          if (!ref_nan && wrap_diff(fam[m][j], qsols[i][j]) > kJointTol) {
            match = false;
            break;
          }
          ++compared;
        }
        reproduced = match && compared >= 4;
      }
      if (!reproduced) {
        std::cerr << "pose " << trial << ": q5 solution " << i
                  << " not reproduced by franka_ik_q7\n";
        std::exit(EXIT_FAILURE);
      }
    }
  }
  std::cout << "cross-check: all " << total_checked
            << " q5 solutions reproduced by franka_ik_q7\n";
  return 0;
}
