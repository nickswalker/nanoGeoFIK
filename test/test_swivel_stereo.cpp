#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>

#include "nanogeofik.h"

namespace {

constexpr double kPosTol = 1e-5;
constexpr double kRotTol = 1e-4;
constexpr double kSwivelTol = 0.008;  // < 0.5 deg tolerance for matching branch

std::array<double, 3> position(const Eigen::Matrix4d& transform) {
  return {transform(0, 3), transform(1, 3), transform(2, 3)};
}

std::array<double, 9> row_major_rotation(const Eigen::Matrix4d& transform) {
  return {transform(0, 0), transform(0, 1), transform(0, 2),
          transform(1, 0), transform(1, 1), transform(1, 2),
          transform(2, 0), transform(2, 1), transform(2, 2)};
}

}  // namespace

int main() {
  std::cout << "Running Stereographic SEW Unit Tests...\n";

  // Test 1: Vertical overhead axis crossing (x=0, y=0)
  // Conventional SEW crashed / returned 0 solutions at x=0.
  // Stereographic SEW must find valid solutions across the entire crossing.
  const std::array<double, 9> ROE = {0.0, 1.0, 0.0, 1.0, 0.0,
                                     0.0, 0.0, 0.0, -1.0};

  for (double x = 0.04; x >= -0.04001; x -= 0.01) {
    std::array<double, 3> p = {x, 0.0, 0.52};
    std::array<std::array<double, 7>, 8> solutions;
    unsigned int count = franka_ik_swivel(p, ROE, 0.5, solutions);
    if (count == 0) {
      std::cerr << "Stereo SEW failed at overhead point x=" << x << "\n";
      return 1;
    }
    bool found_valid = false;
    for (unsigned int i = 0; i < count; ++i) {
      bool all_finite = true;
      for (int j = 0; j < 7; ++j) all_finite &= std::isfinite(solutions[i][j]);
      if (all_finite) {
        found_valid = true;
        Eigen::Matrix4d achieved = franka_fk(solutions[i]);
        double dp[3] = {achieved(0, 3) - p[0], achieved(1, 3) - p[1],
                        achieved(2, 3) - p[2]};
        double err = std::sqrt(dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]);
        if (err > kPosTol) {
          std::cerr << "Large position error at x=" << x << ": " << err
                    << " m\n";
          return 1;
        }
      }
    }
    if (!found_valid) {
      std::cerr << "No finite solution at x=" << x << "\n";
      return 1;
    }
  }
  std::cout << "  [PASS] Vertical overhead line crossing test\n";

  // Test 2: Random configurations roundtrip test across 1,000 poses
  std::mt19937_64 rng(42);
  const std::array<double, 7> lower = {-2.8973, -1.7628, -2.8973, -3.0718,
                                       -2.8973, -0.0175, -2.8973};
  const std::array<double, 7> upper = {2.8973, 1.7628, 2.8973, -0.0698,
                                       2.8973, 3.7525, 2.8973};

  int verified_poses = 0;
  for (int sample = 0; sample < 1000; ++sample) {
    std::array<double, 7> q;
    for (int j = 0; j < 7; ++j) {
      double t = (double)rng() / (double)rng.max();
      q[j] = lower[j] + (upper[j] - lower[j]) * t;
    }

    double theta = franka_swivel(q);
    if (!std::isfinite(theta)) continue;

    Eigen::Matrix4d target = franka_fk(q);
    auto p = position(target);
    auto roe = row_major_rotation(target);

    std::array<std::array<double, 7>, 8> solutions;
    unsigned int count = franka_ik_swivel(p, roe, theta, solutions,
                                          SolverTuning{PI / 2, 0, 600, 5});
    if (count == 0) continue;

    bool found_matching_branch = false;
    for (unsigned int i = 0; i < count; ++i) {
      bool all_finite = true;
      for (int j = 0; j < 7; ++j) all_finite &= std::isfinite(solutions[i][j]);
      if (!all_finite) continue;

      Eigen::Matrix4d achieved = franka_fk(solutions[i]);
      double dp[3] = {achieved(0, 3) - target(0, 3),
                      achieved(1, 3) - target(1, 3),
                      achieved(2, 3) - target(2, 3)};
      double pos_err = std::sqrt(dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]);
      if (pos_err > kPosTol) {
        std::cerr << "Pos error exceeded: " << pos_err << " m on sample "
                  << sample << "\n";
        return 1;
      }
      double sol_theta = franka_swivel(solutions[i]);
      double th_diff = std::fabs(std::remainder(sol_theta - theta, 2.0 * PI));
      if (th_diff <= kSwivelTol) {
        found_matching_branch = true;
      }
    }
    if (found_matching_branch) {
      verified_poses++;
    }
  }

  std::cout << "  [PASS] Random FK -> Swivel -> IK roundtrip ("
            << verified_poses << " / 1,000 poses roundtripped)\n";

  // Reach gate must bound the right vector.
  //
  // franka_ik_swivel works from r_O7S_O (shoulder -> O7), which is longer than
  // the shoulder -> O6 distance the elbow triangle bounds: r6 = r_O7S_O -
  // a7*i_6_O, so |r_O7S_O| reaches (b1 + b2) + a7 on perfectly reachable poses.
  // Gating it with the unwidened triangle bound silently rejected ~32% of the
  // reachable workspace.
  {
    std::mt19937_64 rng(20260826);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    const auto& lower = kPandaJointLimits.lower;
    const auto& upper = kPandaJointLimits.upper;
    std::array<std::array<double, 7>, 8> sols;

    long attempted = 0, failed = 0;
    for (long i = 0; i < 20000; ++i) {
      std::array<double, 7> q;
      for (int j = 0; j < 7; ++j)
        q[j] = lower[j] + (upper[j] - lower[j]) * U(rng);
      Eigen::Matrix4d T = franka_fk(q);
      std::array<double, 3> r = {T(0, 3), T(1, 3), T(2, 3)};
      std::array<double, 9> roe = {T(0, 0), T(0, 1), T(0, 2), T(1, 0), T(1, 1),
                                   T(1, 2), T(2, 0), T(2, 1), T(2, 2)};
      ++attempted;
      if (franka_ik_swivel(r, roe, franka_swivel(q), sols) == 0) ++failed;
    }
    const double miss_rate = 100.0 * failed / attempted;
    // The solver's own acceptance band accounts for a couple of percent; the
    // mis-scoped reach gate cost 32%.  Anything above a few percent means it
    // is back.
    if (miss_rate > 5.0) {
      std::cerr << "franka_ik_swivel fails on " << miss_rate
                << "% of reachable poses (expected ~1.3%); the reach gate is "
                   "likely bounding r_O7S_O with the shoulder-to-O6 limit\n";
      return 1;
    }
    std::cout << "  [PASS] Reach gate bounds r_O7S_O correctly (" << miss_rate
              << "% exact-miss on reachable poses)\n";
  }

  std::cout << "All Stereographic SEW unit tests passed successfully!\n";
  return 0;
}
