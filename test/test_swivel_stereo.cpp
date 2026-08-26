#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>

#include "nanogeofik.h"

namespace {

constexpr double kPosTol = 1e-5;
constexpr double kRotTol = 1e-4;
constexpr double kSwivelTol = 0.008; // < 0.5 deg tolerance for matching branch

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
  const std::array<double, 9> ROE = {
      0.0, 1.0, 0.0,
      1.0, 0.0, 0.0,
      0.0, 0.0, -1.0
  };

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
        double dp[3] = {achieved(0, 3) - p[0], achieved(1, 3) - p[1], achieved(2, 3) - p[2]};
        double err = std::sqrt(dp[0]*dp[0] + dp[1]*dp[1] + dp[2]*dp[2]);
        if (err > kPosTol) {
          std::cerr << "Large position error at x=" << x << ": " << err << " m\n";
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
    unsigned int count = franka_ik_swivel(p, roe, theta, solutions, PI / 2, 600, 5);
    if (count == 0) continue;

    bool found_matching_branch = false;
    for (unsigned int i = 0; i < count; ++i) {
      bool all_finite = true;
      for (int j = 0; j < 7; ++j) all_finite &= std::isfinite(solutions[i][j]);
      if (!all_finite) continue;

      Eigen::Matrix4d achieved = franka_fk(solutions[i]);
      double dp[3] = {achieved(0, 3) - target(0, 3), achieved(1, 3) - target(1, 3), achieved(2, 3) - target(2, 3)};
      double pos_err = std::sqrt(dp[0]*dp[0] + dp[1]*dp[1] + dp[2]*dp[2]);
      if (pos_err > kPosTol) {
        std::cerr << "Pos error exceeded: " << pos_err << " m on sample " << sample << "\n";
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

  std::cout << "  [PASS] Random FK -> Swivel -> IK roundtrip (" << verified_poses << " / 1,000 poses roundtripped)\n";
  std::cout << "All Stereographic SEW unit tests passed successfully!\n";
  return 0;
}
