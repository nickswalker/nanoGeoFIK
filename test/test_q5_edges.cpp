#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>

#include "geofik.h"

namespace {

constexpr double kJointTol = 1e-6;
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

void require(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << "\n";
    std::exit(EXIT_FAILURE);
  }
}

// Regression configurations that stress the root scanner: flat-triangle
// slivers, needle wells and shallow dips found during development.
const std::array<std::array<double, 7>, 5> kHardConfigurations = {{
    {0.884578, -0.626797, 1.1348, -0.449582, -0.596461, 1.0061, 0.862511},
    {-0.626797 + 0.9, -0.0381253, -2.20584, -0.423937, -1.25058, 0.852305,
     -1.84775},
    {-0.816069, 0.344306, 1.22638, -0.424347, 1.27576, 0.931931, 2.09172},
    {2.1694, 0.898589, -0.853399, -0.458029, -1.52712, 1.18444, 0.363277},
    {0.090938, 0.100763, -0.849464, -1.05158, -0.237254, 3.74222, 0.602924},
}};

}  // namespace

int main() {
  // 1. Hard regression configurations must recover their source arm.
  for (const auto& q : kHardConfigurations) {
    const Eigen::Matrix4d target = franka_fk(q, 'E');
    const std::array<double, 3> r = position(target);
    const std::array<double, 9> roe = row_major_rotation(target);
    std::array<std::array<double, 7>, 8> qsols;
    const unsigned int count = franka_ik_q5(r, roe, q[4], qsols);
    require(count > 0, "hard configuration returned no solutions");
    bool found = false;
    for (unsigned int i = 0; i < count && !found; ++i) {
      bool match = true;
      for (int j = 0; j < 7; ++j)
        if (!std::isfinite(qsols[i][j]) ||
            wrap_diff(qsols[i][j], q[j]) > kJointTol) {
          match = false;
          break;
        }
      found = match;
    }
    require(found, "hard configuration lost the source arm");
  }
  std::cout << "hard configurations: source arms recovered\n";

  // 2. Type-2 singularity (axis 7 through S): q5 stops being a free
  // variable; the solver must delegate to the q7 solver with the emergency
  // value instead of returning garbage. Pose from the paper, Sec. 8
  // (shoulder-on-S7 case).
  {
    const std::array<double, 9> roe = {0.0746454, -0.1964604,  0.9776662,
                                       0.281646,  -0.93633263, -0.2096583,
                                       0.9566105, 0.2910058,   -0.0145606};
    const std::array<double, 3> r = {0.89948341, -0.1928922, 0.31960372};
    const double q7_emergency = 0.35;
    std::array<std::array<double, 7>, 8> qsols;
    const unsigned int count =
        franka_ik_q5(r, roe, 0.0, qsols, PI / 2, q7_emergency);
    require(count > 0, "type-2 singularity delegation returned nothing");
    for (unsigned int i = 0; i < count; ++i) {
      bool finite = true;
      for (int j = 0; j < 7; ++j) finite &= std::isfinite(qsols[i][j]);
      if (!finite) continue;
      // Delegated solutions carry the emergency q7.
      require(wrap_diff(qsols[i][6], q7_emergency) < kJointTol,
              "type-2 delegation ignored the emergency q7");
      const Eigen::Matrix4d achieved = franka_fk(qsols[i], 'E');
      const double dp[3] = {achieved(0, 3) - r[0], achieved(1, 3) - r[1],
                            achieved(2, 3) - r[2]};
      const double pos_err =
          std::sqrt(dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]);
      require(pos_err < 1e-6, "type-2 delegation produced a wrong pose");
    }
    std::cout << "type-2 singularity: delegated to the q7 solver\n";
  }

  // 3. Unreachable pose: no delta assembles, so zero solutions must come
  // back with all-NaN rows.
  {
    const Eigen::Matrix4d target = franka_fk(kHardConfigurations[0], 'E');
    const std::array<double, 3> far_r = {target(0, 3) + 1.0, target(1, 3),
                                         target(2, 3) + 0.5};
    std::array<std::array<double, 7>, 8> qsols;
    const unsigned int count =
        franka_ik_q5(far_r, row_major_rotation(target), 0.3, qsols);
    require(count == 0, "unreachable pose returned solutions");
    for (const auto& sol : qsols)
      for (int j = 0; j < 7; ++j) require(std::isnan(sol[j]), "row not NaN");
    std::cout << "unreachable pose: zero solutions, rows NaN\n";
  }

  // 4. Scan-density argument validation mirrors franka_ik_swivel().
  {
    const auto& q = kHardConfigurations[0];
    const Eigen::Matrix4d target = franka_fk(q, 'E');
    const std::array<double, 3> r = position(target);
    const std::array<double, 9> roe = row_major_rotation(target);
    std::array<std::array<double, 7>, 8> qsols;
    require(franka_ik_q5(r, roe, q[4], qsols, PI / 2, 0, 1) == 0,
            "n_points=1 must be rejected");
    require(franka_ik_q5(r, roe, q[4], qsols, PI / 2, 0, 1001) == 0,
            "n_points above the cap must be rejected");
    std::cout << "scan density arguments validated\n";
  }

  // 5. Jacobian variant without joint angles: Jacobians only, consistent
  // with J_from_q at the same configuration.
  {
    std::mt19937_64 rng(777);
    std::uniform_real_distribution<double> U(-1.0, 1.0);
    for (int trial = 0; trial < 200; ++trial) {
      std::array<double, 7> q;
      for (int j = 0; j < 7; ++j) q[j] = U(rng) * 2.0;
      const Eigen::Matrix4d target = franka_fk(q, 'E');
      const std::array<double, 3> r = position(target);
      const std::array<double, 9> roe = row_major_rotation(target);
      std::array<std::array<std::array<double, 6>, 7>, 8> jsols;
      std::array<std::array<double, 7>, 8> qsols;
      const unsigned int count =
          franka_J_ik_q5(r, roe, q[4], jsols, qsols, false, 'E');
      unsigned int finite_jsols = 0;
      for (unsigned int i = 0; i < count; i += 2) {
        bool finite = std::isfinite(jsols[i][0][0]);
        require(finite == std::isfinite(jsols[i + 1][0][0]),
                "Jacobian pair half-filled");
        if (!finite) continue;
        ++finite_jsols;
        // The Jacobian belongs to some arm of this pose+q5 problem; its
        // top three axis rows must reproduce a pose-consistent chain.
        // Recover the joint angles from the Jacobian and check FK.
        const std::array<std::array<double, 3>, 3> ree = {
            {{roe[0], roe[1], roe[2]},
             {roe[3], roe[4], roe[5]},
             {roe[6], roe[7], roe[8]}}};
        const auto q_rec = J_to_q(jsols[i], ree);
        const Eigen::Matrix4d achieved = franka_fk(q_rec, 'E');
        const double dp[3] = {achieved(0, 3) - target(0, 3),
                              achieved(1, 3) - target(1, 3),
                              achieved(2, 3) - target(2, 3)};
        const double pos_err =
            std::sqrt(dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]);
        require(pos_err < 1e-6,
                "Jacobian-only variant produced an inconsistent Jacobian");
      }
      if (trial == 0)
        std::cout << "Jacobian-only variant exercised (" << finite_jsols
                  << " pairs on the first trial)\n";
    }
    std::cout << "Jacobian-only variant: consistent with forward kinematics\n";
  }

  std::cout << "all edge-case tests passed\n";
  return 0;
}
