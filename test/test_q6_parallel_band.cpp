// Regression test: accuracy of franka_ik_q6 across the wrist-near-parallel
// band |sin(q6)| < ~1e-4, including both sides of the dispatch threshold.
//
// Below |sin(q6)| ~ SING_TOL the parallel branch solves exactly and runs
// first; just above it the closed form's cone step cancels two
// O(a7/sin(q6)) quantities down to O(sin(q6)) and loses digits fast. Both
// regimes must return solutions that reproduce the requested pose to far
// better than the 5 mm / 3 deg validity thresholds -- a previous revision
// routed the whole band through the closed form and came back with errors
// around 1e-6 m at |sin(q6)| ~ 1e-6.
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

// Best pose error over the finite returned branches; NAN when none.
double best_pose_error(const std::array<std::array<double, 7>, 8>& solutions,
                       const Eigen::Matrix4d& target) {
  double best = NAN;
  for (const auto& solution : solutions) {
    bool finite = true;
    for (double value : solution) finite = finite && std::isfinite(value);
    if (!finite) continue;
    const double error = (franka_fk(solution) - target).norm();
    if (!std::isfinite(best) || error < best) best = error;
  }
  return best;
}

void check_band(const char* label, const std::array<double, 7>& q,
                double tolerance) {
  const Eigen::Matrix4d target = franka_fk(q);
  std::array<std::array<double, 7>, 8> solutions;
  std::array<std::array<std::array<double, 6>, 7>, 8> jacobians;

  franka_ik_q6(position(target), rotation(target), q[5], solutions);
  const double error = best_pose_error(solutions, target);
  if (!std::isfinite(error) || error > tolerance) {
    std::cerr << label << ": q6=" << q[5] << " best solution misses by "
              << error << " (tolerance " << tolerance << ")\n";
    std::exit(EXIT_FAILURE);
  }

  franka_J_ik_q6(position(target), rotation(target), q[5], jacobians, solutions,
                 Output::JointsAndJacobian);
  const double jacobian_error = best_pose_error(solutions, target);
  if (!std::isfinite(jacobian_error) || jacobian_error > tolerance) {
    std::cerr << "franka_J_ik_q6 " << label << ": q6=" << q[5]
              << " best solution misses by " << jacobian_error << " (tolerance "
              << tolerance << ")\n";
    std::exit(EXIT_FAILURE);
  }
}

}  // namespace

int main() {
  // A generic configuration to hang the sweep on; only q6 varies. The arm
  // stays away from other singularities so the measured error is the
  // wrist-parallel conditioning alone.
  const std::array<double, 7> base = {
      -2.6138355900000002,  1.1030969640000001,   2.2876278889999998,
      -0.28773590690000001, -0.89980225880000002, 0.0,
      0.097571884540000003,
  };

  // Inside the band: the parallel branch must land machine precision.
  for (double offset : {6.7e-8, 1e-6, 3.64e-6, 6e-6, 9e-6}) {
    std::array<double, 7> q = base;
    q[5] = M_PI - offset;
    check_band("band below threshold", q, 1e-9);
    q[5] = offset;
    check_band("band below threshold", q, 1e-9);
  }

  // Just above the threshold the closed form is inherently conditioned by
  // 1/sin(q6); require it to stay within ~10x of the upstream GeoFIK
  // behaviour at the same offsets rather than degrade discontinuously.
  for (double offset : {1.52e-5, 3e-5, 6e-5, 1e-4}) {
    std::array<double, 7> q = base;
    q[5] = M_PI - offset;
    check_band("closed form above threshold", q, 5e-6 * (1e-5 / offset));
    q[5] = offset;
    check_band("closed form above threshold", q, 5e-6 * (1e-5 / offset));
  }
  return 0;
}
