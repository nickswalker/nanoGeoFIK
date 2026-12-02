// Every solver must reject inputs it cannot use with 0 solutions and NaN
// outputs:
//  - a NaN or infinite position, rotation entry or redundancy parameter
//    (q4, q6 and q7 used to return 4-8 partially finite rows for a NaN r);
//  - a redundancy parameter beyond 1e9 rad (a NaN or 1e30 q5 reached an
//    out-of-range float-to-integer cast in the fast sincos);
//  - a reflection instead of a rotation (q5 and q6 re-orthonormalized it
//    into some rotation and returned rows 0.18 m off).

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>

#include "nanogeofik.h"

namespace {

using Q = std::array<double, 7>;
using Rows = std::array<Q, 8>;
using Js = std::array<std::array<std::array<double, 6>, 7>, 8>;

unsigned solve(int solver, const std::array<double, 3>& r,
               const std::array<double, 9>& R, double parameter, Rows& rows,
               Js& J) {
  const Output out = Output::JointsAndJacobian;
  switch (solver) {
    case 0: return franka_ik_q4(r, R, parameter, rows);
    case 1: return franka_ik_q5(r, R, parameter, rows);
    case 2: return franka_ik_q6(r, R, parameter, rows);
    case 3: return franka_ik_q7(r, R, parameter, rows);
    case 4: return franka_ik_swivel(r, R, parameter, rows);
    case 5: return franka_J_ik_q4(r, R, parameter, J, rows, out);
    case 6: return franka_J_ik_q5(r, R, parameter, J, rows, out);
    case 7: return franka_J_ik_q6(r, R, parameter, J, rows, out);
    case 8: return franka_J_ik_q7(r, R, parameter, J, rows, out);
    default: return franka_J_ik_swivel(r, R, parameter, J, rows, out);
  }
}

bool rows_all_nan(const Rows& rows) {
  for (const auto& row : rows)
    for (double v : row)
      if (!std::isnan(v)) return false;
  return true;
}

}  // namespace

int main() {
  const Q q = {0.1, -0.5, 0.2, -2.0, 0.3, 1.8, 0.4};
  const Eigen::Matrix4d T = franka_fk(q);
  const std::array<double, 3> r = {T(0, 3), T(1, 3), T(2, 3)};
  const std::array<double, 9> R = {T(0, 0), T(0, 1), T(0, 2),
                                   T(1, 0), T(1, 1), T(1, 2),
                                   T(2, 0), T(2, 1), T(2, 2)};
  const double parameters[5] = {q[3], q[4], q[5], q[6], franka_swivel(q)};
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  int failures = 0;

  for (int solver = 0; solver < 10; ++solver) {
    const double p = parameters[solver % 5];
    Rows rows;
    Js J;
    if (solve(solver, r, R, p, rows, J) == 0) {
      std::cerr << "solver " << solver << ": valid input rejected\n";
      ++failures;
    }
    struct Bad {
      const char* what;
      std::array<double, 3> r;
      std::array<double, 9> R;
      double p;
    };
    std::array<double, 3> r_nan = r;
    r_nan[0] = nan;
    std::array<double, 9> R_inf = R;
    R_inf[4] = inf;
    std::array<double, 9> reflected = R;
    for (int i = 0; i < 3; ++i) reflected[3 * i] = -reflected[3 * i];
    const Bad bad[] = {{"NaN position", r_nan, R, p},
                       {"infinite rotation entry", r, R_inf, p},
                       {"NaN parameter", r, R, nan},
                       {"1e30 parameter", r, R, 1e30},
                       {"reflection", r, reflected, p}};
    for (const Bad& b : bad) {
      const unsigned n = solve(solver, b.r, b.R, b.p, rows, J);
      if (n != 0 || !rows_all_nan(rows)) {
        std::cerr << "solver " << solver << ", " << b.what << ": " << n
                  << " rows\n";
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
