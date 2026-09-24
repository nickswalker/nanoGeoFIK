// Regression test: the q5 and q6 solvers (and their Jacobian variants)
// re-orthonormalize a rotation that is orthonormal only to ~1e-7, such as one
// rounded to float.  Fed as given, such a rotation made q5 lose ~2% of its
// solutions and the q6 closed form ~14% of them (near the parallel band).
//
//   g++ -std=c++17 -O3 -march=native -I. -I/usr/include/eigen3 test/test_rotation_repair.cpp nanogeofik.cpp -o test_rotation_repair
//
// Checks, over random poses whose rotation is rounded to float:
//   1. the solution count matches that of the exact pose (on >= 99.9%);
//   2. the result is exactly that for the rotation repaired by hand, the
//      same Gram-Schmidt from the approach axis k, i.e. the repair happens
//      and is the documented one.

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>

#include "nanogeofik.h"

namespace {

using Q7 = std::array<double, 7>;
using Rows = std::array<std::array<double, 7>, 8>;
using Jacobians = std::array<std::array<std::array<double, 6>, 7>, 8>;

bool same(const double a, const double b) {
  return (std::isnan(a) && std::isnan(b)) || a == b;
}

bool same_rows(const Rows& a, const Rows& b) {
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 7; ++j)
      if (!same(a[i][j], b[i][j])) return false;
  return true;
}

bool same_jacobians(const Jacobians& a, const Jacobians& b) {
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 7; ++j)
      for (int k = 0; k < 6; ++k)
        if (!same(a[i][j][k], b[i][j][k])) return false;
  return true;
}

// Gram-Schmidt from the approach axis, in the solver's operation order.
std::array<double, 9> repaired(const std::array<double, 9>& R) {
  const double k[3] = {R[2], R[5], R[8]};
  const double inverse_k = 1.0 / std::sqrt(k[0] * k[0] + k[1] * k[1] + k[2] * k[2]);
  const double ku[3] = {k[0] * inverse_k, k[1] * inverse_k, k[2] * inverse_k};
  const double along = R[0] * ku[0] + R[3] * ku[1] + R[6] * ku[2];
  double iu[3] = {R[0] - along * ku[0], R[3] - along * ku[1], R[6] - along * ku[2]};
  const double inverse_i =
      1.0 / std::sqrt(iu[0] * iu[0] + iu[1] * iu[1] + iu[2] * iu[2]);
  for (double& v : iu) v *= inverse_i;
  // k x i, in the same component order as Cross() in nanogeofik.cpp.
  const double ju[3] = {ku[1] * iu[2] - iu[1] * ku[2],
                        iu[0] * ku[2] - ku[0] * iu[2],
                        ku[0] * iu[1] - iu[0] * ku[1]};
  return {iu[0], ju[0], ku[0], iu[1], ju[1], ku[1], iu[2], ju[2], ku[2]};
}

}  // namespace

int main() {
  const Q7 lower = {-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175,
                    -2.8973};
  const Q7 upper = {2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973};
  std::mt19937_64 rng(20260924);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  // Every fourth pose puts q6 just above the parallel band, where the closed
  // form amplifies a rotation defect the most.
  const double q6_near_parallel[] = {1e-3, 3e-3, 1e-2};
  const int n = 20000;
  int count_changed[4] = {0, 0, 0, 0};
  int not_repaired[4] = {0, 0, 0, 0};
  const char* names[4] = {"franka_ik_q5", "franka_ik_q6", "franka_J_ik_q5",
                          "franka_J_ik_q6"};
  for (int i = 0; i < n; ++i) {
    Q7 q;
    for (int j = 0; j < 7; ++j) q[j] = lower[j] + (upper[j] - lower[j]) * U(rng);
    if (i % 4 == 0) q[5] = q6_near_parallel[(i / 4) % 3];
    const Eigen::Matrix4d T = franka_fk(q);
    std::array<double, 3> r;
    std::array<double, 9> exact, rounded;
    for (int a = 0; a < 3; ++a) {
      r[a] = T(a, 3);
      for (int b = 0; b < 3; ++b) {
        exact[3 * a + b] = T(a, b);
        rounded[3 * a + b] = double(float(T(a, b)));
      }
    }
    const std::array<double, 9> fixed = repaired(rounded);
    Rows a, b, c;
    Jacobians Ja, Jb;
    unsigned int na, nb, nc;

    na = franka_ik_q5(r, rounded, q[4], a);
    nb = franka_ik_q5(r, fixed, q[4], b);
    nc = franka_ik_q5(r, exact, q[4], c);
    count_changed[0] += na != nc;
    not_repaired[0] += !(na == nb && same_rows(a, b));

    na = franka_ik_q6(r, rounded, q[5], a);
    nb = franka_ik_q6(r, fixed, q[5], b);
    nc = franka_ik_q6(r, exact, q[5], c);
    count_changed[1] += na != nc;
    not_repaired[1] += !(na == nb && same_rows(a, b));

    na = franka_J_ik_q5(r, rounded, q[4], Ja, a, Output::JointsAndJacobian);
    nb = franka_J_ik_q5(r, fixed, q[4], Jb, b, Output::JointsAndJacobian);
    nc = franka_ik_q5(r, exact, q[4], c);
    count_changed[2] += na != nc;
    not_repaired[2] += !(na == nb && same_rows(a, b) && same_jacobians(Ja, Jb));

    na = franka_J_ik_q6(r, rounded, q[5], Ja, a, Output::JointsAndJacobian);
    nb = franka_J_ik_q6(r, fixed, q[5], Jb, b, Output::JointsAndJacobian);
    nc = franka_ik_q6(r, exact, q[5], c);
    count_changed[3] += na != nc;
    not_repaired[3] += !(na == nb && same_rows(a, b) && same_jacobians(Ja, Jb));
  }
  bool ok = true;
  for (int k = 0; k < 4; ++k) {
    std::cout << names[k] << ": count changed by rounding on " << count_changed[k]
              << " of " << n << " poses; differs from hand repair on "
              << not_repaired[k] << "\n";
    ok &= count_changed[k] <= n / 1000 && not_repaired[k] == 0;
  }
  if (!ok) {
    std::cerr << "FAIL\n";
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
