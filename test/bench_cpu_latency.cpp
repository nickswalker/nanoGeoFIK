// Build separately from nanogeofik.cpp without LTO. See doc/cpu_validation.md.
#include <algorithm>
#include <chrono>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "nanogeofik.h"

using Q = std::array<double, 7>;
using Rows = std::array<Q, 8>;
struct Pose {
  std::array<double, 3> r;
  std::array<double, 9> R;
  double lock;
};

int main(int argc, char** argv) {
  if (argc < 2 || argc > 3 || (argc == 3 && std::string(argv[2]) != "FR3")) {
    std::cerr << "usage: bench_cpu_latency q4|q5|q6|q7|swivel [FR3]\n";
    return 2;
  }
  const std::string names[] = {"q4", "q5", "q6", "q7", "swivel"};
  const auto method = std::find(names, names + 5, argv[1]) - names;
  if (method == 5) return 2;
  using Solver = decltype(&franka_ik_q4);
  const Solver solvers[] = {franka_ik_q4, franka_ik_q5, franka_ik_q6,
                            franka_ik_q7, franka_ik_swivel};
  const auto solve = solvers[method];
  SolverTuning tuning;
  if (argc == 3) tuning.limit_preset = LimitPreset::FR3;
  const auto& limits = argc == 3 ? kFr3JointLimits : kPandaJointLimits;
  std::mt19937_64 rng(1);
  std::uniform_real_distribution<double> unit(0, 1);
  std::vector<Pose> poses(32768);
  for (auto& p : poses) {
    Q q;
    for (int j = 0; j < 7; ++j)
      q[j] = limits.lower[j] + unit(rng) * (limits.upper[j] - limits.lower[j]);
    auto t = franka_fk(q);
    for (int j = 0; j < 3; ++j) {
      p.r[j] = t(j, 3);
      for (int k = 0; k < 3; ++k) p.R[3 * j + k] = t(j, k);
    }
    p.lock = method == 4 ? franka_swivel(q) : q[method + 3];
  }
  using Clock = std::chrono::steady_clock;
  Rows rows;
  std::vector<double> ns;
  ns.reserve(poses.size());
  unsigned long long total = 0;
  for (int pass = 0; pass < 2; ++pass) {
    for (auto& p : poses) {
      auto start = Clock::now();
      auto n = solve(p.r, p.R, p.lock, rows, tuning);
      auto end = Clock::now();
      total += n;
      if (pass)
        ns.push_back(
            std::chrono::duration<double, std::nano>(end - start).count());
    }
  }
  std::sort(ns.begin(), ns.end());
  std::cout << "solver,preset,p50_ns,p95_ns,p99_ns,rows_including_warmup\n"
            << names[method] << "," << (argc == 3 ? "FR3" : "Panda");
  for (int pct : {50, 95, 99})
    std::cout << "," << ns[(ns.size() - 1) * pct / 100];
  std::cout << "," << total << "\n";
}
