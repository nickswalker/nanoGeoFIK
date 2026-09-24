#include "nanogeofik.h"

#include <cmath>
#include <iostream>
#include <random>

// Independent homogeneous-transform reference, including the fixed tool.
static std::array<Eigen::Matrix4d, 9> reference(const std::array<double, 7>& q) {
  const double alpha[9] = {0, -PI/2, PI/2, PI/2, -PI/2, PI/2, PI/2, 0, 0};
  const Eigen::Vector3d offset[9] = {
      {0,0,0.333}, {0,0,0}, {0,-0.316,0}, {0.0825,0,0},
      {-0.0825,0.384,0}, {0,0,0}, {0.088,0,0}, {0,0,0.107}, {0,0,0.1034}};
  std::array<Eigen::Matrix4d, 9> frames;
  Eigen::Matrix4d t = Eigen::Matrix4d::Identity();
  for (int j = 0; j < 9; ++j) {
    Eigen::Matrix4d local = Eigen::Matrix4d::Identity();
    local.block<3,3>(0,0) =
        (Eigen::AngleAxisd(alpha[j], Eigen::Vector3d::UnitX()) *
         Eigen::AngleAxisd(j < 7 ? q[j] : (j == 8 ? -PI/4 : 0),
                           Eigen::Vector3d::UnitZ())).toRotationMatrix();
    local.block<3,1>(0,3) = offset[j];
    t = (t * local).eval();
    frames[j] = t;
  }
  return frames;
}

int main() {
  const Frame frames[] = {Frame::Link1, Frame::Link2, Frame::Link3, Frame::Link4,
                          Frame::Link5, Frame::Link6, Frame::Link7,
                          Frame::Flange, Frame::EndEffector};
  std::mt19937_64 rng(20260922);
  std::uniform_real_distribution<double> unit(0, 1);
  double max_fk = 0, max_swivel = 0;
  for (int sample = 0; sample < 20000; ++sample) {
    std::array<double, 7> q;
    const auto& limits = sample % 2 ? kPandaJointLimits : kFr3JointLimits;
    for (int j = 0; j < 7; ++j) {
      const double fraction = sample < 128 ? double((sample >> j) & 1) : unit(rng);
      q[j] = limits.lower[j] + fraction * (limits.upper[j] - limits.lower[j]);
    }
    const auto expected = reference(q);
    for (int j = 0; j < 9; ++j) {
      const double err = (franka_fk(q, frames[j]) - expected[j]).cwiseAbs().maxCoeff();
      if (!(err < 3e-14)) {
        std::cerr << "FK mismatch: sample " << sample << " frame " << j << '\n';
        return 1;
      }
      max_fk = std::max(max_fk, err);
    }
    const Eigen::Vector3d shoulder(0, 0, 0.333);
    const Eigen::Vector3d elbow = expected[3].block<3,1>(0,3) - shoulder;
    const Eigen::Vector3d wrist = expected[6].block<3,1>(0,3) - shoulder;
    const Eigen::Vector3d u = wrist.normalized();
    Eigen::Vector3d n1;
    if (1 + u.z() < 1e-6) n1 = Eigen::Vector3d::UnitX();
    else n1 = Eigen::Vector3d::UnitY() - u.y() / (1 + u.z()) *
                                             (u + Eigen::Vector3d::UnitZ());
    Eigen::Vector3d n2 = wrist.cross(elbow);
    if (n2.dot(expected[3].block<3,1>(0,2)) < 0) n2 = -n2;
    const double angle = std::atan2(n1.cross(n2).dot(u), n1.dot(n2));
    const double actual = franka_swivel(q);
    const double err = std::abs(std::remainder(actual - angle, 2 * PI));
    if (!(err < 1e-10)) {
      std::cerr << "Swivel mismatch: sample " << sample << " error " << err << '\n';
      return 1;
    }
    max_swivel = std::max(max_swivel, err);
    q[6] += 0.5;
    if (franka_swivel(q) != actual) {
      std::cerr << "Swivel depends on joint 7\n";
      return 1;
    }
  }
  std::cout << "20000 configurations: max FK error " << max_fk
            << ", max swivel error " << max_swivel << '\n';
}
