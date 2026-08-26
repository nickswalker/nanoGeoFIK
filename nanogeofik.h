// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025 Pablo Lopez-Custodio, 2026 Nick Walker

#pragma once

#include <Eigen/Dense>
#include <array>
#include <vector>

constexpr double PI = 3.14159265358979323846;

enum class Frame : uint8_t {
  EndEffector = 0,  // Hand TCP / panda_hand_tcp (formerly '''E''')
  Flange,  // Link 8 / Flange / panda_link8 (formerly '''F''' / '''8''')
  Link7,   // Link 7 / panda_link7
  Link6,   // Link 6 / panda_link6
  Link5,   // Link 5 / panda_link5
  Link4,   // Link 4 / panda_link4
  Link3,   // Link 3 / panda_link3
  Link2,   // Link 2 / panda_link2
  Link1,   // Link 1 / panda_link1

  // Aliases
  EE = EndEffector,
  TCP = EndEffector,
};

// ============================================================================
// Joint-only Inverse Kinematics Solvers
// ============================================================================

/**
 * @brief IK with q4 as free variable.
 * @param r         position of frame E with respect to frame O.
 * @param ROE       rotation matrix of frame E with respect to frame O
 * (row-first format).
 * @param q4        joint angle of joint 4 (radians).
 * @param qsols     std::array to store 8 solutions.
 * @param q1_sing   [optional] emergency value of q1 in case of shoulder
 * singularity (type-1).
 * @param q7_sing   [optional] emergency value of q7 in case of type-2
 * singularity.
 * @return          number of solutions found.
 */
unsigned int franka_ik_q4(const std::array<double, 3>& r,
                          const std::array<double, 9>& ROE, const double q4,
                          std::array<std::array<double, 7>, 8>& qsols,
                          const double q1_sing = PI / 2,
                          const double q7_sing = 0);

/**
 * @brief IK with q5 as free variable (closed-form).
 * @param r         position of frame E with respect to frame O.
 * @param ROE       rotation matrix of frame E with respect to frame O
 * (row-first format).
 * @param q5        joint angle of joint 5 (radians).
 * @param qsols     std::array to store 8 solutions.
 * @param q1_sing   [optional] emergency value of q1 in case of shoulder
 * singularity (type-1).
 * @param q7_sing   [optional] emergency value of q7 in case of type-2
 * singularity.
 * @return          number of solutions found.
 */
unsigned int franka_ik_q5(const std::array<double, 3>& r,
                          const std::array<double, 9>& ROE, const double q5,
                          std::array<std::array<double, 7>, 8>& qsols,
                          const double q1_sing = PI / 2,
                          const double q7_sing = 0);

/**
 * @brief IK with q6 as free variable.
 * @param r         position of frame E with respect to frame O.
 * @param ROE       rotation matrix of frame E with respect to frame O
 * (row-first format).
 * @param q6        joint angle of joint 6 (radians).
 * @param qsols     std::array to store 8 solutions.
 * @param q1_sing   [optional] emergency value of q1 in case of shoulder
 * singularity (type-1).
 * @param q7_sing   [optional] emergency value of q7 in case of type-2
 * singularity.
 * @return          number of solutions found.
 */
unsigned int franka_ik_q6(const std::array<double, 3>& r,
                          const std::array<double, 9>& ROE, const double q6,
                          std::array<std::array<double, 7>, 8>& qsols,
                          const double q1_sing = PI / 2,
                          const double q7_sing = 0);

/**
 * @brief IK with q7 as free variable.
 * @param r         position of frame E with respect to frame O.
 * @param ROE       rotation matrix of frame E with respect to frame O
 * (row-first format).
 * @param q7        joint angle of joint 7 (radians).
 * @param qsols     std::array to store 8 solutions.
 * @param q1_sing   [optional] emergency value of q1 in case of shoulder
 * singularity (type-1).
 * @return          number of solutions found.
 */
unsigned int franka_ik_q7(const std::array<double, 3>& r,
                          const std::array<double, 9>& ROE, const double q7,
                          std::array<std::array<double, 7>, 8>& qsols,
                          const double q1_sing = PI / 2);

/**
 * @brief IK with swivel angle as free variable (Stereographic SEW parameterization,
 * Elias & Wen 2024).
 * @param r         position of frame E with respect to frame O.
 * @param ROE       rotation matrix of frame E with respect to frame O
 * (row-first format).
 * @param theta     swivel angle in radians.
 * @param qsols     std::array to store 8 solutions.
 * @param q1_sing   [optional] emergency value of q1 in case of shoulder
 * singularity (type-1).
 * @param n_points  [optional] number of coarse sweep points for q7.
 * @param n_fine_search [optional] number of fine refinement steps.
 * @return          number of solutions found.
 */
unsigned int franka_ik_swivel(const std::array<double, 3>& r,
                              const std::array<double, 9>& ROE,
                              const double theta,
                              std::array<std::array<double, 7>, 8>& qsols,
                              const double q1_sing = PI / 2,
                              const unsigned int n_points = 500,
                              const unsigned int n_fine_search = 3);

// ============================================================================
// Joint + Jacobian Inverse Kinematics Solvers
// ============================================================================

/**
 * @brief IK with q4 as free variable, computing Jacobians and joint angles.
 */
unsigned int franka_J_ik_q4(
    const std::array<double, 3>& r, const std::array<double, 9>& ROE,
    const double q4, std::array<std::array<std::array<double, 6>, 7>, 8>& Jsols,
    std::array<std::array<double, 7>, 8>& qsols,
    const bool joint_angles = false,
    const Frame Jacobian_ee = Frame::EndEffector, const double q1_sing = PI / 2,
    const double q7_sing = 0);

/**
 * @brief IK with q5 as free variable (closed-form), computing Jacobians and
 * joint angles.
 */
unsigned int franka_J_ik_q5(
    const std::array<double, 3>& r, const std::array<double, 9>& ROE,
    const double q5, std::array<std::array<std::array<double, 6>, 7>, 8>& Jsols,
    std::array<std::array<double, 7>, 8>& qsols,
    const bool joint_angles = false,
    const Frame Jacobian_ee = Frame::EndEffector, const double q1_sing = PI / 2,
    const double q7_sing = 0);

/**
 * @brief IK with q6 as free variable, computing Jacobians and joint angles.
 */
unsigned int franka_J_ik_q6(
    const std::array<double, 3>& r, const std::array<double, 9>& ROE,
    const double q6, std::array<std::array<std::array<double, 6>, 7>, 8>& Jsols,
    std::array<std::array<double, 7>, 8>& qsols,
    const bool joint_angles = false,
    const Frame Jacobian_ee = Frame::EndEffector, const double q1_sing = PI / 2,
    const double q7_sing = 0);

/**
 * @brief IK with q7 as free variable, computing Jacobians and joint angles.
 */
unsigned int franka_J_ik_q7(
    const std::array<double, 3>& r, const std::array<double, 9>& ROE,
    const double q7, std::array<std::array<std::array<double, 6>, 7>, 8>& Jsols,
    std::array<std::array<double, 7>, 8>& qsols,
    const bool joint_angles = false,
    const Frame Jacobian_ee = Frame::EndEffector,
    const double q1_sing = PI / 2);

/**
 * @brief IK with swivel angle as free variable, computing Jacobians and joint
 * angles.
 */
unsigned int franka_J_ik_swivel(
    const std::array<double, 3>& r, const std::array<double, 9>& ROE,
    const double theta,
    std::array<std::array<std::array<double, 6>, 7>, 8>& Jsols,
    std::array<std::array<double, 7>, 8>& qsols,
    const bool joint_angles = false,
    const Frame Jacobian_ee = Frame::EndEffector, const double q1_sing = PI / 2,
    const unsigned int n_points = 600, const unsigned int n_fine_search = 3);

// ============================================================================
// Kinematics and Jacobian Utilities
// ============================================================================

/**
 * @brief Forward kinematics.
 * @param q         joint angles.
 * @param ee        end-effector frame (defaults to Frame::EndEffector).
 * @return          transformation matrix of ee frame with respect to frame O.
 */
Eigen::Matrix4d franka_fk(const std::array<double, 7>& q,
                          const Frame ee = Frame::EndEffector);

/**
 * @brief Computes the Jacobian given the joint angles.
 * @param q         joint angles.
 * @param ee        [optional] end-effector frame (defaults to
 * Frame::EndEffector).
 * @return          transpose of J.
 */
std::array<std::array<double, 6>, 7> J_from_q(
    const std::array<double, 7>& q, const Frame ee = Frame::EndEffector);

/**
 * @brief Computes the joint angles given a Jacobian and the rotation matrix of
 * the ee frame.
 * @param J         transpose of J.
 * @param R         the rotation matrix of ee frame with respect to frame O.
 * @param ee        [optional] end-effector frame (Frame::EndEffector or
 * Frame::Flange).
 * @return          joint angles q.
 */
std::array<double, 7> J_to_q(const std::array<std::array<double, 6>, 7>& J,
                             const std::array<std::array<double, 3>, 3>& R,
                             const Frame ee = Frame::EndEffector);

/**
 * @brief Calculates the swivel angle given the joint angles q.
 * @param q         joint angles.
 * @return          swivel angle theta.
 */
double franka_swivel(const std::array<double, 7>& q);

// ============================================================================
// Configuration
// ============================================================================

/**
 * @brief Configures per-thread joint limits for subsequent IK solves.
 */
void nanogeofik_set_joint_limits(const std::array<double, 7>& lower,
                                 const std::array<double, 7>& upper);

