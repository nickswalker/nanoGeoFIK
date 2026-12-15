# nanoGeoFIK API Reference

## Base and End-Effector Frames

GeoFIK uses frame $E$ as the Tool Center Point (TCP) / end-effector frame, and frame $O$ as the robot base frame, as shown in the picture below. In [franka_ros](https://frankaemika.github.io/docs/franka_ros.html), $E$ and $O$ correspond to `panda_hand_tcp` and `panda_link0`, respectively.

![frames of the franka arm](frames.png)

Some applications, especially when the gripper is removed, may use the flange frame 8 (`panda_link8`, also referred to as $F$) as the target frame. The transformation between this frame and frame $E$ is shown in the figure above and can be represented by the transformation matrix ${}^8_E \mathbf{T}$:

```
T8E = [[ 0.70710678  0.70710678  0.          0.        ]
       [-0.70710678  0.70710678  0.          0.        ]
       [ 0.          0.          1.          0.1034    ]
       [ 0.          0.          0.          1.       ]]
```

Therefore, when working with frame 8, given a desired pose ${}^O_8 \mathbf{T}$, the solver must be called with ${}^O_E \mathbf{T} = {}^O_8 \mathbf{T} \cdot {}^8_E \mathbf{T}$.

### Coordinate Frame Enum

Target frames are strongly typed using the `Frame` enumeration:

```cpp
enum class Frame : uint8_t {
  EndEffector = 0,  // Hand TCP / panda_hand_tcp (formerly 'E')
  Flange,           // Link 8 / Flange / panda_link8 (formerly 'F' / '8')
  Link7,            // Link 7 / panda_link7
  Link6,            // Link 6 / panda_link6
  Link5,            // Link 5 / panda_link5
  Link4,            // Link 4 / panda_link4
  Link3,            // Link 3 / panda_link3
  Link2,            // Link 2 / panda_link2
  Link1,            // Link 1 / panda_link1

  // Aliases
  EE = EndEffector,
  TCP = EndEffector,
};
```

### Functions Provided

| Function | Outputs | Redundancy Parameter | Description |
| :--- | :--- | :--- | :--- |
| [`franka_ik_q4`](#franka_ik_q4) | Joint angles | $q_4$ joint angle | Analytical IK locking joint 4 |
| [`franka_ik_q5`](#franka_ik_q5) | Joint angles | $q_5$ joint angle | Closed-form analytical IK locking joint 5 |
| [`franka_ik_q6`](#franka_ik_q6) | Joint angles | $q_6$ joint angle | Analytical IK locking joint 6 |
| [`franka_ik_q7`](#franka_ik_q7) | Joint angles | $q_7$ joint angle | Analytical IK locking joint 7 |
| [`franka_ik_q7_batch`](#franka_ik_q7_batch) | Joint angles | $q_7$ per pose | `franka_ik_q7` for many poses, SIMD across solves |
| [`franka_ik_q7_sweep`](#franka_ik_q7_sweep) | Joint angles | Many $q_7$ | `franka_ik_q7` for one pose at many $q_7$ (self-motion sweep) |
| [`franka_ik_swivel`](#franka_ik_swivel) | Joint angles | Swivel angle $\theta$ | Numerical IK with SIMD sweep over $q_7$ |
| [`franka_ik_swivel_nearest`](#franka_ik_swivel_nearest) | Joint angles | Swivel angle $\theta$, seed $q$ | The 4 arms at $\theta$ nearest a seed configuration |
| [`franka_plan_swivel`](#franka_plan_swivel) | `SwivelPlan` | — | One pose's $q_7$ sweep, to solve it at many swivel angles |
| [`franka_J_ik_q4`](#franka_j_ik_q4) | Joint angles + Jacobians | $q_4$ joint angle | Analytical IK + Jacobians locking joint 4 |
| [`franka_J_ik_q5`](#franka_j_ik_q5) | Joint angles + Jacobians | $q_5$ joint angle | Closed-form IK + Jacobians locking joint 5 |
| [`franka_J_ik_q6`](#franka_j_ik_q6) | Joint angles + Jacobians | $q_6$ joint angle | Analytical IK + Jacobians locking joint 6 |
| [`franka_J_ik_q7`](#franka_j_ik_q7) | Joint angles + Jacobians | $q_7$ joint angle | Analytical IK + Jacobians locking joint 7 |
| [`franka_J_ik_swivel`](#franka_j_ik_swivel) | Joint angles + Jacobians | Swivel angle $\theta$ | Numerical IK + Jacobians with SIMD sweep |
| [`franka_fk`](#franka_fk) | Transformation Matrix ($4 \times 4$) | Joint angles $q$ | Forward kinematics for any link frame |
| [`J_from_q`](#j_from_q) | Jacobian Transpose ($J^T \in \mathbb{R}^{7 \times 6}$) | Joint angles $q$ | Fast Jacobian computation via screw axes |
| [`J_to_q`](#j_to_q) | Joint angles | Jacobian + $R$ | Joint angles from Jacobian ($J^T$) and orientation |
| [`franka_swivel`](#franka_swivel) | Swivel angle $\theta$ | Joint angles $q$ | Computes swivel angle $\theta$ from joint angles |

#### Functions That Only Calculate Joint Angles

The joint-only solvers write candidate solutions to `qsols` and return the number of rows to inspect. Most overloads hold eight rows. The swivel solver also accepts a 16-row array. Batch and sweep calls store a separate count for each input in `counts`.

**Check all seven joint angles before using a row.** The count includes candidates that violate joint limits. With limit checking enabled, each out-of-range angle is set to `NAN`. Unused rows contain seven `NAN` entries.

Invalid inputs produce a count of zero and fill the solution arrays with `NAN`. The solvers reject non-finite pose entries or redundancy parameters, rotation matrices with a non-positive determinant, and redundancy parameters or custom joint bounds whose magnitude exceeds $10^9$ rad.

If your custom limits allow elbow-down configurations with $q_4 > 0$, or you disable limits and need those configurations, use `franka_ik_q4`. The other solvers only consider elbow-down configurations with $q_4 < 0$.

`ROE` should be orthonormal. The q5 and q6 solvers (and `franka_J_ik_q5` / `franka_J_ik_q6`) are especially sensitive, so they re-orthonormalize internally when needed. 

---

<a id="franka_ik_q4"></a>
#### `franka_ik_q4`

```cpp
unsigned int franka_ik_q4(const std::array<double, 3>& r,
                          const std::array<double, 9>& ROE,
                          const double q4,
                          std::array<std::array<double, 7>, 8>& qsols,
                          const SolverTuning& tuning = {});
```
Solves the IK with $q_4$ as the free redundancy parameter, generating candidate joint angle solutions.
* `r` position vector of frame $E$ in base frame $O$ ($[x, y, z]^T$).
* `ROE` rotation matrix of frame $E$ with respect to base frame $O$ (row-major order).
* `q4` joint angle of joint 4 (radians).
* `qsols` array to store up to 8 solutions.
* `tuning` [optional] `SolverTuning`; singularity fallbacks and sweep resolution. See [Solver Tuning](#solver-tuning).

---

<a id="franka_ik_q5"></a>
#### `franka_ik_q5`

```cpp
unsigned int franka_ik_q5(const std::array<double, 3>& r,
                          const std::array<double, 9>& ROE,
                          const double q5,
                          std::array<std::array<double, 7>, 8>& qsols,
                          const SolverTuning& tuning = {});
```
Solves the IK with $q_5$ fixed. The solver reduces the problem to a quartic polynomial, so it can usually find candidate solutions without sweeping over another joint. See the [derivation in the source](../nanogeofik.cpp#L2030-L2086).

* `r` position vector of frame $E$ in base frame $O$ ($[x, y, z]^T$).
* `ROE` rotation matrix of frame $E$ with respect to base frame $O$ (row-major order).
* `q5` joint angle of joint 5 (radians).
* `qsols` array to store up to 8 solutions.
* `tuning` [optional] `SolverTuning`; singularity fallbacks and sweep resolution. See [Solver Tuning](#solver-tuning).

---

<a id="franka_ik_q6"></a>
#### `franka_ik_q6`

```cpp
unsigned int franka_ik_q6(const std::array<double, 3>& r,
                          const std::array<double, 9>& ROE,
                          const double q6,
                          std::array<std::array<double, 7>, 8>& qsols,
                          const SolverTuning& tuning = {});
```
Solves the IK with $q_6$ as the free redundancy parameter, generating candidate joint angle solutions.
* `r` position vector of frame $E$ in base frame $O$ ($[x, y, z]^T$).
* `ROE` rotation matrix of frame $E$ with respect to base frame $O$ (row-major order).
* `q6` joint angle of joint 6 (radians).
* `qsols` array to store up to 8 solutions.
* `tuning` [optional] `SolverTuning`; singularity fallbacks and sweep resolution. See [Solver Tuning](#solver-tuning).

---

<a id="franka_ik_q7"></a>
#### `franka_ik_q7`

```cpp
unsigned int franka_ik_q7(const std::array<double, 3>& r,
                          const std::array<double, 9>& ROE,
                          const double q7,
                          std::array<std::array<double, 7>, 8>& qsols,
                          const SolverTuning& tuning = {});
```
Solves the IK with $q_7$ as the free redundancy parameter, generating candidate joint angle solutions.
* At a straight elbow ($q_4 \approx -0.46$, within about $3 \times 10^{-7}$ rad) the two elbow assemblies are one arm, and only elbow-up is returned, on every instruction set.
* At $q_5 = \pm\pi/2$ the two joint-5 cone branches meet, and their rows can agree to about $10^{-8}$ rad: the same arm twice.
* `r` position vector of frame $E$ in base frame $O$ ($[x, y, z]^T$).
* `ROE` rotation matrix of frame $E$ with respect to base frame $O$ (row-major order).
* `q7` joint angle of joint 7 (radians). 
* `qsols` array to store up to 8 solutions.
* `tuning` [optional] `SolverTuning`; singularity fallbacks and sweep resolution. See [Solver Tuning](#solver-tuning).

---

<a id="franka_ik_q7_batch"></a>
#### `franka_ik_q7_batch`

```cpp
void franka_ik_q7_batch(std::size_t n, const std::array<double, 3>* r,
                        const std::array<double, 9>* ROE, const double* q7,
                        std::array<std::array<double, 7>, 8>* qsols,
                        unsigned int* counts, const SolverTuning& tuning = {});
```
Solves `n` independent IK problems with $q_7$ fixed for each input, using SIMD where available. For input `i`, `qsols[i]` and `counts[i]` give the same results as a call to [`franka_ik_q7`](#franka_ik_q7), up to floating-point rounding. Near a shoulder singularity, small rounding differences can have a larger effect on $q_1$ and $q_3$.

The table shows speedups over a loop of individual calls on one Threadripper 9960X core with GCC 15.

| Build | `franka_ik_q7_batch` | `franka_ik_q7_sweep` |
| :--- | :--- | :--- |
| default (AVX2 kernel) | 2.6x | 2.9x |
| `-march=native` (AVX-512 kernel) | 4.2x | 6.2x |

<a id="franka_ik_q7_sweep"></a>
#### `franka_ik_q7_sweep`

```cpp
void franka_ik_q7_sweep(const std::array<double, 3>& r,
                        const std::array<double, 9>& ROE, std::size_t n,
                        const double* q7,
                        std::array<std::array<double, 7>, 8>* qsols,
                        unsigned int* counts, const SolverTuning& tuning = {});
```
`franka_ik_q7_batch` with one pose for every sample: solves the pose at each of the `n` values `q7[i]`, e.g. to sample the self-motion. An invalid pose returns 0 rows for every sample.

---

<a id="franka_ik_swivel"></a>
#### `franka_ik_swivel`

```cpp
unsigned int franka_ik_swivel(const std::array<double, 3>& r,
                          const std::array<double, 9>& ROE,
                          const double theta,
                          std::array<std::array<double, 7>, 8>& qsols,
                          const SolverTuning& tuning = {});

// Up to eight arm configurations, each with its shoulder flip.
unsigned int franka_ik_swivel(const std::array<double, 3>& r,
                          const std::array<double, 9>& ROE,
                          const double theta,
                          std::array<std::array<double, 7>, 16>& qsols,
                          const SolverTuning& tuning = {});
```
Solves the IK for a specified swivel angle $\theta$ by numerically searching over the range of joint 7.

The solver returns each arm configuration and its shoulder flip in consecutive rows. Eight rows are enough for most poses. Use the 16-row overload to recover additional solutions, or [`franka_ik_swivel_nearest`](#franka_ik_swivel_nearest) to prioritize solutions near a known configuration.

The search can miss solutions when the elbow is nearly straight or $q_5$ is very close to $\pm\pi/2$.

* To solve one pose at many swivel angles, see [`franka_plan_swivel`](#franka_plan_swivel).
* `r` position vector of frame $E$ in base frame $O$ ($[x, y, z]^T$).
* `ROE` rotation matrix of frame $E$ with respect to base frame $O$ (row-major order).
* `theta` swivel angle in radians, parameterized via stereographic SEW (Elias & Wen, 2024[^2]).
* `qsols` array to store up to 8 (or 16) solutions.
* `tuning` [optional] `SolverTuning`; singularity fallbacks and sweep resolution. See [Solver Tuning](#solver-tuning).

---

<a id="franka_ik_swivel_nearest"></a>
#### `franka_ik_swivel_nearest`

```cpp
unsigned int franka_ik_swivel_nearest(
    const std::array<double, 3>& r, const std::array<double, 9>& ROE,
    const double theta, const std::array<double, 7>& q_seed,
    std::array<std::array<double, 7>, 8>& qsols,
    const SolverTuning& tuning = {});

unsigned int franka_ik_swivel_nearest(
    const SwivelPlan& plan, const double theta,
    const std::array<double, 7>& q_seed,
    std::array<std::array<double, 7>, 8>& qsols);
```
Use `q_seed` to favor solutions close to a known configuration, such as the robot's current joint angles. The solver searches as in the 16-row overload of [`franka_ik_swivel`](#franka_ik_swivel) and keeps up to four arm configurations.

* Each arm and its shoulder flip occupy two consecutive rows. The closer valid row determines the pair’s rank. Check both rows to find the nearer solution.
* Pairs are ordered by Euclidean distance in joint space, nearest first. Pairs with neither row inside the limits come last. With limit checking disabled, each angle difference is wrapped to $[-\pi, \pi]$ before computing the distance.
* A non-finite `q_seed` yields 0 solutions with all outputs `NAN`, as do the inputs [`franka_ik_swivel`](#franka_ik_swivel) rejects.
* The planned form solves from a [`SwivelPlan`](#franka_plan_swivel), with the plan's tuning.

---

<a id="franka_plan_swivel"></a>
#### `franka_plan_swivel`

```cpp
SwivelPlan franka_plan_swivel(const std::array<double, 3>& r,
                              const std::array<double, 9>& ROE,
                              const SolverTuning& tuning = {});

unsigned int franka_ik_swivel(const SwivelPlan& plan, const double theta,
                              std::array<std::array<double, 7>, 8>& qsols);

unsigned int franka_J_ik_swivel(
    const SwivelPlan& plan, const double theta,
    std::array<std::array<std::array<double, 6>, 7>, 8>& Jsols,
    std::array<std::array<double, 7>, 8>& qsols, const Output output,
    const Frame Jacobian_ee = Frame::EndEffector);

// And the 16-row forms of both, and franka_ik_swivel_nearest(plan, ...).
```
Create a `SwivelPlan` when you need to solve the same pose at several swivel angles. The plan saves the sweep over $q_7$ so each subsequent solve takes about a quarter of the time of a [direct call](#franka_ik_swivel). On the [benchmark machine](comparison.md), creating the plan takes 6.9 µs and each solve takes 2.5 µs, compared with 9.2 µs per direct call.

* Each solve uses the original tuning and produces the same rows, bit for bit, as the corresponding direct call. This also applies to the 16-row, Jacobian and nearest variants.
* Copies share the same immutable plan. Multiple threads can solve from it concurrently.
* A default-constructed plan, an invalid or unreachable pose, or invalid tuning yields zero solutions with all outputs set to `NAN`. The same applies if $\theta$ is non-finite or its magnitude exceeds $10^9$ rad.

---

#### Functions That Calculate Joint Angles and Jacobian Matrices

The following functions include the optional parameter `Jacobian_ee` which specifies the target frame for the Jacobian. Note that this can be different from the end-effector frame of the IK (which is always $E$). When working with `Frame::Flange` or `Frame::Link6`, this parameter allows the user to obtain the Jacobian expressed in the desired frame directly without manual post-transformation.

`Jsols[i]` holds the **Jacobian transpose** for solution `i`. Each $7 \times 6$ matrix stores the twist $[\boldsymbol{\omega}_j^T, \mathbf{v}_j^T]$ of joint $j+1$ in row $j$. The array holds eight matrices, or 16 for the larger swivel overload.

---

<a id="franka_J_ik_q4"></a>
#### `franka_J_ik_q4`

```cpp
unsigned int franka_J_ik_q4(
    const std::array<double, 3>& r, const std::array<double, 9>& ROE,
    const double q4,
    std::array<std::array<std::array<double, 6>, 7>, 8>& Jsols,
    std::array<std::array<double, 7>, 8>& qsols, const Output output,
    const Frame Jacobian_ee = Frame::EndEffector,
    const SolverTuning& tuning = {});
```
Solves the IK with $q_4$ as the free redundancy parameter, generating the Jacobians and (optionally) the joint angles of all solutions.
* `r` position vector of frame $E$ in base frame $O$ ($[x, y, z]^T$).
* `ROE` rotation matrix of frame $E$ with respect to base frame $O$ (row-major order).
* `q4` joint angle of joint 4 (radians).
* `Jsols` array to store up to 8 Jacobian transpose solutions ($J^T \in \mathbb{R}^{7 \times 6}$).
* `qsols` array to store up to 8 joint angle solutions.
* `output` `Output::JointsAndJacobian` to fill `qsols` as well as `Jsols`, `Output::JacobianOnly` to skip joint-angle recovery. Required.
* `Jacobian_ee` [optional] target frame for the Jacobian (`Frame::EndEffector`, `Frame::Flange`, or `Frame::Link6`; default: `Frame::EndEffector`). Any other frame returns 0 solutions. 
* `tuning` [optional] `SolverTuning`; singularity fallbacks and sweep resolution. See [Solver Tuning](#solver-tuning).

---

<a id="franka_J_ik_q5"></a>
#### `franka_J_ik_q5`

```cpp
unsigned int franka_J_ik_q5(
    const std::array<double, 3>& r, const std::array<double, 9>& ROE,
    const double q5,
    std::array<std::array<std::array<double, 6>, 7>, 8>& Jsols,
    std::array<std::array<double, 7>, 8>& qsols, const Output output,
    const Frame Jacobian_ee = Frame::EndEffector,
    const SolverTuning& tuning = {});
```
Computes the Jacobians and optionally the joint angles for the same solutions as [`franka_ik_q5`](#franka_ik_q5).
* `r` position vector of frame $E$ in base frame $O$ ($[x, y, z]^T$).
* `ROE` rotation matrix of frame $E$ with respect to base frame $O$ (row-major order).
* `q5` joint angle of joint 5 (radians).
* `Jsols` array to store up to 8 Jacobian transpose solutions ($J^T \in \mathbb{R}^{7 \times 6}$).
* `qsols` array to store up to 8 joint angle solutions.
* `output` `Output::JointsAndJacobian` to fill `qsols` as well as `Jsols`, `Output::JacobianOnly` to skip joint-angle recovery. Required.
* `Jacobian_ee` [optional] target frame for the Jacobian (`Frame::EndEffector`, `Frame::Flange`, or `Frame::Link6`; default: `Frame::EndEffector`). Any other frame returns 0 solutions. 
* `tuning` [optional] `SolverTuning`; singularity fallbacks and sweep resolution. See [Solver Tuning](#solver-tuning).

---

<a id="franka_J_ik_q6"></a>
#### `franka_J_ik_q6`

```cpp
unsigned int franka_J_ik_q6(
    const std::array<double, 3>& r, const std::array<double, 9>& ROE,
    const double q6,
    std::array<std::array<std::array<double, 6>, 7>, 8>& Jsols,
    std::array<std::array<double, 7>, 8>& qsols, const Output output,
    const Frame Jacobian_ee = Frame::EndEffector,
    const SolverTuning& tuning = {});
```
Solves the IK with $q_6$ as the free redundancy parameter, generating the Jacobians and (optionally) the joint angles of all solutions.
* `r` position vector of frame $E$ in base frame $O$ ($[x, y, z]^T$).
* `ROE` rotation matrix of frame $E$ with respect to base frame $O$ (row-major order).
* `q6` joint angle of joint 6 (radians).
* `Jsols` array to store up to 8 Jacobian transpose solutions ($J^T \in \mathbb{R}^{7 \times 6}$).
* `qsols` array to store up to 8 joint angle solutions.
* `output` `Output::JointsAndJacobian` to fill `qsols` as well as `Jsols`, `Output::JacobianOnly` to skip joint-angle recovery. Required.
* `Jacobian_ee` [optional] target frame for the Jacobian (`Frame::EndEffector`, `Frame::Flange`, or `Frame::Link6`; default: `Frame::EndEffector`). Any other frame returns 0 solutions. 
* `tuning` [optional] `SolverTuning`; singularity fallbacks and sweep resolution. See [Solver Tuning](#solver-tuning).

---

<a id="franka_J_ik_q7"></a>
#### `franka_J_ik_q7`

```cpp
unsigned int franka_J_ik_q7(
    const std::array<double, 3>& r, const std::array<double, 9>& ROE,
    const double q7,
    std::array<std::array<std::array<double, 6>, 7>, 8>& Jsols,
    std::array<std::array<double, 7>, 8>& qsols, const Output output,
    const Frame Jacobian_ee = Frame::EndEffector,
    const SolverTuning& tuning = {});
```
Solves the IK with $q_7$ as the free redundancy parameter, generating the Jacobians and (optionally) the joint angles of all solutions.
* `r` position vector of frame $E$ in base frame $O$ ($[x, y, z]^T$).
* `ROE` rotation matrix of frame $E$ with respect to base frame $O$ (row-major order).
* `q7` joint angle of joint 7 (radians).
* `Jsols` array to store up to 8 Jacobian transpose solutions ($J^T \in \mathbb{R}^{7 \times 6}$).
* `qsols` array to store up to 8 joint angle solutions.
* `output` `Output::JointsAndJacobian` to fill `qsols` as well as `Jsols`, `Output::JacobianOnly` to skip joint-angle recovery. Required.
* `Jacobian_ee` [optional] target frame for the Jacobian (`Frame::EndEffector`, `Frame::Flange`, or `Frame::Link6`; default: `Frame::EndEffector`). Any other frame returns 0 solutions. 
* `tuning` [optional] `SolverTuning`; singularity fallbacks and sweep resolution. See [Solver Tuning](#solver-tuning).

---

<a id="franka_J_ik_swivel"></a>
#### `franka_J_ik_swivel`

```cpp
unsigned int franka_J_ik_swivel(
    const std::array<double, 3>& r, const std::array<double, 9>& ROE,
    const double theta,
    std::array<std::array<std::array<double, 6>, 7>, 8>& Jsols,
    std::array<std::array<double, 7>, 8>& qsols, const Output output,
    const Frame Jacobian_ee = Frame::EndEffector,
    const SolverTuning& tuning = {});

// Up to eight arm configurations, each with its shoulder flip.
unsigned int franka_J_ik_swivel(
    const std::array<double, 3>& r, const std::array<double, 9>& ROE,
    const double theta,
    std::array<std::array<std::array<double, 6>, 7>, 16>& Jsols,
    std::array<std::array<double, 7>, 16>& qsols, const Output output,
    const Frame Jacobian_ee = Frame::EndEffector,
    const SolverTuning& tuning = {});
```
Computes the Jacobians and optionally the joint angles for the same solutions as the corresponding 8-row or 16-row overload of [`franka_ik_swivel`](#franka_ik_swivel).
* `r` position vector of frame $E$ in base frame $O$ ($[x, y, z]^T$).
* `ROE` rotation matrix of frame $E$ with respect to base frame $O$ (row-major order).
* `theta` swivel angle in radians, parameterized via stereographic SEW (Elias & Wen, 2024[^2]).
* `Jsols` array to store up to 8 or 16 Jacobian transpose solutions ($J^T \in \mathbb{R}^{7 \times 6}$).
* `qsols` array to store up to 8 or 16 joint angle solutions.
* `output` `Output::JointsAndJacobian` to fill `qsols` as well as `Jsols`, `Output::JacobianOnly` to skip joint-angle recovery. Required.
* `Jacobian_ee` [optional] target frame for the Jacobian (`Frame::EndEffector`, `Frame::Flange`, or `Frame::Link6`; default: `Frame::EndEffector`). Any other frame returns 0 solutions. 
* `tuning` [optional] `SolverTuning`; singularity fallbacks and sweep resolution. See [Solver Tuning](#solver-tuning).

---

### Kinematics and Jacobian Utilities

---

<a id="franka_fk"></a>
#### `franka_fk`

```cpp
Eigen::Matrix4d franka_fk(const std::array<double, 7>& q,
                          const Frame ee = Frame::EndEffector);
```
Forward kinematics function. Returns the $4 \times 4$ homogeneous transformation matrix of the specified frame with respect to base frame $O$.
* `q` joint angles (radians).
* `ee` [optional] target frame (`Frame::EndEffector`, `Frame::Flange`, `Frame::Link7`, ..., `Frame::Link1`; default: `Frame::EndEffector`).

---

<a id="j_from_q"></a>
#### `J_from_q`

```cpp
std::array<std::array<double, 6>, 7> J_from_q(const std::array<double, 7>& q,
                                              const Frame ee = Frame::EndEffector);
```
Computes the Jacobian transpose given joint angles.
* `q` joint angles (radians).
* `ee` [optional] target frame (`Frame::EndEffector`, `Frame::Flange`, `Frame::Link7`, ..., `Frame::Link1`; default: `Frame::EndEffector`).
* **Returns**: Jacobian transpose $J^T \in \mathbb{R}^{7 \times 6}$.

---

<a id="j_to_q"></a>
#### `J_to_q`

```cpp
std::array<double, 7> J_to_q(const std::array<std::array<double, 6>, 7>& J,
                             const std::array<std::array<double, 3>, 3>& R,
                             const Frame ee = Frame::EndEffector);
```
Returns the joint angles given a Jacobian transpose matrix and orientation of the end-effector frame.
* `J` transpose of the Jacobian matrix ($J^T \in \mathbb{R}^{7 \times 6}$).
* `R` rotation matrix of the target frame with respect to base frame $O$ ($3 \times 3$).
* `ee` [optional] target frame (`Frame::EndEffector` or `Frame::Flange`; default: `Frame::EndEffector`).

---

<a id="franka_swivel"></a>
#### `franka_swivel`

```cpp
double franka_swivel(const std::array<double, 7>& q);
```
Computes the swivel angle, which describes the elbow's position around the shoulder-to-wrist axis. The stereographic SEW parameterization of Elias and Wen[^2] avoids the discontinuity that conventional SEW angles encounter when the wrist passes directly above the shoulder.

* `q` joint angles in radians ($[q_1, q_2, \dots, q_7]$).
* **Returns**: swivel angle $\theta \in [-\pi, \pi]$ in radians.
* Passing a valid row from [`franka_ik_swivel`](#franka_ik_swivel) or [`franka_J_ik_swivel`](#franka_j_ik_swivel) back into this function normally recovers the requested angle to numerical precision, modulo $2\pi$. Accuracy can decrease near singularities.
* A call takes about 65 ns on the [benchmark machine](comparison.md).

---

<a id="joint-limits"></a>
### Joint Limits and Limit Presets

All IK entry points enforce joint limits by default. If a geometrically valid
solution branch has an out-of-limits joint, that joint
is written as `NAN`. A branch that cannot be assembled (isn't geometrically plausible) is written as an
all-`NAN` row.

`SolverTuning::limit_preset` selects the built-in robot model:

```cpp
enum class LimitPreset : uint8_t {
  Panda = 0,
  FR3,
  Custom,
  None,
};
```

| Preset | Robot model | Behavior |
| :--- | :--- | :--- |
| `LimitPreset::Panda` | Franka Panda / FER | Built-in Panda limits with compile-time-optimized checks (default) |
| `LimitPreset::FR3` | Franka Research 3 | Built-in FR3 limits with compile-time-optimized checks |
| `LimitPreset::Custom` | User-defined | Uses the per-call `custom_limits` pointer; a null pointer falls back to Panda. Other presets ignore `custom_limits` |
| `LimitPreset::None` | Unconstrained output | Skips per-solution joint-limit normalization and rejection |

The built-in position limits are:

| Joint | Panda lower | Panda upper | FR3 lower | FR3 upper |
| :--- | ---: | ---: | ---: | ---: |
| $q_1$ | -2.8973 | 2.8973 | -2.7437 | 2.7437 |
| $q_2$ | -1.7628 | 1.7628 | -1.7837 | 1.7837 |
| $q_3$ | -2.8973 | 2.8973 | -2.9007 | 2.9007 |
| $q_4$ | -3.0718 | -0.0698 | -3.0421 | -0.1518 |
| $q_5$ | -2.8973 | 2.8973 | -2.8065 | 2.8065 |
| $q_6$ | -0.0175 | 3.7525 | 0.5445 | 4.5169 |
| $q_7$ | -2.8973 | 2.8973 | -3.0159 | 3.0159 |

Use `JointLimits` to supply custom lower and upper bounds (with automatic midpoints):

```cpp
const std::array<double, 7> lower = {/* q1 ... q7 */};
const std::array<double, 7> upper = {/* q1 ... q7 */};
const JointLimits custom_limits{lower, upper};

SolverTuning tuning;
tuning.limit_preset = LimitPreset::Custom;
tuning.custom_limits = &custom_limits;  // valid for the solver call
franka_ik_q7(r, ROE, q7, qsols, tuning);
```

`SolverTuning::check_joint_limits` disables out-of-limit `NAN` invalidation
when set to `false`. Use
`LimitPreset::None` to skip both normalization and limit rejection for raw
mathematical joint angles. Solvers that search over $q_7$ still require a
finite search interval.

---

<a id="solver-tuning"></a>
### Solver Tuning

Rarely-touched parameters are folded into one defaulted struct, shared by
every entry point.

```cpp
struct SolverTuning {
  double q1_sing = PI / 2;         // fallback q1 at a shoulder (type-1) singularity
  double q7_sing = 0.0;            // q7 to search from at a type-2 singularity
  unsigned int n_points = 500;     // swivel coarse sweep points
  unsigned int n_fine_search = 3;  // swivel refinement steps

  LimitPreset limit_preset = LimitPreset::Panda;
  const JointLimits* custom_limits = nullptr;
  bool check_joint_limits = true;
};

SolverTuning fr3_tuning;
fr3_tuning.limit_preset = LimitPreset::FR3;
franka_ik_q7(r, ROE, q7, qsols, fr3_tuning);

SolverTuning swivel_tuning;
swivel_tuning.n_points = 600;
swivel_tuning.n_fine_search = 5;
franka_ik_swivel(r, ROE, theta, qsols, swivel_tuning);
```

Each solver uses the subset that applies to it: `q1_sing` everywhere,
`q7_sing` for q4/q5/q6, `n_points`/`n_fine_search` for swivel, and the limit
settings for every solver.

Use `q1_sing` to choose $q_1$ at a shoulder singularity (type 1). When $|\sin q_2| \le 10^{-8}$, the pose determines only the sum $q_1 + q_3$. Pose and swivel errors can reach about $10^{-8}$ m or rad here.

Use `q7_sing` to indicate your preferred $q_7$ when joint 7's axis passes within $10^{-5}$ m of the shoulder (type 2). In this case, $q_4$, $q_5$ and $q_6$ vary very little as the arm moves while holding the pose. Most requested values are unreachable. For each arm that can reach the requested value, the q4, q5 and q6 solvers keep the locked joint fixed and choose the configuration nearest `q7_sing`.

The swivel solvers return 0 solutions unless `2 <= n_points <= 1000` and
`n_fine_search <= 100`.

---
### Jacobian Output Mode (`Output`)

```cpp
enum class Output : uint8_t {
  JacobianOnly = 0,       // Fill Jsols; leave qsols filled with NaN.
  JointsAndJacobian = 1,  // Fill both.
};
```

Required on every `franka_J_ik_*` call. Under `Output::JacobianOnly` the joint
angles come back NaN. Calls that only compute the jacobian are about 3x faster!

[^1]: Pablo C. Lopez-Custodio, Yuhe Gong, and Luis F. C. Figueredo, "GeoFIK: A Fast and Reliable Geometric Solver for the IK of the Franka Arm based on Screw Theory Enabling Multiple Redundancy Parameters", [arXiv:2503.03992](https://arxiv.org/abs/2503.03992) (2025).
[^2]: Alexander J. Elias and John T. Wen, "Redundancy parameterization and inverse kinematics of 7-DOF revolute manipulators", *Mechanism and Machine Theory*, 200:105658 (2024).
