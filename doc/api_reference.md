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

All IK functions return the number of solutions found as an `unsigned int` (from 0 to 8). Up to 8 solutions for joint angles are stored in an array `qsols` passed by reference by the caller (`std::array<std::array<double, 7>, 8>&`). 

Every solver returns 0 solutions, with all outputs `NAN`, for an input it cannot use: a non-finite position, rotation entry or redundancy parameter, a redundancy parameter beyond $10^9$ rad, custom joint limits (`LimitPreset::Custom`) beyond $10^9$ rad, or a rotation matrix with a non-positive determinant (a reflection).

The q5, q6, q7 and swivel solvers generate the elbow-down assembly only where it has $q_4 < 0$, the only side the Panda and FR3 joint limits allow; with custom limits or none, elbow-down arms with $q_4 > 0$ are returned only by `franka_ik_q4`.

If a branch solution does not exist / cannot be kinematically assembled, `NAN` (`std::numeric_limits<double>::quiet_NaN()`) is assigned to all 7 entries of that row. If a solution is geometrically valid but has individual joint angles outside the joint limits, `NAN` is assigned to those specific out-of-limit joint angles.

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
Solves the IK with $q_5$ as the free redundancy parameter in **closed form**. Locking $q_5$ couples the elbow-triangle angle with the wrist-cone angle, and the exact identities $\sin(q_5)=s_{6z}/\sin(\alpha_2)$ and $\cos(q_5)=-s_{6y}\cos(\gamma)$ (frame $C$ as defined in the paper[^1]) reduce the problem to a single scalar equation in the wrist-circle angle $\delta=\pi/4-q_7$.

Writing the equation in the rotated variable:

$$u=\delta-\psi,\qquad w=\cos u,\qquad \psi=\mathrm{atan2}(r_{O_7S}\cdot j_E,\; r_{O_7S}\cdot i_E),\qquad h=\lVert(r_{O_7S}\cdot i_E,\; r_{O_7S}\cdot j_E)\rVert$$

makes $l^2=A-Bw$ affine in $w$, and multiplying through by $2b_2 l$ clears the radical in $\sin(\alpha_2)$'s denominator:

$$2b_2 h\sin u \;=\; \sin(\beta_2)\,S_5\,(l^2-K) \;+\; \sigma\,\cos(\beta_2)\,S_5\sqrt{D},\qquad K=b_1^2-b_2^2,\quad D=4b_2^2l^2-(l^2-K)^2$$

with $\sigma=\pm1$ selecting the elbow assembly. Squaring twice removes both remaining radicals, leaving a single **quartic polynomial in $w$** whose root set contains every root for both elbow assemblies and both signs of $\sin u$ simultaneously. Its real roots in $[-1,1]$ are isolated and refined to machine precision, converted to candidate angles $u=\pm\arccos w$, validated against the exact residual, and assembled into the complete solution set.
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
Runs `franka_ik_q7(r[i], ROE[i], q7[i], qsols[i], tuning)` for `i < n` and stores each return value in `counts[i]`, several solves per SIMD instruction. Every sample gets the same row count, the same NaN entries and the same joints as `franka_ik_q7`, to round-off (about 1e-10 rad; near the shoulder singularity $q_1$ and $q_3$ individually carry round-off amplified by $1/|\sin q_2|$, as they do in `franka_ik_q7` itself).

The kernel is selected at run time: eight lanes on AVX-512, four on AVX2 with FMA, and a plain `franka_ik_q7` loop on other CPUs and non-x86 targets. GCC builds use the four-lane kernel on AVX-512 machines unless compiled with AVX-512 enabled (e.g. `-march=native`), because GCC does not keep the eight-lane kernel in registers otherwise. Single core, GCC 15, Threadripper 9960X, relative to calling `franka_ik_q7` in a loop:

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

// Every arm: up to 16 rows.
unsigned int franka_ik_swivel(const std::array<double, 3>& r,
                          const std::array<double, 9>& ROE,
                          const double theta,
                          std::array<std::array<double, 7>, 16>& qsols,
                          const SolverTuning& tuning = {});
```
Solves the IK with the swivel angle $\theta$ as the free redundancy parameter. No closed-form solution exists for arbitrary swivel angles, so the solver sweeps joint 7's range: `n_points` samples evaluated in 8-lane SIMD batches (with runtime dispatch for AVX2 and AVX-512), each giving the swivel of both elbow assemblies (elbow-up, and elbow-down where it exists) on both joint-5 cone branches. Samples close to the edge of the elbow triangle or of the joint-5 cone are refined `n_fine_search` steps either side. Each triangle and cone edge is located exactly and added to the samples, with points inside it spaced evenly in the square root of the distance to the edge (near an edge the swivel moves as that square root). Every change of sign of the swivel error between neighbouring samples, and every near-tangent approach, is then refined by regula falsi or parabolic search against the exact swivel of the assembled arm, to $10^{-13}$ rad. Arms at joint 7's stops and at the cone's edges, where the swivel can reach $\theta$ without crossing it, are checked directly.

* Every returned arm reproduces $\theta$ to within $10^{-10}$ rad (an arm that cannot get that close, because its swivel jumps across $\theta$ at a singular configuration, is dropped), and the pose to round-off. Near the edge of the joint-5 cone ($q_5 \approx \pm\pi/2$) or of the elbow triangle the swivel is computed only to about $10^{-13}$ rad over the distance to the edge, and the bound widens with it, to at most $10^{-8}$ rad.
* Up to 4 arms are returned, each with its shoulder flip in the next row. A pose can have up to 8 arms at one swivel; arms with at least one row inside the joint limits are kept first, then elbow-up before elbow-down, then by $q_7$. The kept arms are returned elbow-up first, then in order of $q_7$.
* The 16-row overload has room for 8 arms, and returns every arm found in the same order. More than 8 has not been seen; should a pose have them, the same preference picks which. To keep the 4 arms nearest a known configuration instead, see [`franka_ik_swivel_nearest`](#franka_ik_swivel_nearest).
* Near a straight elbow ($q_4 \approx -0.46$, shoulder, elbow and wrist nearly in line) [`franka_swivel`](#franka_swivel) jumps by $\pi$ where it reorients the arm plane, and changes steeply; roots beside the jump are bracketed modulo $\pi$. Within about $10^{-6}$ rad of $q_7$ from the triangle's edge the swivel is ill-conditioned: `franka_swivel` of a returned row can differ from $\theta$ by up to about $10^{-9}$ rad, and a configuration closer to the edge than about $10^{-7}$ rad may not be found.
* Across 40000 random Panda configurations the source configuration is among the returned rows in 99.9% of trials; every miss was a pose with more than 4 arms. For elbow-down ones ($-0.42 < q_4 < -0.07$), which more often have more than 4 arms, 99.5%. With 16 rows, all are found, also with $q_7$ at either stop.
* Near the cone's fold an arm can be missed: with $q_5$ within $10^{-4}$ of $\pm\pi/2$, about 1 in 1000; within $10^{-6}$, 1 in 100; within $10^{-8}$, half of them, as the arm is then closer to the cone's edge in $q_7$ than the swivel can resolve. Exactly at $q_5 = \pm\pi/2$, about 1 in 1000 again.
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
Solves as the 16-row [`franka_ik_swivel`](#franka_ik_swivel) does, then keeps the 4 arms with a row nearest `q_seed`, such as the robot's current joints: the arm a tracking or teleoperation loop continues from is never crowded out by others.

* Arms are returned nearest first, each followed by its shoulder flip. An arm's distance is that of its nearer row: Euclidean in joint space, with each difference wrapped to $[-\pi, \pi]$ when the tuning does not hold the joints to limits (`LimitPreset::None` or `check_joint_limits = false`). Arms with no row inside the limits come last.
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
Nearly all of a [`franka_ik_swivel`](#franka_ik_swivel) call is the sweep over $q_7$, which does not depend on $\theta$. `franka_plan_swivel` runs it once and keeps what it found; solving the plan at a swivel angle then costs only the root search, about a quarter of a direct call (2.5 µs against 9.2 µs on the [benchmark machine](comparison.md); planning costs 6.9 µs, a little less than one direct call). Use it to scan the self-motion of one pose, or to pick the best of many swivel angles.

* The rows are identical, bit for bit, to `franka_ik_swivel(r, ROE, theta, qsols, tuning)` (and likewise for the 16-row, Jacobian and nearest variants).
* The plan keeps `tuning` (limits, `q1_sing`, sweep resolution) for every solve from it.
* A `SwivelPlan` is an immutable, reference-counted handle: copies share one sweep, and threads may solve from one plan concurrently. A default-constructed plan, or one for an invalid, unreachable or reflected pose or an invalid tuning, yields 0 solutions with all outputs `NAN`; so do a non-finite $\theta$ or one beyond $10^9$ rad.

---

#### Functions That Calculate Joint Angles and Jacobian Matrices

The following functions include the optional parameter `Jacobian_ee` which specifies the target frame for the Jacobian. Note that this can be different from the end-effector frame of the IK (which is always $E$). When working with `Frame::Flange` or `Frame::Link6`, this parameter allows the user to obtain the Jacobian expressed in the desired frame directly without manual post-transformation.

`Jsols` is an array of up to 8 Jacobian solutions (`std::array<std::array<std::array<double, 6>, 7>, 8>&`). Each solution `Jsols[i]` is a $7 \times 6$ matrix representing the **Jacobian transpose** ($J^T \in \mathbb{R}^{7 \times 6}$), where row $j \in [0, 6]$ contains the 6-element screw axis / spatial twist $[\boldsymbol{\omega}_j^T, \mathbf{v}_j^T]$ of joint $j+1$.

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
Solves the IK with $q_5$ as the free redundancy parameter in closed form, generating the Jacobians and (optionally) the joint angles of all solutions. Same geometry and conventions as `franka_ik_q5`; Jacobians emerge from the screw axes at no extra cost.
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

// Every arm: up to 16 rows.
unsigned int franka_J_ik_swivel(
    const std::array<double, 3>& r, const std::array<double, 9>& ROE,
    const double theta,
    std::array<std::array<std::array<double, 6>, 7>, 16>& Jsols,
    std::array<std::array<double, 7>, 16>& qsols, const Output output,
    const Frame Jacobian_ee = Frame::EndEffector,
    const SolverTuning& tuning = {});
```
Solves the IK with the swivel angle as the free redundancy parameter, generating the Jacobians and (optionally) the joint angles of all solutions. Uses the same sweep and root search as `franka_ik_swivel`, and returns the same rows; the 16-row overload, those of the 16-row `franka_ik_swivel`.
* `r` position vector of frame $E$ in base frame $O$ ($[x, y, z]^T$).
* `ROE` rotation matrix of frame $E$ with respect to base frame $O$ (row-major order).
* `theta` swivel angle in radians, parameterized via stereographic SEW (Elias & Wen, 2024[^2]).
* `Jsols` array to store up to 8 Jacobian transpose solutions ($J^T \in \mathbb{R}^{7 \times 6}$).
* `qsols` array to store up to 8 joint angle solutions.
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
Calculates the swivel angle $\theta$ for a given joint configuration $q$ using the stereographic SEW (shoulder-elbow-wrist) parameterization (Elias & Wen, 2024[^2]).

The swivel angle $\theta \in [-\pi, \pi]$ defines the rotation of the elbow circle around the shoulder-to-wrist axis $\mathbf{u}_{O_7S}$. A reference normal $\mathbf{n}_1$ is constructed via conformal stereographic projection from the south pole $(-z)$, placing the single mathematical projection ray pointing vertically downward into the robot's base/table where it is physically unreachable. This eliminates the algorithmic singularities and $180^\circ$ phase flips that occur when crossing the vertical axis in conventional cylindrical SEW representations.

* `q` joint angles in radians ($[q_1, q_2, \dots, q_7]$).
* **Returns**: swivel angle $\theta \in [-\pi, \pi]$ in radians.
* Forms an exact roundtrip pair with [`franka_ik_swivel`](#franka_ik_swivel) and [`franka_J_ik_swivel`](#franka_j_ik_swivel): passing a valid solution `qsols[i]` back into `franka_swivel` reproduces the input $\theta$ to numerical precision.
* **Cost**: ~65 ns (one forward kinematics pass to extract elbow axis $\mathbf{s}_4$ and wrist position $\mathbf{r}_7$; see [benchmark setup](comparison.md)).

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

At a shoulder (type-1) singularity, $|\sin q_2| \le 10^{-8}$, only $q_1 + q_3$
is determined; every solver sets $q_1$ to `q1_sing`. Rows there reproduce the
pose to about $10^{-8}$ (m or rad), not to round-off, and the swivel solvers'
rows reproduce $\theta$ to about the same.

At a type-2 singularity (axis 7 passing within 1e-5 m of the shoulder),
$q_4$, $q_5$ and $q_6$ change by at most a few $10^{-4}$ rad along the
self-motion, so most values are out of reach and the q4/q5/q6 solvers return
0 solutions for them. A reachable value returns, for each arm that reaches it,
the configuration nearest `q7_sing` along the self-motion, holding the locked
joint exactly. Such a call costs about 25 µs.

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
