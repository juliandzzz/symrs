# Multibody Mechanics

Use SymRS to find where a robot arm reaches, what joint efforts a prescribed motion needs, or how a mechanical constraint limits motion. `symrs.mechanics` builds exact symbolic equations and solves specific inverse-kinematics problems; it does not simulate motion or solve general inverse kinematics.

## Quick Start

Find the tip of a two-link planar arm with link lengths $1$ and $18/25$. Fix the shoulder at zero and vary only the elbow angle $q$. The home pose places both links along the positive $x$-axis.

```pycon
>>> from fractions import Fraction
>>> from symrs import E
>>> from symrs import mechanics as m
>>> shoulder = m.ScrewAxis.revolute((0, 0, 1), (0, 0, 0))
>>> elbow = m.ScrewAxis.revolute((0, 0, 1), (1, 0, 0))
>>> home = m.RigidTransform(m.Rotation.identity(), (Fraction(43, 25), 0, 0))
>>> arm = m.KinematicChain([shoulder, elbow], home)
>>> tip = arm.forward([0, "q"]).apply_point((0, 0, 0))
>>> assert [p.expand() for p in tip] == [E("1+18*cos(q)/25"), E("18*sin(q)/25"), E(0)]
```

$$
\mathbf p(q)=\left(1+\frac{18}{25}\cos q,\;\frac{18}{25}\sin q,\;0\right).
$$

![Two-link planar arm showing its pose, reachable annulus, and tip velocity ellipse](../assets/figures/mechanics.svg){ .domain-figure }

*The annulus shows where the tip can reach when both joints turn. The velocity ellipse shows how unit joint-speed vectors map to tip velocities at the pictured pose.*

## Core Workflows

### Derive equations from energy

For a unit-mass oscillator with unit stiffness, write the Lagrangian as kinetic energy minus potential energy. `euler_lagrange` returns residuals to set to zero; `to_hamiltonian` changes from velocity to canonical momentum and gives both the energy and the ordered phase-space rates.

```pycon
>>> from symrs import E
>>> from symrs import mechanics as m
>>> oscillator = m.LagrangianSystem("(dq**2-q**2)/2", [("q", "dq", "ddq")], "t")
>>> residual, = oscillator.euler_lagrange([0])
>>> phase = oscillator.to_hamiltonian(["p"])
>>> assert residual == E("ddq+q")
>>> assert phase.hamiltonian().expand() == E("(p**2+q**2)/2").expand()
>>> assert phase.equations() == [[E("p")], [E("-q")]]
```

$$
\ddot q+q=0,\qquad H(q,p)=\frac{p^2+q^2}{2},\qquad
\begin{pmatrix}\dot q\\\dot p\end{pmatrix}=\begin{pmatrix}p\\-q\end{pmatrix}.
$$

### Compute forces with Kane or Newton–Euler

Kane’s method projects body forces onto generalized speeds. Recursive Newton–Euler (RNE) takes prescribed motion and works back from the tip to compute the required joint forces or torques. Compare them on a mass of $2$ sliding along the $x$-axis with no gravity: use generalized speed $u$ in Kane’s equations and prescribed acceleration $a$ for RNE.

```pycon
>>> from symrs import E
>>> from symrs import mechanics as m
>>> inertia = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
>>> body = m.KaneBody(2, inertia, ("u", 0, 0), (0, 0, 0), (0, 0, 0), ("f", 0, 0))
>>> kane = m.kane_equations(["q"], ["u"], [("u", "du")], [body], "t")
>>> axis = m.ScrewAxis.prismatic((1, 0, 0))
>>> link = m.SerialLink(axis, m.RigidTransform.identity(), 2, (0, 0, 0), inertia)
>>> effort, = m.newton_euler_inverse_dynamics([link], [0], [0], ["a"], (0, 0, 0))
>>> assert kane.residuals == [E("f-2*du")] and effort == E("2*a")
```

$$
f-2\dot u=0,\qquad \tau_{\mathrm{required}}=2a.
$$

### Recover joint angles from a target pose

Ask a planar 2R arm with unit link lengths to reach $(1,1)$, choosing the positive or negative elbow branch. The planar 3R solver also takes the tool heading. A spherical wrist instead recovers Z–Y–Z angles from a rotation; here the target is a quarter turn about the $y$-axis.

```pycon
>>> from math import pi
>>> from symrs import mechanics as m
>>> positive = m.planar_2r_ik((1, 1), (1, 1), branch="positive")
>>> negative = m.planar_2r_ik((1, 1), (1, 1), branch="negative")
>>> pose = m.planar_3r_ik((2, 1, 0), (1, 1, 1))
>>> rotation = m.Rotation.from_matrix([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
>>> wrist = m.spherical_wrist_ik(rotation)
>>> def in_pi_units(angles):
...     return [round(angle.eval_f64({}) / pi, 6) for angle in angles]
>>> assert in_pi_units(positive) == [0, 0.5]
>>> assert in_pi_units(negative) == [0.5, -0.5]
>>> assert in_pi_units(pose) == [0, 0.5, -0.5]
>>> assert in_pi_units(wrist) == [0, 0.5, 0]
```

$$
\begin{aligned}
(q_1,q_2)_+&=\left(0,\frac{\pi}{2}\right),&
(q_1,q_2)_-&=\left(\frac{\pi}{2},-\frac{\pi}{2}\right),\\
(q_1,q_2,q_3)&=\left(0,\frac{\pi}{2},-\frac{\pi}{2}\right),&
(\alpha,\beta,\gamma)_{ZYZ}&=\left(0,\frac{\pi}{2},0\right).
\end{aligned}
$$

### Generate a tangent Jacobian

A unit quaternion stores four numbers but has three rotation directions. `linearize` returns the residuals followed by the row-major derivative of $f(g\exp(\delta),p)$ at $\delta=0$, with parameters fixed. At the identity, the quaternion vector part changes by $\delta/2$ to first order.

```pycon
>>> from symrs.mechanics import LieGroup
>>> kernel = LieGroup.UnitQuaternion.linearize(["w", "x", "y", "z", "p"], ["p*x+y"])
>>> kernel.evaluate([1, 0, 0, 0, 6])
[0.0, 3.0, 0.5, 0.0]
>>> source = kernel.emit_rust("quat")
```

`LieGroup.So3`, `LieGroup.Se3` and `LieGroup.UnitQuaternion` compile branchless [stage kernels](../compute/sparse_ad.md#differentiate-overlapping-stages) for C99 or Rust. `exp()` appends the right Jacobian to the group coordinates; `log()` appends its inverse to the principal logarithm. At a rotation of $\pi$, the derivative applies only on the selected branch.

Store rotations in row-major order. For SE(3), append the translation to the rotation and order the twist angular part first. Quaternions use $(w,x,y,z)$.

### Reduce a constrained system

A unit pendulum in Cartesian coordinates has a length constraint as well as two motion equations. Give Pantelides reduction the symbols for each position and its successive derivatives so it can differentiate the constraint and retain the conditions for consistent initial data.

```pycon
>>> from symrs import E
>>> from symrs import mechanics as m
>>> system = m.DaeSystem(
...     ["ddx+lambda*x", "ddy+lambda*y+g", "x**2+y**2-1"],
...     [["x", "dx", "ddx"], ["y", "dy", "ddy"], ["lambda"]],
... )
>>> pendulum = system.reduce()
>>> pendulum.structural_index, pendulum.reduced_index
(3, 1)
>>> assert pendulum.consistency_residuals(2) == [E("x**2+y**2-1"), E("2*x*dx+2*y*dy")]
>>> assert pendulum.residuals[2] == E("2*x*ddx+2*y*ddy+2*dx**2+2*dy**2")
```

$$
\underbrace{x^2+y^2=1,\qquad 2x\dot x+2y\dot y=0}_{\text{initial consistency}},\qquad
\underbrace{2x\ddot x+2y\ddot y+2\dot x^2+2\dot y^2=0}_{\text{reduced constraint}}.
$$

At $(x,y)=(0,1)$ the constraint determines $y$ locally from $x$. `reduce_at` selects independent states and compiles a nonlinear block solve. With $\dot x=3$, the reduced constraint gives $\ddot y=-9$.

```pycon
>>> point = {"x": 0.0, "y": 1.0, "dx": 3.0, "g": 1.0}
>>> chart = system.reduce_at(point)
>>> chart.state_derivatives
[('x', 'dx'), ('dx', 'ddx')]
>>> chart.solve(point)["ddy"]
-9.0
```

`solve` returns a new point with rates, algebraic variables and aliases restored. If the chosen chart loses rank, select another at a regular point. The [caraxis regression](../../crates/engineering/mechanics/src/dae/caraxis.rs) reduces the ten-variable index-3 system to index 1 with four independent states.

`pendulum.blt` gives the block lower triangular (BLT) plan for the reduced equations. To plan from dependencies alone, create an incidence graph: in the two-equation example below, each equation uses both variables. Tearing holds one variable aside, leaving one matched equation to evaluate and one residual to close the loop.

```pycon
>>> from symrs.mechanics import IncidenceGraph, blt_decompose
>>> graph = IncidenceGraph(2, 2, [(0, 0), (0, 1), (1, 0), (1, 1)])
>>> block, = blt_decompose(graph).blocks
>>> len(block.evaluation_order), len(block.tear_residuals)
(1, 1)
```

## API at a Glance

| `symrs.mechanics` entry point | Use it to… |
| --- | --- |
| `Rotation`, `RigidTransform`, `UnitQuaternion`, `ScrewAxis` | Describe orientations, poses, and joints. |
| `LieGroup` | Compile exponential, logarithm and residual kernels with tangent Jacobians. |
| `DaeSystem`, `IndexOneDae` | Select a local chart with `reduce_at(point)` and solve for rates and algebraic variables. |
| `KinematicChain` | Compute tool poses and space- or body-frame twist Jacobians. |
| `planar_2r_ik`, `planar_3r_ik`, `spherical_wrist_ik` | Recover joint angles for supported targets. |
| `LagrangianSystem`, `HamiltonianSystem` | Derive Euler–Lagrange residuals, extract manipulator matrices, or compute canonical energy and rates. |
| `KaneBody`, `KaneEquations`, `kane_equations` | Project active and inertia forces into generalized-speed order. |
| `SerialLink`, `newton_euler_inverse_dynamics` | Compute the joint efforts for prescribed motion. |
| `pantelides_reduce`, `ReducedDae` | Lower a structural DAE index, inspect initial constraints, or solve an affine highest-derivative system. |
| `IncidenceGraph`, `blt_decompose`, `BltDecomposition`, `BltBlock` | Match equations to variables and plan block evaluation and tearing. |
| `UrdfModel.from_xml`, `.from_file`, `.to_serial_chain` | Import a UTF-8 URDF tree and convert a nonbranching robot to a fixed-base serial chain. |

Revolute and prismatic joints require a `<limit>` element with explicit `lower` and `upper` attributes and `lower <= upper`. Import checks these bounds but does not enforce them during motion. See [Interoperability & External Solvers](../compute/interoperability.md#robotics-circuits-and-native-code) for a URDF example and supported robot features.

## Guarantees, Internals & Verification

??? info "Mathematical contracts and limitations"

    - **Euler–Lagrange:** supply $L(q,\dot q,t)$ and separate symbols for $q$, $\dot q$, and $\ddot q$. The residual is $\frac{d}{dt}\partial_{\dot q}L-\partial_q L-\tau$. The autonomous manipulator extraction returns $(M,C,g)$ only after checking symmetry of $M$, skew symmetry of $\dot M-2C$, and exact reconstruction of the generalized efforts $M\ddot q+C\dot q+g$. Those identities do not certify positive definiteness of $M$.
    - **Hamiltonian:** the automatic Legendre transform solves $p=\partial_{\dot q}L$ exactly for quadratic-affine velocity dependence with a nonsingular velocity Hessian on its regular domain. Use independent momentum symbols, ordered like the coordinates. The result gives $H=p^\mathsf{T}\dot q-L$ after eliminating the velocities, and its single rates column is $(\partial_p H,-\partial_q H)$. Rust also accepts a caller-selected inverse momentum branch and checks it against the momentum equations.
    - **Kane:** supply the kinematic equations $\dot q(q,u,t)$, the speed/rate symbols, and each body’s center-of-mass velocity, angular velocity, inertia, and active wrench. Partial velocities with respect to the speeds project active and inertia wrenches into generalized forces. The residual is active plus inertia force, in speed order.
    - **Recursive Newton–Euler (RNE):** propagate motion forward and wrenches backward along a serial chain to obtain the efforts for supplied positions, velocities, and accelerations. Express gravity in the fixed base frame and the tip load `(moment, force)` in the last link frame. Inertia symmetry is checked; physical definiteness is a modeling assumption.
    - **$SO(3)$ and $SE(3)$:** rotation matrix import checks orthogonality and determinant $+1$; Rodrigues and screw axes require a provably unit axis. Forward kinematics uses the space-frame product of exponentials $T(q)=e^{[S_1]q_1}\cdots e^{[S_n]q_n}M_{\rm home}$. The spatial/body Jacobians use twist order $(\omega,v)$; the spatial linear block is not the tool-origin velocity. Rust also provides a geometric Jacobian whose linear block is the tool-origin velocity in space.
    - **Inverse kinematics (IK):** closed forms cover planar 2R positions, planar 3R poses $(x,y,\phi)$, and Z–Y–Z spherical wrists. Choose the sign of the middle joint angle. Planar targets carry real reachability and angle-chart conditions when symbolic; the 2R solver rejects known unreachable targets and the zero-radius chart singularity. For a known wrist pole, the solver sets the last angle to zero.

    - **Pantelides:** give a nonempty square residual system and one ordered derivative chain per variable, from base to highest available derivative (jet). Matching on the signature matrix determines which equations to differentiate. Earlier equations constrain the initial data.
    - **Block lower triangular (BLT) decomposition:** maximum matching and alternating reachability partition underdetermined and overdetermined vertices; strongly connected components of the well-determined part give causal blocks. Tearing turns selected matched pairs into residuals to break cycles; the remaining pairs have an evaluation order. The graph plan is not a symbolic solve or a minimum-tear guarantee.
    - **Regularity:** a perfect incidence matching and the reported structural indices do not certify an analytic rank at any parameter value. `solve_affine` requires residuals affine in the highest jets and returns the solution with nonsingularity conditions; it does not solve nonlinear blocks.

??? info "Rust APIs and resource limits"

    The [Python API](../../python/symrs/mechanics.py) accepts expression strings, `Expr`, integers, and rational `Fraction` values where scalars are required. Dense matrices are row sequences; native algorithm errors are reported as `ValueError`. The Rust owner is [`symrs-mechanics`](../../crates/engineering/mechanics/Cargo.toml), exposed by the [native Python bindings](../../crates/python/src/domains/engineering/mechanics/mod.rs).

    Import types under `symrs_mechanics` from the indicated modules. Signatures are abbreviated; see the linked modules for types and error details.

    | Type | Constructors | Key Methods |
    | --- | --- | --- |
    | [`multibody`](../../crates/engineering/mechanics/src/multibody/mod.rs) · `GeneralizedCoord` | `GeneralizedCoord::new(q, q_dot, q_ddot)` | Three independent coordinate, velocity, and acceleration symbols. |
    | `multibody::LagrangianSystem` | `LagrangianSystem::from_lagrangian(lagrangian, coords, time)`, `LagrangianSystem::new(lagrangian, coords, time, limits)` | `.generalized_efforts()`, `.euler_lagrange(applied)`, `.manipulator_equations()`, `.to_hamiltonian(momenta)`, `.legendre_transform(momenta, matrix_limits)`, `.legendre_transform_with_inverse(momenta, velocities)`. |
    | `multibody::ManipulatorEquations` | From `LagrangianSystem::manipulator_equations` | `.mass_matrix()`, `.coriolis_matrix()`, `.gravity_vector()`, `.efforts(velocities, accelerations, limits)`. |
    | `multibody::HamiltonianSystem` | From the Legendre-transform methods of `LagrangianSystem` | `.hamiltonian()`, `.equations()`. |
    | `multibody::GeneralizedSpeed` | `GeneralizedSpeed::new(speed, rate)` | Speed and rate symbols for Kane’s method. |
    | `multibody::KaneBody` | `KaneBody::new(mass, inertia_at_center, com_velocity, angular_velocity, active)` | Body input to `kane_equations` with an active `Wrench`. |
    | `multibody::KaneEquations` | From `kane_equations` | `.active_forces()`, `.inertia_forces()`, `.residuals()`. |
    | `multibody::RigidBodyInertia` | `RigidBodyInertia::new(mass, center, inertia_at_center, limits)` | Inertial input to `SerialLink`. |
    | `multibody::SerialLink` | `SerialLink::new(screw, home, inertia, limits)` | Link input to recursive Newton–Euler dynamics. |
    | `multibody::Rotation` | `Rotation::identity()`, `Rotation::rx(angle)`, `Rotation::ry(angle)`, `Rotation::rz(angle)`, `Rotation::rodrigues(axis, angle, limits)`, `Rotation::try_from_matrix(matrix, limits)` | `.matrix()`, `.compose(rhs)`, `.inverse()`, `.apply(vector)`. |
    | `multibody::RigidTransform` | `RigidTransform::new(rotation, translation)`, `RigidTransform::identity()`, `RigidTransform::try_from_matrix(matrix, limits)` | `.matrix()`, `.compose(rhs)`, `.inverse()`, `.apply_point(point)`, `.rotate(vector)`, `.transform_twist(twist)`, `.transform_wrench(wrench)`, `.adjoint()`. |
    | `multibody::UnitQuaternion` | `UnitQuaternion::try_new(scalar, vector, limits)`, `UnitQuaternion::from_axis_angle(axis, angle, limits)`, `UnitQuaternion::from_rotation(rotation, chart, limits)` | `.components()`, `.rotation()`, `.rotate(vector)`, `.inverse()`, `.compose(rhs, limits)`. |
    | `multibody::QuaternionChart` | `Scalar`, `X`, `Y`, `Z` | Selects the component made positive when reconstructing a quaternion from a rotation. |
    | `multibody::Twist` | `Twist::new(angular, linear)`, `Twist::zero()`, `Twist::vee(matrix, limits)` | `.components()`, `.hat()`, `.point_velocity(point)`. |
    | `multibody::Wrench` | `Wrench::new(moment, force)`, `Wrench::zero()` | `.components()`, `.power(twist)`. |
    | `multibody::ScrewAxis` | `ScrewAxis::revolute(axis, point, limits)`, `ScrewAxis::prismatic(direction, limits)`, `ScrewAxis::helical(axis, point, pitch, limits)` | `.exponential(coordinate, limits)` maps a joint displacement to a rigid transform. |
    | `multibody::KinematicChain` | `KinematicChain::from_joints(joints, home)`, `KinematicChain::new(joints, home, limits)` | `.forward(coordinates)`, `.spatial_jacobian(coordinates)`, `.body_jacobian(coordinates)`, `.geometric_jacobian(coordinates)`, `.analytic_spatial_jacobian(coordinates)`, `.analytic_body_jacobian(coordinates)`. |
    | `multibody::IkBranch` | `Positive`, `Negative` | Sign of the middle joint angle. |
    | `multibody::MechanicsLimits` | `MechanicsLimits::new(dimension, expression_nodes, identity_steps)`, `MechanicsLimits::default()` | Work limits for symbolic mechanics. |
    | [`dae`](../../crates/engineering/mechanics/src/dae/mod.rs) · `IncidenceGraph` | `IncidenceGraph::new(equations, variables, edges, limits)` | `.maximum_matching()`, `.decompose()`. |
    | `dae::Matching` | From `IncidenceGraph::maximum_matching` | `.variable_for(equation)`, `.equation_for(variable)`, `.cardinality()`. |
    | `dae::IncidenceVertex` | `Equation(usize)`, `Variable(usize)` | Tagged equation or variable index. |
    | `dae::BltDecomposition` | From `IncidenceGraph::decompose` or `ReducedDae::blt` | `.blocks()`, `.underdetermined()`, `.overdetermined()`. |
    | `dae::BltBlock` | From `BltDecomposition::blocks` | `.evaluation_order()`, `.tear_residuals()`. |
    | `multibody::LieGroup` | `So3`, `Se3`, `UnitQuaternion` | `.exp(stages)`, `.log(stages)`, `.linearize(variables, residuals, stages)`. |
    | `dae::DaeSystem` | `DaeSystem::new(residuals, chains, time)` | Input to `pantelides_reduce`; `.reduce_at(point, limits)` returns a local `IndexOneDae` on success. |
    | `dae::ReducedDae` | From `pantelides_reduce` | `.structural_index()`, `.reduced_index()`, `.residuals()`, `.consistency_residuals(equation)`, `.highest_jets()`, `.state_derivatives()`, `.blt()`, `.solve_affine(limits)`. |
    | `dae::StructuralLimits` | `StructuralLimits::new(vertices, edges)`, `StructuralLimits::default()` | Incidence graph size limits. |
    | `dae::PantelidesLimits` | `PantelidesLimits::new(graph, derivative_steps, expression_nodes)`, `PantelidesLimits::default()` | Graph and symbolic prolongation limits. |

    | Function | Module & Purpose |
    | --- | --- |
    | `kane_equations(coordinates, coordinate_rates, speeds, bodies, time, limits)` | `multibody` · Assemble active and inertia forces in generalized-speed order. |
    | `newton_euler_inverse_dynamics(links, coordinates, velocities, accelerations, gravity, tip_load, limits)` | `multibody` · Compute serial-chain efforts; pass `&Wrench::zero()` for no tip load. |
    | `so3_hat(vector)` | `multibody` · Form the skew matrix of a three-vector. |
    | `so3_vee(matrix, limits)` | `multibody` · Recover the three-vector of a certified skew matrix. |
    | `planar_2r_inverse_kinematics(pose, lengths, branch, limits)` | `multibody` · Solve a planar 2R position. |
    | `planar_3r_inverse_kinematics(pose, lengths, branch, limits)` | `multibody` · Solve a planar 3R pose. |
    | `spherical_wrist_inverse_kinematics(rotation, branch, limits)` | `multibody` · Recover Z–Y–Z wrist angles. |
    | `pantelides_reduce(system, limits)` | `dae` · Reduce a high-index DAE with structural matching and prolongation. |

    - **Types and paths:** use `symrs::{Expr, Symbol, SymbolicExprMatrix, math::SymbolicMatrixLimits}` for scalar, symbol, and guarded matrix inputs. For DAE construction, import `symrs_mechanics::dae::{DaeSystem, PantelidesLimits, pantelides_reduce}`. Pass `&system` and the limits into `pantelides_reduce`; pass a separate `SymbolicMatrixLimits` into `ReducedDae::solve_affine`.
    - **Caller-configurable limits:** `StructuralLimits`, `PantelidesLimits` and `MechanicsLimits` default to `unbounded()`. Use their `with_*` builders to bound graph size, differentiation steps, problem dimension, expression nodes or identity checks. Python uses the defaults.
    - **Rust errors:** `symrs_mechanics::multibody::MechanicsError` distinguishes invalid input, unproved identities, unreachable or singular IK, and budget exhaustion. `symrs_mechanics::dae::{StructuralError, PantelidesError}` distinguish graph limits from failures such as `MissingJet` and `NonAffine`.

??? info "Verification and demo"

    Run from the repository root with the Python package installed.

    ```sh
    cargo test -p symrs-mechanics --lib
    .venv/bin/python -B -m pytest -p no:cacheprovider python/tests/test_mechanics.py python/tests/test_stage_kernels.py -q
    .venv/bin/python -B demos/engineering_bio_verify.py
    ```

    - [Multibody tests](../../crates/engineering/mechanics/src/multibody/tests.rs) compare RNE with Euler–Lagrange for a double pendulum, Kane and Lagrange for a cart-pole, and PoE Jacobians with analytic derivatives. [DAE tests](../../crates/engineering/mechanics/src/dae/mod.rs) check matching against exhaustive enumeration on $3\times3$ graphs, BLT and tearing order, and pendulum and slider-crank reduction.
    - The [Python tests](../../python/tests/test_mechanics.py) cover the public workflows. The [engineering demo](../../demos/engineering_bio_verify.py) prints a PoE pose, planar IK angles, and pendulum indices. The crate has no dedicated Cargo benchmark target; the demo is not a timing benchmark.

[Documentation Index](../index.md)
