# Partial Differential Equations

A partial differential equation relates derivatives of a function of several variables, such as temperature changing in space and time. SymRS solves or analyzes supported equations exactly and can also turn derivatives and local integrals into formulas for a grid or a finite element.

## Quick Start

For the heat equation, use a grid point and its two neighbors to approximate the spatial second derivative. Compute exact weights at unit spacing, then divide by the squared grid spacing $h^2$.

```pycon
>>> from symrs.pde import fd_stencil
>>> stencil = fd_stencil([-1, 0, 1], derivative=2)
>>> stencil.weights == [1, -2, 1] and stencil.truncation_order == 2
True
>>> "symrs_apply_stencil" in stencil.emit_kernel("c99")
True
```

$$
u_t=\alpha u_{xx},\qquad u_{xx}(x_j)\approx\frac{u_{j-1}-2u_j+u_{j+1}}{h^2},\qquad
u_j^{m+1}=u_j^m+r\bigl(u_{j-1}^m-2u_j^m+u_{j+1}^m\bigr),\quad r=\frac{\alpha\Delta t}{h^2}.
$$

![Heat evolution with a central spatial stencil and forward Euler amplification curves](../assets/figures/pde_discretize.svg){ .domain-figure }

For nonnegative diffusivity, the forward Euler update has Fourier amplification factor $1-4r\sin^2(\theta/2)$ at phase advance $\theta$. Requiring its magnitude to be at most one for every mode gives the stability limit $r\leq 1/2$. The emitted stencil kernel computes a weighted sum; it does not advance time or enforce this limit.

## Core Workflows

### Follow a profile along characteristics

Use `pdsolve` for constant-speed transport with linear reaction and an exponential initial profile. This profile moves to the right at speed two and its value along each moving point decays at rate three.

```pycon
>>> import symrs as sr
>>> x, t, u = sr.S("x", "t", "u")
>>> field = u(x, t)
>>> transport = sr.diff(field, t) + 2 * sr.diff(field, x) + 3 * field
>>> solution = sr.pdsolve(sr.Eq(transport, 0), field, ics={u(x, 0): 5 * sr.exp(x)})
>>> solution.verify() and solution.expr == 5 * sr.exp(x - 5 * t)
True
```

$$
u_t+2u_x+3u=0,\qquad u(x,0)=5e^x,\qquad u(x,t)=5e^{x-5t}.
$$

For other supported profiles, use `solve_characteristics` with the velocities in space, time, and field value, in that order. In this example the field value does not change along a characteristic, so it equals the value that started at $x-2t$.

```pycon
>>> from symrs import S
>>> from symrs.pde import solve_characteristics
>>> x, t = S("x", "t")
>>> flow = solve_characteristics((2, 1, 0), "1 + x^2")
>>> not flow.is_implicit and (flow.expression - (1 + (x - 2*t)**2)).expand().is_zero()
True
```

$$
u_t+2u_x=0,\qquad u(x,0)=1+x^2,\qquad u(x,t)=1+(x-2t)^2.
$$

### Check a separated heat mode

Separation writes a candidate field as a spatial mode times a time factor. For diffusivity $3/2$ and spatial wavenumber 2, test the cosine and decaying exponential against their respective ODEs.

```pycon
>>> from fractions import Fraction
>>> from symrs.pde import separate_pde
>>> heat = separate_pde("heat", 4, coefficient=Fraction(3, 2))
>>> space, time = heat.factor_residuals("cos(2*x)", "exp(-6*t)")
>>> space.is_zero() and time.is_zero()
True
```

$$
X''+4X=0,\qquad T'+6T=0,\qquad u(x,t)=\cos(2x)e^{-6t}.
$$

### Check symmetries and conservation laws

A point symmetry maps solutions to solutions. Write the heat equation with its time derivative isolated, then check whether a translation in space preserves it.

```pycon
>>> from symrs.pde import LiePointSymmetry, SolvedJetEquation
>>> heat = SolvedJetEquation("alpha*u_xx")
>>> translation = LiePointSymmetry(1, 0, 0)
>>> translation.invariance_residual(heat).is_zero()
True
>>> basis = heat.point_symmetries()
>>> translation.infinitesimals in [symmetry.infinitesimals for symmetry in basis]
True
```

$$
u_t=\alpha u_{xx},\qquad (x,t,u)\mapsto(x+\varepsilon,t,u).
$$

A conservation law checks that a change in density is balanced by a flux. For viscous Burgers, omitting the diffusion term in the flux leaves a nonzero residual.

```pycon
>>> from symrs import parse
>>> from symrs.pde import SolvedJetEquation
>>> burgers = SolvedJetEquation("nu*u_xx - u*u_x")
>>> burgers.verify_conservation_law("u", "u^2/2 - nu*u_x")
True
>>> burgers.conservation_residual("u", "u^2/2") == parse("nu*u_xx")
True
```

$$
D_tu+D_x\!\left(\frac{u^2}{2}-\nu u_x\right)=0,\qquad
D_tu+D_x\!\left(\frac{u^2}{2}\right)=\nu u_{xx}\qquad\text{on the PDE}.
$$

When you have a Lagrangian rather than a solved PDE, use `noether_conservation_law` with a proposed variational symmetry. For the wave Lagrangian $L=(u_t^2-u_x^2)/2$, time translation gives a current whose divergence vanishes when the Euler–Lagrange equation holds. The check itself treats derivatives as independent formal jet coordinates and does not assume the equation.

```pycon
>>> from symrs.pde import JetSpace, LiePointSymmetry, noether_conservation_law
>>> jet = JetSpace("x", "t", "u")
>>> ut, ux = jet.coordinate("t"), jet.coordinate("x")
>>> current = noether_conservation_law(jet, (ut**2 - ux**2) / 2, LiePointSymmetry(0, 1, 0))
>>> divergence = jet.total_derivative(current.density, "t") + jet.total_derivative(current.flux, "x")
>>> (divergence + current.characteristic * current.euler_lagrange).expand().is_zero()
True
```

### Find symmetries of a coupled system

For $n$ axes and $m$ fields, `coordinate(i, orders)` takes a zero-based field index and one derivative count per axis. The sum of the counts must fit the chart order. For $u_t=v_x$ and $v_t=u_x$, give `JetSystem` one pair per principal derivative and list the point generator’s axis components before its field components.

```pycon
>>> from symrs import pde
>>> jet = pde.FieldJetSpace(["x", "t"], ["u", "v"], 2)
>>> ux, vx = (jet.coordinate(i, [1, 0]) for i in range(2))
>>> ut, vt = (jet.coordinate(i, [0, 1]) for i in range(2))
>>> system = pde.JetSystem(jet, [(ut, vx), (vt, ux)])
>>> point = system.point_determining(["X", "T", "U", "V"], degree=0)
>>> len(point.basis)
4
>>> all(system.invariance_residuals(base, vertical) == [0, 0] for base, vertical in point.basis)
True
```

The four constant generators translate $x,t,u,v$. The determining equations still describe unrestricted point generators. To split those equations into disjoint cases, build a differential ring from the generator functions:

```pycon
>>> from symrs import ode
>>> ring = ode.DifferentialRing(point.functions.axes, point.functions.fields)
>>> len(ode.rifsimp(ring, point.equations).components)
1
```

Omit `degree` to get the equations alone (`basis` is `None`). For a scalar contact symmetry, `contact_determining` takes a Hamiltonian name and one momentum name per axis.

### Construct a Hirota tau function

Use `soliton_two` with waves on the dispersion relation of the chosen bilinear equation. For KdV, a term $A e^{kx+\omega t}$ needs $\omega=-k^3$ with $k\ne0$; for good Boussinesq, use $\omega^2=k^2-k^4$ and $k\ne0$. The solver supplies the interaction term; omitting it leaves a nonzero bilinear residual.

```pycon
>>> from symrs.pde import ExponentialTerm, soliton_bilinear_residual, soliton_two
>>> first, second = ExponentialTerm(2, 1, -1), ExponentialTerm(3, 2, -8)
>>> tau_terms = soliton_two("kdv", first, second)
>>> len(tau_terms), soliton_bilinear_residual("kdv", tau_terms)
(4, [])
>>> len(soliton_bilinear_residual("kdv", tau_terms[:3]))
1
```

The result is a list of tau terms, not the physical field. To form the field for either supported equation, sum `term.to_expr(x, t)` over the returned terms to get $\tau$, then use $u=2\partial_x^2\log\tau$.

### Assemble a finite element and emit a kernel

For a linear element on $[0,2]$, the mass matrix integrates products of basis functions and the stiffness matrix integrates products of their derivatives. Use exact affine geometry and unit coefficients, then emit the Rust kernel for the mass form.

```pycon
>>> from fractions import Fraction
>>> from symrs.pde import FemAffineMap, fem_element
>>> element = fem_element("interval_p1", affine=FemAffineMap.interval(0, 2))
>>> mass = [[v.as_rational() for v in row] for row in element.mass]
>>> stiffness = [[v.as_rational() for v in row] for row in element.stiffness]
>>> mass == [[Fraction(2, 3), Fraction(1, 3)], [Fraction(1, 3), Fraction(2, 3)]]
True
>>> stiffness == [[Fraction(1, 2), Fraction(-1, 2)], [Fraction(-1, 2), Fraction(1, 2)]]
True
>>> "symrs_fem_mass" in element.emit_kernel("rust", form="mass")
True
```

$$
M=\frac13\begin{pmatrix}2&1\\1&2\end{pmatrix},\qquad
K=\frac12\begin{pmatrix}1&-1\\-1&1\end{pmatrix}.
$$

## API at a Glance

| Python entry point | Use it to… |
| --- | --- |
| `symrs.pdsolve(eq, func, *, ics=None, initial_time=None, initial_value=None)` | Solve exact transport/reaction with exponential initial data. |
| `symrs.pde.solve_characteristics` | Find explicit solutions or certified local implicit graphs. |
| `symrs.pde.separate_pde` | Split heat, wave, or Laplace equations into factor ODEs. |
| `symrs.pde.SolvedJetEquation`, `LiePointSymmetry`, `SimilarityAnsatz` | Find or check point symmetries, verify conservation laws, and reduce a PDE to a profile ODE. |
| `symrs.pde.FieldJetSpace(axes, fields, order)`, `JetSystem`, `DeterminingSystem` | Differentiate mixed jets, check generators, and derive point or scalar contact equations. |
| `symrs.pde.JetSpace(x, t, u)`, `noether_conservation_law(jet_space, lagrangian, symmetry, boundary_flux=None)` | Construct and certify a current for a supplied point variational symmetry. |
| `symrs.pde.hirota_d(f, g, t, x, m, n)` | Compute the exact bilinear derivative $D_t^mD_x^n(f\cdot g)$ (left derivatives minus right derivatives). |
| `symrs.pde.soliton_one(equation, term)`, `soliton_two(equation, term1, term2)`, `soliton_bilinear_residual(equation, terms)` | Construct one- or two-soliton tau terms or check an exponential sum for `"kdv"` or `"boussinesq"`. |
| `symrs.pde.fd_stencil` | Compute exact finite-difference weights, inspect truncation error, or emit a sample kernel. |
| `symrs.pde.fem_element`, `FemAffineMap` | Assemble exact local mass and stiffness matrices and emit element kernels. |

## Guarantees, Internals & Verification

??? info "Transport, separation, conservation, and reductions"

    - **Transport and reaction.** `pdsolve` solves $u_t+v u_x+\lambda u=0$ with $u(x,0)=A e^{rx}$ for exact rational $v,\lambda,A,r$. The applied function must list space before time. Supply `ics={u(x, 0): profile}` or `initial_value=profile` with optional `initial_time=0`, not both. The coefficient form is `pdsolve(x, t, u, spatial_coeff, temporal_coeff, remainder, initial_amplitude, spatial_rate)`. Its `PdeSolution` exposes `.expr`, `.domain_conditions`, `.initial_condition` as `(time, profile)`, and `.residual`; `.verify()` rechecks the PDE residual.
    - **Characteristics.** For $b u_x+a u_t=c$, take $(dx/ds,dt/ds,du/ds)=(b,a,c)$ with $a\ne 0$ and $u(x,0)=g(x)$. The solver verifies first integrals for constant-speed transport with optional linear reaction, or advection by a constant multiple of $u$ (inviscid Burgers). An implicit result $F(x,t,u)=0$ is a local graph where the attached $\partial F/\partial u\ne 0$ holds, not a shock solution.
    - **Separation.** The product ansatz gives $X''+\lambda X=0$ and a second equation: $Y'+\kappa\lambda Y=0$ for heat, $Y''+c^2\lambda Y=0$ for wave, and $Y''-\lambda Y=0$ for Laplace, where the second coordinate is also spatial. The diffusivity $\kappa$, speed $c$, and spectral value $\lambda$ are independent of both coordinates. The API checks chosen modes; it does not select boundary conditions or the admissible spectrum.
    - **Jets and conservation.** A solved equation stores a principal derivative and a right-hand side using formal derivatives (jets) through order two; `u_xt` is the canonical mixed partial. A Lie check applies the prolonged generator to the residual (principal derivative minus right-hand side) and restricts it to the equation. Conservation reduces $D_t(\text{density})+D_x(\text{flux})$ using the PDE and differential consequences through order three. Zero certifies the local identity, not a conserved integral without boundary-flux data.
    - **Determining systems and reductions.** The polynomial search computes an exact nullspace and rechecks every generator. Infinitesimals in $(x,t,u)$ have total degree at most three. The equation must have rational polynomial jet coefficients, with at most two generic parameters and parameter degree at most four. Specializing parameters can enlarge the symmetry space. A similarity reduction checks invariance, profile tangency, and $R_{\rm PDE}=\text{factor}\,R_{\rm ODE}$ on the returned domain, but does not solve the resulting ODE.
    - **Noether currents.** The Lagrangian uses at most first jets of one field in $(x,t)$; the supplied `LiePointSymmetry(xi, tau, eta)` uses no derivative jets. Omit `boundary_flux` for strict invariance or supply `(B_t, B_x)` with at most second jets. `NoetherCurrent` gives `.density`, `.flux`, `.characteristic`, `.euler_lagrange`, and `.domain_conditions`. The solver checks the variational symmetry and the off-shell identity $D_t(\text{density})+D_x(\text{flux})=-Q E(L)$ on the reported domain, with $Q=\eta-\tau u_t-\xi u_x$. Failure to reduce either identity to zero is an error, not proof that the symmetry does not exist. This constructs a local current, not a globally conserved integral.
    - **Hirota and solitons.** `hirota_d` takes nonnegative orders `(m, n)` in time, then space, and follows the symbolic differentiator’s domain and error rules. `ExponentialTerm(amplitude, k, omega)` takes exact rational data and exposes `.amplitude` and `.phase == (k, omega)`. The soliton constructors reject nonpositive wave amplitudes, $k=0$, and off-dispersion waves; the two-wave constructor also rejects resonant sums or differences and negative coupling. The constructors are limited to KdV and good Boussinesq and return positive tau sums on the real plane. An empty `soliton_bilinear_residual` for a caller-supplied sum certifies only the bilinear identity, not nonvanishing of tau.

    Keep attached domain conditions even on zero residuals. In jet analysis, unsupported families, unresolved implicit differential consequences, failed certification, and work limits are errors. The transport and jet-analysis expression checks bound node count (2,048) and rational parts (4,096 bits); normalization and sparse determination have additional work bounds.

??? info "Discretization contracts and code generation"

    - **Finite differences.** Fornberg’s recurrence gives exact weights on 1–32 distinct rational nodes in the supplied order, for derivative order $0\le d<\text{node count}$. For offsets $s_i=\text{node}_i-\text{at}$, the degree-$k$ Taylor coefficient is $\sum_iw_i s_i^k/k!$. Scaling offsets by $h$ and weights by $h^{-d}$ gives truncation order $k-d$ for a leading error of degree $k$. The order-zero formula at an existing node is exact evaluation (`None` for the leading error and its order in Python). Input numerators and denominators are bounded to 256 bits; Taylor queries are bounded to degree 64.
    - **Cartesian differences (Rust).** Centered grid operators use one to three positive rational spacings and second-, fourth-, or sixth-order accuracy. Exact Fourier symbols take phase advance per cell, not wavenumber. Emitted loops write only the interior where all taps fit, with the x axis varying fastest. They neither impose boundary conditions nor advance time.
    - **Finite elements.** Nodal Lagrange P1/P2 intervals and triangles, and bilinear Q1 quadrilaterals, use a nonsingular affine map $x=\text{origin}+J\xi$. Exact polynomial moments integrate the pullback with measure $|\det J|$ and physical gradients $J^{-\mathsf T}\nabla_{\xi}$. Rows are test functions and columns are trial functions. Coefficient symbols other than the physical coordinates remain parameters. The bounds on coefficients are total degree eight (including parameters), 128 terms, 16 variables, and 256 bits per rational numerator or denominator. This is local assembly: no mesh scatter, curved geometry, or boundary enforcement.
    - **Generated code.** Emission lowers exact weights and element expressions to binary64, rejecting nonzero literals that overflow or round to zero. Both emitters accept `"c99"` or `"rust"`. A stencil kernel named `symrs_apply_stencil` reads samples in node order. The FEM form is `"mass"` or `"stiffness"`; `.parameters(form)` supplies the argument order. The C99 FEM kernel writes a final output array and the Rust kernel returns an array, both row-major.

??? info "Python options and returned objects"

    Use [`symrs.pde`](../../python/symrs/pde.py) for analysis and discretization and [`symrs.pdsolve`](../../python/symrs/solvers.py) for the equation-first facade. See the [domain stubs](../../python/symrs/_domain_stubs.pyi) and [core stubs](../../python/symrs/_symrs.pyi) for typed entries, and the [native analysis bindings](../../crates/python/src/math/pde/analysis.rs) for `JetSpace`, Noether, and Hirota types and signatures.

    - `solve_characteristics(velocity, profile, *, coordinates=("x", "t", "u"))` returns `.expression`, `.is_implicit`, and `.domain_conditions`. An implicit expression is a relation equal to zero, not the value of the field.
    - `separate_pde(kind, eigenvalue, *, coordinates=("x", "t"), coefficient=None)` defaults the heat or wave coefficient to 1; Laplace takes none. Inspect `.eigenvalue`, `.second_factor_operator` (order and coefficient), or call `.factor_residuals(first, second)`.
    - `SolvedJetEquation(rhs, *, principal="t", coordinates=None)` exposes `.order`, `.residual`, `.point_symmetries(degree=2)`, `.conservation_residual(density, flux)`, `.verify_conservation_law(density, flux)`, and `.similarity_reduction(symmetry, ansatz, *, section, factor=1)`. Jet suffixes for a dependent name `u` are `u_x`, `u_t`, `u_xx`, `u_xt`, and `u_tt` regardless of the independent variable names; `principal` itself takes the suffix without the underscore. The module also exposes `polynomial_point_symmetries`, `verify_conservation_law`, and `similarity_reduction` as free functions taking the equation first.
    - `LiePointSymmetry(xi, tau, eta)` exposes `.infinitesimals` and `.invariance_residual(equation)`. `SimilarityAnsatz(variable, *, amplitude=None, offset=None, profile_symbols=None)` exposes `.variable` and `.graph`; the default profile is $F(\text{variable})$ with formal symbols `(z, F, Fp, Fpp)`. The reduction’s `section=(x(z), t(z))` must make the ansatz variable equal to `z` and the factor equal to 1. Its result exposes `.ansatz`, `.ode_residual`, and `.domain_conditions`.
    - `fd_stencil(nodes, derivative, *, at=0)` takes exact rationals, not floats. The result exposes `.offsets`, `.weights`, `.truncation_order`, `.leading_error` (degree and exact coefficient, or `None`), `.taylor_coefficient(degree)`, and `.emit_kernel(target)`.
    - `fem_element(element, *, coordinates=None, affine=None, density=None, conductivity=None)` accepts `interval_p1`, `interval_p2`, `triangle_p1`, `triangle_p2`, or `quadrilateral_q1`. Supply `FemAffineMap.interval(first, second)` or `.plane(origin, jacobian)` for nonidentity geometry, and `Polynomial` coefficients or exact rational constants in place of unit density or conductivity. The result exposes `.nodes` (reference coordinates in matrix order), `.mass`, `.stiffness`, `.parameters(form="mass")`, and `.emit_kernel(target, *, form="mass", name=None)`.

??? info "Rust entry points and typed failures"

    The [`symrs` crate](../../crates/symrs/Cargo.toml) re-exports [PDE analysis](../../crates/symrs/src/math/diffeq/pde/mod.rs) from `symrs::math`. The [discretization module](../../crates/symrs/src/math/numeric/discretize/mod.rs) owns [`symrs::discretize::stencil`](../../crates/symrs/src/math/numeric/discretize/stencil/mod.rs) and [`symrs::discretize::fem`](../../crates/symrs/src/math/numeric/discretize/fem/mod.rs). See the [binding crate](../../crates/python/Cargo.toml) for Python exposure.

    [`PdeAnalysisError`](../../crates/symrs/src/math/diffeq/pde/analysis.rs), [`StencilError`](../../crates/symrs/src/math/numeric/discretize/stencil/mod.rs), and [`FemError`](../../crates/symrs/src/math/numeric/discretize/fem/mod.rs) are typed failures. Bounds are fixed, not caller-configurable. `VerificationFailed`, `Unsupported`, and `ResourceLimit` are distinct from `Ok(false)` in `is_symmetry` (no zero residual). Python maps these errors to `ValueError`; rational-input adapters can report `TypeError` for inputs that are not unconditional exact rationals.

    For [determining equations](../../crates/symrs/src/math/diffeq/pde/determining.rs), specialize additional symbolic constants first. Rust’s `DeterminingSystem::decompose(limits)` returns regular components; `DeterminingSystem::rifsimp(limits)` retains the disjoint Janet/Thomas tree.

    Rust’s `JetGenerator::noether(lagrangian, order, boundary)` accepts finite-order field Lagrangians and boundary components in axis order. Allocate enough jet order for the Euler expressions and the differentiated current. `FieldCurrent::residual()` records the off-shell identity $\operatorname{Div}J-\sum_a Q^a E_a(L)=0$. The scalar Python shorthand above uses the opposite current sign.

    The [Noether](../../crates/symrs/src/math/diffeq/pde/noether.rs) and [Hirota](../../crates/symrs/src/math/diffeq/pde/hirota.rs) APIs are under `symrs::math::pde`. Rust uses `noether_conservation_law(&jet, &lagrangian, &generator, boundary)` with `Option<[&Expr; 2]>` for the boundary and `SolitonEquation::{Kdv, Boussinesq}` with `.one_soliton(&wave)`, `.two_soliton(&first, &second)`, and `.bilinear_residual(&tau)`. Python takes an equation string in the three soliton functions. Cartesian `GridStencil` factories in the table below are Rust-only; Python’s `fd_stencil` provides a one-dimensional sample stencil.

    | Type | Constructors | Key Methods |
    | --- | --- | --- |
    | `FirstOrderPde` | `FirstOrderPde::new(x, t, u, spatial_derivative_coefficient, temporal_derivative_coefficient, remainder)` | `.spatial_variable()`, `.temporal_variable()`, `.dependent_variable()`. |
    | `PdeSolveOutcome` | Returned by `solve_exponential_transport_pde(...)` | Match `Solved`, `Unsupported`, or `ResourceLimit`. |
    | `PdeSolution` | Payload of `PdeSolveOutcome::Solved` | `.expression()`, `.verification_residual()`, `.initial_condition()`, `.domain_conditions()`. |
    | `PdeInitialCondition` | Borrowed from `PdeSolution` | `.time()`, `.profile()`. |
    | `CharacteristicSystem` | `CharacteristicSystem::new(coordinates, velocity)`, `CharacteristicSystem::from_first_order(&pde)` | `.equations()`, `.invariant_residual(&invariant)`, `.curves()`, `.solve(&profile)`, `.explicit_residual(&candidate)`. |
    | `CharacteristicCurves` | Returned by `.curves()` | `.initial_position()`, `.initial_value()`. |
    | `CharacteristicSolution` | Returned by `.solve(&profile)` | Match `Explicit(expr)` or `Implicit(expr)`; inspect the expression’s domain conditions. |
    | `SeparablePde` | `Heat { diffusivity }`, `Wave { speed }`, `Laplace` | `.separate(coordinates, eigenvalue)`, `.eigenmode(coordinates, wave_number)`, `.residual(&coordinates, &candidate)`. |
    | `SeparatedEquation` | Returned by `.separate(...)` | `.eigenvalue()`, `.second_factor_operator()`, `.factor_residuals([&first, &second])`. |
    | `SeparatedMode` | Returned by `.eigenmode(...)` | `.expression()`, `.verification_residual()`. |
    | `JetAxis` | `X`, `T` | Selects an independent derivative direction. |
    | `JetCoordinate` | Variants such as `U`, `Ut`, `Uxx` | `.order()`. |
    | `JetSpace` | `JetSpace::new(x, t, u)` | `.independent(axis)`, `.coordinate_symbol(coordinate)`, `.coordinate(coordinate)`, `.total_derivative(&expression, axis)`. |
    | `SolvedJetEquation` | `SolvedJetEquation::new(jet, principal, rhs)` | `.order()`, `.residual()`, `.restrict(&expression)`, `.reduce(&expression)`, `.conservation_residual(&density, &flux)`. |
    | `LiePointSymmetry` | `LiePointSymmetry::new(xi, tau, eta)` | `.infinitesimals()`, `.prolong(&jet, order)`, `.invariance_residual(&equation)`, `.is_symmetry(&equation)`, `.reduce_invariant_profile(&equation, &ansatz, section, factor)`, `.traveling_wave_reduction(&equation, profile_symbols)`, `.scaling_profile(&equation, profile_symbols)`. |
    | `LieProlongation` | Returned by `.prolong(...)` | `.coefficient(coordinate)`, `.apply(&expression)`. |
    | `SimilarityAnsatz` | `SimilarityAnsatz::new(profile_symbols, variable, amplitude, offset)` | `.variable()`, `.profile_symbols()`, `.graph()`. |
    | `SimilarityReduction` | Returned by `.reduce_invariant_profile(...)` or `.traveling_wave_reduction(...)` | `.ansatz()`, `.ode_residual()`, `.domain_conditions()`. |
    | `FiniteDifferenceWeights` | `FiniteDifferenceWeights::new(nodes, at, derivative)` | `.terms()`, `.taylor_coefficient(degree)`, `.certify()`. |
    | `GridStencil` | `GridStencil::partial_derivative(spacing, orders, accuracy)`, `GridStencil::gradient(spacing, accuracy)`, `GridStencil::laplacian(spacing, accuracy)`, `GridStencil::advection(spacing, velocity, accuracy)`, `GridStencil::biharmonic(spacing, accuracy)` | `.dimension()`, `.terms()`, `.taylor_coefficient(powers)`, `.certify()`, `.fourier_symbol(angles)`, `.emit_loop(target)`. The gradient factory returns one stencil per axis. |
    | `CenteredAccuracy` | `Second`, `Fourth`, `Sixth` | Selects the Cartesian approximation order. |
    | `TaylorCertificate` | Returned by `.certify()` | `.order()`, `.leading_terms()`. |
    | `TaylorTerm` | Borrowed from `.leading_terms()` | `.powers()`, `.coefficient()`. |
    | `FourierSymbol` | Returned by `.fourier_symbol(angles)` | `.real()`, `.imaginary()`, `.amplification(method, &dt)`, `.magnitude_squared()`. |
    | `TimeScheme` | `ForwardEuler`, `ClassicalRungeKutta4` | Selects the scheme used to compute amplification. |
    | `LoopTarget` | `C99`, `Rust` | Selects the `.emit_loop(...)` output language. |
    | `ReferenceElement` | `IntervalP1`, `IntervalP2`, `TriangleP1`, `TriangleP2`, `QuadrilateralQ1` | `.nodes()`, `.shape_functions(coordinates)`, `.identity_map()`, `.integrate(coordinates, &polynomial)`, `.assemble(&map, coordinates, form)`. |
    | `AffineMap` | `AffineMap::interval(first, second)`, `AffineMap::plane(origin, jacobian)` | Exact affine geometry for `.assemble(...)`. |
    | `FemForm` | `Mass(&density)`, `Stiffness(&conductivity)`, `Convection(velocity)`, `Load(&source)` | Selects the local weak form and its physical-coordinate coefficients. |
    | `LocalAssembly` | Returned by `.assemble(...)` | `.shape()`, `.entries()`, `.to_symbolic_matrix()`, `.parameters()`, `.generate_source(target, name)`. |
    | `FemCodegenTarget` | `C99`, `Rust` | Selects the `.generate_source(...)` output language. |

    **Free Functions**

    | Function | Module & Purpose |
    | --- | --- |
    | `polynomial_point_symmetries(&equation, degree)` | `symrs::math` — compute and verify a bounded basis of Lie point generators. |
    | `solve_exponential_transport_pde(&pde, &initial_amplitude, &spatial_rate)` | `symrs::math` — solve the exponential-data transport/reaction problem. |
    | `verify_first_order_pde_solution(&pde, &candidate)` | `symrs::math` — compute the PDE residual independently of the initial profile. |

??? info "Verification, benchmarks, and demo"

    - The Rust [PDE suite](../../crates/symrs/src/math/diffeq/pde/mod.rs) checks initial data and exact residuals, separated modes, jet prolongation, symmetry dimensions, conservation, and similarity. The [stencil suite](../../crates/symrs/src/math/numeric/discretize/stencil/tests.rs) covers Taylor moments, Fourier multipliers, invalid inputs, and compiled C99/Rust loops. The [FEM suite](../../crates/symrs/src/math/numeric/discretize/fem/tests.rs) checks nodal interpolation, affine matrices, typed failures, and compiled C99/Rust assembly.
    - The [Python PDE suite](../../python/tests/test_pde.py) checks exact results and executes generated sample and element kernels with `cc` and `rustc` when available. The [equation-first tests](../../python/tests/test_api_equation_first_de.py) check `pdsolve` and its coefficient form. The [SymPy transport oracle](../../python/tests/test_ode_pde.py) checks the initial profile and residual for the exponential transport API, not the whole module.
    - Dedicated [Rust Noether](../../crates/symrs/src/math/diffeq/pde/noether.rs), [Rust Hirota](../../crates/symrs/src/math/diffeq/pde/hirota.rs), and [Python ODE/PDE](../../python/tests/test_dom_ode_pde.py) tests cover off-shell identities, boundary ordering, jet restrictions, exact mixed derivatives, and soliton residuals and rejections.
    - The [physics demo](../../demos/physics_gr_quantum.py) shows characteristics, heat separation and Lie search, Fornberg weights, and P1 triangle kernel emission. The [benchmark inventory](../BENCHMARKS.md) and [`symrs` manifest](../../crates/symrs/Cargo.toml) list no dedicated PDE/discretization benchmark.
