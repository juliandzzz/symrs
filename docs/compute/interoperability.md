# Interoperability & External Solvers

Use SymRS to build a symbolic model, exchange it with another tool, and bring supported results back for analysis. [`symrs.interop`](../../python/symrs/interop.py) collects the standalone converters; methods that operate on models, circuits, or compiled evaluators stay on their domain objects. Unless a method accepts a path explicitly, these APIs work with in-memory text or objects. They do not launch external solvers.

## Quick Start

A vertex row starts with a positive denominator. For example, the second row below represents

$$
[2,3,1] \longmapsto (3/2,1/2).
$$

```python
from symrs import interop

rows = [[1, 0, 0], [2, 3, 1]]
text = interop.export_normaliz("vertices", rows)
kind, vertices = interop.parse_normaliz(text)
data = interop.export_polymake(kind, vertices)
assert interop.parse_polymake(data) == ("vertices", rows)
assert interop.parse_fplll(interop.export_fplll(rows)) == rows
```

Normaliz puts the denominator last on disk. Both polyhedral converters use it first in Python, and likewise put the offset first for `inhom_inequalities`. Each accepts one dense integer block; `cone` and `inequalities` need no extra coordinate. The fplll bracket format stores just the rectangular integer matrix, without a geometric interpretation.

## Module Map & Reference

### External Solver & Format Matrix

“Import” and “export” describe the direction from SymRS’s perspective. The entry points below are relative to `symrs`.

| External Tool/Format | Direction | SymRS Entry Point | Domain Guide |
| --- | --- | --- | --- |
| fplll / polymake JSON / Normaliz `.in` | Import and export | `interop.export_fplll`, `interop.parse_fplll`, `interop.export_polymake`, `interop.parse_polymake`, `interop.export_normaliz`, `interop.parse_normaliz` | [Integer rows](#quick-start) |
| HiGHS / Clarabel / IPOPT JSON | Exchange problems; import reports | `interop.export_solver_problem`, `interop.parse_solver_problem`, `interop.parse_solver_solution` | [Solver reports](#solver-reports) |
| ProofWitness JSON / Lean 4 | Exchange witnesses; export Lean source | `interop.export_proof_witness`, `interop.parse_proof_witness`, `interop.export_proof_lean4` | [Program Verification](../cs/verification.md#replay-a-proof-witness-in-lean-4) |
| SYMS binary frames | Encode and decode | `interop.StreamEncoder`, `interop.StreamDecoder` | [Ordered streams](#ordered-streams) |
| Mathematica / Wolfram Language | Import and export | `interop.parse_mathematica`, `interop.to_mathematica`, `Expr.to_mathematica` | [Symbolic Core](../math/symbolic_core.md) |
| Presentation MathML | Export | `interop.to_mathml`, `Expr.to_mathml` | [Symbolic Core](../math/symbolic_core.md) |
| LaTeX | Export | `Expr.to_latex` | [Symbolic Core](../math/symbolic_core.md) |
| SymPy | Import and export | `interop.from_sympy`, `interop.to_sympy` | [Compiled Evaluation](compiled_evaluation.md) |
| Graphviz DOT | Import | `hep.FeynmanGraph.from_dot` | [High-Energy Physics](../physics/hep.md) |
| FeynRules / MadGraph UFO | Import | `hep.Model.from_ufo_dir`, `hep.Model.from_ufo_sources` | [High-Energy Physics](../physics/hep.md) |
| Kira YAML | Export | `hep.IntegralFamily.to_kira_yaml` | [High-Energy Physics](../physics/hep.md) |
| Kira / FIRE reduction tables | Import | `interop.parse_kira_tables`, `interop.parse_fire_tables`, `hep.IbpReductionCache` | [High-Energy Physics](../physics/hep.md) |
| FORM expressions | Import and export | `interop.from_form_expr`, `interop.to_form_expr` | [High-Energy Physics](../physics/hep.md) |
| LHEF 3.0 | Import and export | `interop.read_lhef`, `interop.write_lhef` | [High-Energy Physics](../physics/hep.md) |
| ILDG / SciDAC LIME & XML | Import and export | `interop.LimeRecord`, `interop.decode_lime`, `interop.encode_lime`, `interop.IldgFormat`, `interop.ScidacChecksum` | [QFT & Lattice QCD](../physics/qft.md) |
| USQCD Chroma / QDP++ XML | Import and export | `interop.ChromaConfig.from_xml`, `.to_xml` | [QFT & Lattice QCD](../physics/qft.md) |
| Portable Lattice Operator / Correlator Profile (JSON / XML) | Import and export | `interop.LatticeExchange`, `interop.ExchangeOperator`, `interop.CorrelatorSeries` | [QFT & Lattice QCD](../physics/qft.md) |
| OpenQASM 3.0 / 2.0 | Import both; export 3.0 | `quantum.Circuit.from_openqasm3`, `.to_openqasm3` | [Quantum Physics](../physics/quantum.md) |
| PyZX JSON | Import and export | `quantum.ZxDiagram.from_pyzx_json`, `.to_pyzx_json` | [Quantum Physics](../physics/quantum.md) |
| Stim | Export | `quantum.Circuit.to_stim`, `quantum.StabilizerCode.to_stim` | [Quantum Physics](../physics/quantum.md) |
| SDPA sparse (`.dat-s`): SDPA, MOSEK / Clarabel via conversion | Import and export problems; import SDPA reports | `quantum.SdpProblem.from_sdpa_sparse`, `.to_sdpa_sparse`, `interop.npa_to_sdpa_sparse`, `interop.parse_sdpa_solution` | [Quantum Physics](../physics/quantum.md) |
| SMT-LIB 2: Z3, cvc5 | Import and export problems | `interop.parse_smtlib2`, `interop.export_smtlib2`, `verify.SmtSolver.solve_smtlib2` | [Program Verification](../cs/verification.md) |
| MPS LP: HiGHS, Gurobi, SCIP | Import and export problems | `interop.MpsLinearProgram`, `interop.parse_mps`, `interop.export_mps` | [Sparse AD](sparse_ad.md) |
| SciPy CSR / IPOPT (`cyipopt`) | Numeric matrices and callbacks to external Python tools | `interop.IpoptProblemAdapter`, `.scipy_jacobian_csr` | [Sparse AD](sparse_ad.md) |
| ROS URDF XML | Import | `mechanics.UrdfModel.from_xml`, `.from_file` | [Multibody Mechanics](../engineering/mechanics.md) |
| SPICE (`.cir`) | Import and export | `circuits.Netlist.from_spice`, `.to_spice`, `circuits.SpiceNetlist.to_spice` | [Analog Circuits](../engineering/circuits.md) |
| C99 / Rust source | Export | `sparse_ad.generate_sparse_kernel`, `numerics.CompiledExpr.to_c`, `.to_rust`, `qft.lattice.GaugeForce.to_c`, `.to_rust` | [Sparse AD](sparse_ad.md) · [Compiled Evaluation](compiled_evaluation.md) · [QFT & Lattice QCD](../physics/qft.md) |

## Core Workflows

### Expressions and presentation

Import a Wolfram Language expression, render it, or pass its supported structure to SymPy. The SymPy lines require `sympy` to be installed.

```python
from symrs import interop

expr = interop.parse_mathematica("Sin[x] + 1/3")
wolfram = expr.to_mathematica()
mathml = expr.to_mathml()
latex = expr.to_latex()
converted = interop.to_sympy(expr)
round_trip = interop.from_sympy(converted)
```

### High-energy physics

Import a graph from DOT, or load a generated UFO directory to get a model plus its declaration metadata. Substitute the path to your generated UFO model.

```python
from pathlib import Path
from symrs import hep

graph = hep.FeynmanGraph.from_dot("digraph { A -> B [id=0]; B -> A [id=1]; }")
ufo = hep.Model.from_ufo_dir(Path("MyModel_UFO"))
model = ufo.model
```

Pass the two YAML strings to Kira as `integralfamilies.yaml` and `kinematics.yaml`. The table readers return reduction rules, not a certificate. In this example both formats encode the same tadpole identity; the cache verifies the Kira rule at the displayed specialization.

```python
from symrs import S, hep

family = hep.IntegralFamily.equal_mass_bubble(S("m2"), S("s"))
families_yaml, kinematics_yaml = family.to_kira_yaml("bubble")

kira = hep.parse_kira_tables("{tadpole[2] -> tadpole[1]*((d-2)/2)}", "tadpole")
fire = hep.parse_fire_tables('{{{19, {{7, "(d-2)/2"}}}}, {{19, {0, {2}}}, {7, {0, {1}}}}}', 0)
assert kira == fire
cache = hep.IbpReductionCache()
cache.import_and_verify_tables(hep.IntegralFamily.massive_tadpole(1), kira, specialization={"d": 6})
```

Use the FORM bridge for individual expressions. Use the LHEF reader and writer for nominal event data; substitute your input file path.

```python
from pathlib import Path
from symrs import hep

form = hep.to_form_expr(hep.from_form_expr("(2/3)*p2.p1 + i_*g_(1,mu,p1,5_);"))
init, events = hep.read_lhef(Path("events.lhe").read_text(encoding="utf-8"))
Path("nominal.lhe").write_text(hep.write_lhef(init, events), encoding="utf-8")
```

### Quantum circuits and semidefinite programs

Import a Bell circuit once, then export it as OpenQASM 3, PyZX JSON, or Stim. A stabilizer code can separately emit a two-round Stim memory experiment in logical X or Z basis (`basis="Z"` by default).

```python
from symrs import quantum as q

bell = q.Circuit.from_openqasm3("""OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
h q[0];
cx q[0], q[1];
""")
qasm = bell.to_openqasm3()
zx = q.ZxDiagram.from_pyzx_json(bell.to_zx().to_pyzx_json())
stim = bell.to_stim()
```

Export a Bell-objective NPA relaxation in sparse SDPA format, then load the same problem in SymRS or pass the file to an SDPA-compatible solver. After running SDPA, pass the report text to `q.parse_sdpa_solution(report_text)`.

```python
from pathlib import Path
from symrs import quantum as q

moments = q.NpaMatrix.for_chsh("1+AB")
data = q.npa_to_sdpa_sparse(moments, q.tilted_chsh_terms(0.0))
Path("chsh.dat-s").write_text(data, encoding="utf-8")
problem = q.SdpProblem.from_sdpa_sparse(data)
```

### Verification and optimization

Export a nonlinear real query for Z3 or cvc5. You can also import the assertions or solve the same script in SymRS.

```python
from symrs import interop, verify

script = interop.export_smtlib2([verify.Eq("x^2", 2), verify.Gt("x", 0)])
parsed = interop.parse_smtlib2(script)
assert parsed.logic == "QF_NRA"
assert verify.SmtSolver(backend="nlsat").solve_smtlib2(script).is_sat
```

`interop.export_proof_lean4` accepts two proof representations. Pass a native `verify.ProofCertificate` directly for the same source as `verify.export_lean4`. For a [proof witness](../cs/verification.md#replay-a-proof-witness-in-lean-4) received as JSON, pass the dictionary returned by `interop.parse_proof_witness`. Neither path runs Lean.

```python
from symrs import interop, verify

target = "(x + 1)^2"
sos = verify.decompose_sos(target)
assert sos is not None
certificate = verify.ProofCertificate.from_sos(target, sos)
assert interop.export_proof_lean4(certificate) == verify.export_lean4(certificate)
```

An MPS linear program lists variables as `(name, objective_coefficient, lower, upper)`, using `None` for an unbounded endpoint. Each row gives `(name, sense, rhs, coefficients)`, with zero-based column indices in the sparse coefficients.

```python
from symrs import sparse_ad as ad

lp = ad.MpsLinearProgram("EXAMPLE", [("X", 1.0, 0.0, None)], [("MIN_X", "G", 2.0, [(0, 1.0)])])
mps = ad.export_mps(lp)
assert ad.parse_mps(mps).constraints == lp.constraints
```

For a nonlinear program, use the compiled adapter instead. Pass variable and constraint bounds separately to IPOPT. In this example the single residual is `1 - x <= 0`, so its lower bound is negative infinity and its upper bound is zero.

```python
import cyipopt
from symrs import sparse_ad as ad

nlp = ad.NlpProblem(["x"], "x^2", inequalities=["1 - x"])
callbacks = ad.IpoptProblemAdapter(nlp)
jacobian = callbacks.scipy_jacobian_csr([2.0])  # Requires SciPy.
ipopt = cyipopt.Problem(
    n=1, m=1, problem_obj=callbacks,
    lb=[-10.0], ub=[10.0], cl=[-float("inf")], cu=[0.0],
)
```

### Solver reports

Python represents `SolverProblem` and `SolverSolution` as dictionaries. The `solver` tag selects a HiGHS LP/QP, Clarabel conic QP or IPOPT nonlinear problem. Sparse matrices use zero-based compressed columns. Here the HiGHS model minimizes $x$ subject to $x\ge 2$; `None` means no upper bound.

```python
from symrs import interop

model = {
    "solver": "highs", "col_cost": [1], "col_bounds": [[0, None]],
    "row_bounds": [[2, None]], "Q": None,
    "A": {"m": 1, "n": 1, "colptr": [0, 1], "rowval": [0], "nzval": [1]},
}
problem = interop.parse_solver_problem(interop.export_solver_problem(model))
report = '''{"solver":"highs", "status":"Optimal", "col_value":[2], "row_value":[2],
             "col_dual":[0], "row_dual":[1], "objective_function_value":2}'''
assert interop.parse_solver_solution(problem, report)["col_value"] == [2]
```

The parser checks the solver tag, dimensions and finite values. A report from another model of the same shape can pass. Check feasibility and optimality separately.

### Ordered streams

Keep one encoder and decoder per SYMS stream. Each checksummed binary frame can refer to names and nodes from earlier frames, so decode in transmission order. A rejected frame leaves the dictionary unchanged.

```python
from symrs import S, interop

encoder, decoder = interop.StreamEncoder(), interop.StreamDecoder()
x = S("x")
expr = (x**3 + 1) / x
first = encoder.encode_expr(expr)
second = encoder.encode_expr(expr)
assert len(second) < len(first)
assert decoder.decode_expr(first).conditions == expr.conditions
assert decoder.decode_expr(second) == expr
```

Mix `encode_polynomial` / `decode_polynomial` and `encode_proof` / `decode_proof` on the same stream. The proof methods exchange validated `ProofWitness` JSON text. For a mapping, call `export_proof_witness` before framing and `parse_proof_witness` after decoding. See [Lean 4 replay](../cs/verification.md#replay-a-proof-witness-in-lean-4) for `export_proof_lean4`.

### Robotics, circuits, and native code

Load URDF from an XML string or a UTF-8 file. A nonbranching robot can be converted to an exact fixed-base serial chain.

```python
from symrs import mechanics

robot = mechanics.UrdfModel.from_xml("""<robot name="hinge">
  <link name="base"/><link name="tip"/>
  <joint name="q" type="continuous">
    <parent link="base"/><child link="tip"/><axis xyz="0 0 1"/>
  </joint>
</robot>""")
chain = robot.to_serial_chain()
assert chain.coordinate_names == ["q"]
pose = chain.forward_kinematics([0])
```

Import an RC deck, evaluate its exact Laplace-domain transfer, and write a named-node deck again.

```python
from symrs import circuits

deck = circuits.Netlist.from_spice("""RC low-pass
Vin in 0 DC 1
R1 in out 2k
C1 out 0 500n
.END
""")
gain = deck.netlist.transfer_function(
    deck.source("Vin"), circuits.Probe.voltage(deck.node("out"), deck.node("0"))
)
spice = deck.to_spice()
```

Generate standalone native code for a sparse Jacobian. Every symbol used by the stored entries must have a runtime input, even if it is not a differentiation variable. For scalar evaluation without sparsity metadata, compile an expression with `Expr.compile(variables)`, then call `CompiledExpr.to_c(fn_name)` or `.to_rust(fn_name)`.

```python
from symrs import sparse_ad as ad

jacobian = ad.sparse_jacobian(["a*x*y"], ["x", "y"])
inputs = ["x", "y", "a"]
c99 = ad.generate_sparse_kernel(jacobian, inputs, "scaled_jac", storage="coo")
rust = ad.generate_sparse_kernel(jacobian, inputs, "scaled_jac", language="rust")
```

### Lattice QCD formats

Package and inspect ILDG/SciDAC LIME binary records, `ildg-format` and `scidac-checksum` XML headers, USQCD Chroma input configurations, and portable JSON/XML operator-correlator bundles.

```python
from symrs import interop

fmt = interop.IldgFormat(64, (16, 16, 16, 32))
blob = interop.encode_lime([interop.LimeRecord("ildg-format", fmt.to_xml().encode())])
records = interop.decode_lime(blob)
assert interop.IldgFormat.from_xml(records[0].payload.decode()) == fmt
```

## Guarantees & Format Boundaries

??? info "Expressions, Graphviz DOT, and UFO"

    Mathematica input is parsed as symbolic expressions, not executed in a Wolfram kernel. MathML is presentation output, not an input format; LaTeX is also export-only. SymPy conversion is structural for the supported nodes, not a fallback from unrecognized objects to printed text.

    Graphviz input uses the Feynman-graph DOT subset, with edge `id` attributes fixing denominator order; it is not a general graph visualization API. UFO import reads the supported tree-level declarations without importing or executing Python from the directory. It does not evaluate arbitrary UFO Python or reproduce a complete MadGraph run.

??? info "Kira, FIRE, FORM, and LHEF"

    `import_external_tables(..., specialization=None)` checks the reductions’ admissible structure but **does not certify their identities**. `import_and_verify_tables(..., bounds=(5, 2), specialization=None)` proves all supplied rules in the exact row span of the generated IBP system before inserting them. The proof is for the selected family, seed bounds, and specialization. A failed proof leaves the cache unchanged; a valid identity may need a larger seed window.

    FORM I/O is for supported expression fragments, including exact coefficients and selected tensor and Dirac notation, not arbitrary scripts. LHEF I/O handles version 3.0 nominal initialization and individual event records. Well-formed extension metadata such as alternate weights is not retained; grouped events are rejected.

??? info "OpenQASM, PyZX, and Stim"

    OpenQASM import is for straight-line unitary circuits: the supported 3.0/3.1 subset and the legacy 2.0 subset, including `qreg` and `qelib1.inc`. Export emits 3.0. Supported angles and global phase are represented symbolically; measurements, classical control flow, and custom gate definitions are outside the subset. Source register names and unused declarations are not retained.

    PyZX JSON exchanges the supported ZX graph representation and scalar data, not arbitrary PyZX objects or annotations. Stim circuit export accepts exact Clifford operations and disregards global phase; non-Clifford rotations are rejected.

??? info "SDPA sparse problems and reports"

    Sparse SDPA transports numeric SDP problem data. Use a solver that reads SDPA data or a converter to the solver’s own conic API; SymRS is not a direct MOSEK or Clarabel binding. The report parser accepts native SDPA reports with `phase.value = pdOPT` and translates primal/dual witnesses and objective signs into the SymRS minimization convention. It does not certify external solutions. For a Bell maximization exported via `npa_to_sdpa_sparse`, negate the SymRS minimization objective to recover the Bell value.

??? info "SMT-LIB 2, MPS, and numeric callbacks"

    SMT-LIB 2 handles one exact, non-incremental problem with real and Boolean terms: `QF_NRA` by default or `QF_LRA` for linear problems. Exact rational coefficients are supported; division requires a nonzero constant divisor. `export_smtlib2(..., include_get_model=False)` omits a model request by default. Import reads problem scripts, not Z3 or cvc5 model output.

    MPS is continuous linear **minimization**, with `L`, `E`, and `G` rows, variable bounds, and an objective offset. Import reads fixed or free MPS; export writes free MPS. Integer columns and maximization records are outside the subset.

    `IpoptProblemAdapter(problem, *, parameters=None)` preserves decision declaration order and original residual signs. Equalities come first (`cl = cu = 0`), then inequalities (`cl = -inf, cu = 0`). Jacobian entries are in structural row-major order; Hessian entries use only the lower triangle. The adapter does not import `cyipopt`; the CSR helper imports SciPy on demand.

??? info "URDF, SPICE, and generated code"

    URDF uses a strict UTF-8 XML 1.0 subset. Expand xacro before importing; the parser does not resolve DTDs, custom entities, or mesh resources. Fixed, revolute, continuous, and prismatic joints are supported; mimic joints are not. Tree import accepts branches, but `to_serial_chain()` requires a single nonbranching chain. Revolute and prismatic joints require `<limit>` with explicit `lower` and `upper` attributes (`lower <= upper`). The bounds are metadata, not enforced motion constraints.

    SPICE I/O covers linear circuits for exact Laplace-domain modified nodal analysis, not a general SPICE simulator. Supported decks include passive RLC elements, independent and linear controlled sources, and scalar `.param` expressions; device models, subcircuits, and transient analysis directives are outside the subset. `SpiceNetlist.to_spice(title=None)` keeps the imported title by default; `Netlist.to_spice(title)` requires one.

    Generated C99 and Rust kernels are numeric source, not a compiled binary or an exact symbolic evaluator. Sparse kernels default to `language="c99"` and `storage="csr"`; specify `storage="coo"` to emit coordinate metadata instead.

## Runnable Demo

Run the standalone end-to-end interoperability showcase (zero external solver binaries required) from the repository root:

```sh
uv run python demos/interop_external_solvers.py
```

See [demos/interop_external_solvers.py](../../demos/interop_external_solvers.py) for working examples of Kira/FIRE/FORM/LHEF, OpenQASM/PyZX/Stim/SDPA, SMT-LIB 2/MPS/IPOPT callbacks, and URDF/SPICE round-trips.
