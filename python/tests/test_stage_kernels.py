"""Staged AD, weak-form assembly, local DAE charts and Lie group kernels."""

import pytest
from symrs import E
from symrs import mechanics as m
from symrs import sparse_ad as ad


def test_stage_program_broadcast_and_horizon_independent_compilation():
    def compile_loop(n):
        return ad.StageProgram.compile(["x", "p"], ["p*x", "x**2"], [(1, 1), (0, 0)], n)

    small = compile_loop(3)
    assert (small.input_len, small.output_len) == (4, 6)
    assert small.evaluate([10, 1, 2, 3]) == [10, 1, 20, 4, 30, 9]
    for n in (100, 1_000_000):
        large = compile_loop(n)
        assert large.instruction_count == small.instruction_count
        assert large.scratch_len == small.scratch_len
        assert large.output_len == 2 * n
    assert "int scaled(" in small.emit_c("scaled")
    assert "pub fn scaled(" in small.emit_rust("scaled")
    assert "StageProgram" in small._repr_html_() and r"\to" in small._repr_latex_()
    with pytest.raises(ValueError, match="input"):
        small.evaluate([1, 2])


def test_stage_map_overlapping_windows_and_broadcast_parameter():
    stage = ad.StageMap(
        ["x", "y", "p"], ["p*(x-y)**2"], [(0, 1), (1, 1), (3, 0)], stages=2, decisions=3
    )
    point = [1, 2, 4, 3]
    assert stage.compile().evaluate(point) == [3, 12]
    assert len(stage.local_outputs) == 1
    assert "StageMap" in stage._repr_html_() and "y_k" in stage._repr_latex_()
    jacobian, hessian = stage.jacobian(), stage.hessian()
    del stage
    assert jacobian.local.pattern.shape == (1, 2)
    assert jacobian.compile().evaluate(point) == [-6, 6, -12, 12]
    plan = hessian.scatter_plan()
    assert plan.pattern.shape == (3, 3)
    assert plan.pattern.row_offsets == [0, 2, 5, 7]
    assert plan.scatter(hessian.compile().evaluate(point)) == [6, -6, -6, 12, -6, -6, 6]
    with pytest.raises(ValueError, match="crosses"):
        ad.StageMap(["x"], ["x"], [(0, 1)], 2, 1)


def test_shared_stage_array_operations():
    matrix = ad.StageArray([[0, 2], ["x", 0]])
    product = matrix @ ad.StageArray([[3], [4]])
    assert product.shape == (2, 1)
    assert (product + product).sum().expressions() == [E("16 + 6*x")]
    mapped = ad.StageMap(["x"], matrix.apply("cos"), [(0, 1)], 1, 1)
    assert mapped.compile().evaluate([0]) == pytest.approx([1, -0.4161468365471424, 1, 1])
    with pytest.raises(ValueError, match="scalar"):
        mapped.hessian()


def test_reusable_diffusion_assembly_and_boundary_conditions():
    mesh = ad.SimplexMesh([[0], [1], [3]], [[0, 1], [2, 1]])
    assert "SimplexMesh" in mesh._repr_html_() and "mathcal" in mesh._repr_latex_()
    form = ad.WeakForm(1, [((0, 0), (0, 0), "k")], [(0, "x")])
    plan = ad.FemAssembly.compile(mesh, ["x"], form)
    del mesh
    assert plan.parameters == ["k"]
    assert plan.kernel.instruction_count > 0
    assert "FemAssembly" in plan._repr_html_() and r"\sum" in plan._repr_latex_()
    for k in (1, 2, 4):
        system = plan.assemble([k], dirichlet=[(0, 3)], neumann=[([2], 0, 1)])
        assert system.pattern.row_offsets == [0, 1, 3, 5]
        assert system.values == pytest.approx([1, 1.5 * k, -0.5 * k, -0.5 * k, 0.5 * k])
        assert system.rhs == pytest.approx([3, 2 + 3 * k, 10 / 3])
        assert system.residual([3, 4, 6]) == pytest.approx([0, -2, k - 10 / 3])
    with pytest.raises(ValueError, match="parameters"):
        plan.assemble()
    with pytest.raises(ValueError, match="exterior"):
        plan.assemble([1], neumann=[([1], 0, 1)])


def test_quadratic_triangles_share_the_midpoint_of_a_common_edge():
    mesh = ad.SimplexMesh([[0, 0], [1, 0], [0, 1], [1, 1]], [[0, 1, 2], [3, 2, 1]], order=2)
    assert len(mesh.nodes) == 9
    assert mesh.cells[0][5] == mesh.cells[1][5]
    assert mesh.nodes[mesh.cells[0][5]] == [0.5, 0.5]


def test_pendulum_reduction_at_a_regular_reference_point():
    dae = m.DaeSystem(
        ["ddx + lam*x", "ddy + lam*y + 1", "x*x + y*y - 4"],
        [["x", "dx", "ddx"], ["y", "dy", "ddy"], ["lam"]],
    )
    point = {"x": 0.0, "y": 2.0, "dx": 3.0}
    chart = dae.reduce_at(point)
    assert (chart.structural_index, chart.reduced_index) == (3, 1)
    assert chart.state_derivatives == [("x", "dx"), ("dx", "ddx")]
    assert chart.solve(point)["ddy"] == pytest.approx(-4.5)
    assert "ddy" not in point
    assert dae.reduce().structural_index == chart.structural_index
    assert "DaeSystem" in dae._repr_html_() and "dot" in dae._repr_latex_()
    assert "IndexOneDae" in chart._repr_html_() and "ind" in chart._repr_latex_()
    with pytest.raises(ValueError, match="full-rank"):
        dae.reduce_at({})


def test_aliased_rate_solve_accepts_symbol_keys():
    point = {E("x"): 1.25}
    chart = m.DaeSystem(["dx + 3*x"], [["x", "dx"]]).reduce_at(point)
    assert chart.aliases == {"dx": E("-3*x")}
    assert chart.unknowns == chart.residuals == []
    assert chart.solve(point) == {"dx": -3.75, "x": 1.25}


@pytest.mark.parametrize("group", [m.LieGroup.So3, m.LieGroup.Se3, m.LieGroup.UnitQuaternion])
def test_lie_exp_log_round_trip_and_right_jacobian(group):
    n, width = group.tangent_dimension, group.storage_dimension
    tangent = [0.2, 0.1, -0.3, 0.7, -0.5, 0.1][:n]
    exp = group.exp(stages=2)
    pose = exp.evaluate([0] * n + tangent)
    stride = width + n * n
    assert len(pose) == 2 * stride
    assert pose[width:stride] == pytest.approx([int(i == j) for i in range(n) for j in range(n)])
    recovered = group.log().evaluate(pose[stride : stride + width])
    assert recovered[:n] == pytest.approx(tangent, abs=1e-12)
    assert "LieGroup" in group._repr_html_() and group._repr_latex_().startswith("$")


def test_quaternion_linearization_holds_parameters_fixed():
    group = m.LieGroup.UnitQuaternion
    program = group.linearize(["w", "x", "y", "z", "p"], ["p*x+y"])
    assert program.evaluate([1, 0, 0, 0, 6]) == [0, 3, 0.5, 0]
    assert "pub fn quat(" in program.emit_rust("quat")
    with pytest.raises(ValueError, match="missing group coordinates"):
        group.linearize(["w"], ["w"])
