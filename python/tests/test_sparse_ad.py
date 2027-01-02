from symrs import E
from symrs import sparse_ad as ad


def test_sparse_ad_colors_entries_kkt_and_both_code_generators():
    coordinates = ["x", E("y"), "z"]
    equations = ["x*y", "y*z"]
    pattern = ad.jacobian_pattern(equations, coordinates)
    assert pattern.shape == (2, 3)
    assert pattern.row_offsets == [0, 2, 4]
    assert pattern.column_indices == [0, 1, 1, 2]
    colors = ad.color_columns(pattern)
    assert colors[0] == colors[2] != colors[1]
    jacobian = ad.sparse_jacobian(equations, coordinates)
    assert jacobian.values == [E("y"), E("x"), E("z"), E("y")]

    hessian = ad.sparse_hessian("x*y + y*z", coordinates)
    assert hessian.values == [E(1)] * 4
    assert len(set(ad.star_color_hessian(hessian.pattern))) == 2
    c_source = ad.generate_sparse_kernel(jacobian, coordinates, "demo_jac", language="c99")
    rust_source = ad.generate_sparse_kernel(
        jacobian, coordinates, "demo_jac", language="rust", storage="coo"
    )
    assert "int symrs_sparse_demo_jac_values(" in c_source
    assert "pub mod symrs_sparse_demo_jac" in rust_source and "pub fn values(" in rust_source

    kkt = ad.NlpProblem(["x"], "x**2", inequalities=["1-x"]).kkt_system(
        inequality_multipliers=["mu"]
    )
    assert kkt.residuals == [E("2*x-mu"), E("mu*(1-x)")]
    assert kkt.inequalities == [E("1-x")]
    assert kkt.lagrangian_hessian().values == [E(2)]
