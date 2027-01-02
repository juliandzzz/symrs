"""End-to-end AMO and optics tests through the public Python facade."""

from __future__ import annotations

from fractions import Fraction
from importlib import import_module
from math import erf, pi, sqrt

import pytest
from symrs import Expr, Symbol, func, im, simplify
from symrs import pi as sr_pi
from symrs.amo_optics import amo, optics, qoptics


def test_amo_optics_namespaces_are_importable() -> None:
    assert import_module("symrs.amo_optics.qoptics") is qoptics
    assert import_module("symrs.amo_optics.amo") is amo
    assert import_module("symrs.amo_optics.optics") is optics


def test_weyl_product_commutator_and_hamiltonian_flow() -> None:
    plane = qoptics.PhasePlane("x", Expr("p"))
    x, p = plane.coordinates
    commutator = plane.commutator(x, p, hbar=Fraction(1, 2))
    assert im(commutator) == Fraction(1, 2)
    assert (plane.star("x", "p", "1/2") - plane.star(p, x, "1/2")).expand() == commutator
    assert plane.bracket(x, p, hbar=0) == 1

    flow = plane.hamiltonian_flow("x**2 / 2")
    assert flow.order == 1
    assert dict(flow.terms) == {(0, 1): x}
    assert flow.apply(p) == x
    assert flow.truncated(0).apply(p).is_zero()


def test_single_photon_wigner_husimi_and_delta_expansion() -> None:
    photon = qoptics.SingleModeState.fock(1)
    assert photon.husimi_q(0, 0).is_zero()
    witness = photon.wigner_negativity()
    assert witness is not None
    assert witness.point == (0, 0)
    assert witness.value == photon.wigner(*witness.point)
    assert witness.value.without_conditions().evalf({}) == pytest.approx(-1 / pi)

    p = photon.glauber_p()
    delta = p.delta_expansion()
    assert delta is not None
    assert delta.center == (0, 0)
    assert delta.laplacian_weights == [Fraction(1), Fraction(1, 2)]
    assert p.characteristic(1, 0) == Fraction(1, 2)


def test_coherent_squeezed_and_cat_distribution_limits() -> None:
    coherent = qoptics.SingleModeState.coherent(["1/2", -2])
    atom = coherent.glauber_p().delta_expansion()
    assert atom is not None
    assert atom.center == (Fraction(1, 2), -2)
    assert coherent.wigner(*atom.center).without_conditions().evalf({}) == pytest.approx(
        1 / pi
    )
    assert coherent.husimi_q(*atom.center).without_conditions().evalf({}) == pytest.approx(
        1 / (2 * pi)
    )
    assert coherent.wigner_negativity() is None

    squeezed = qoptics.SingleModeState.squeezed_vacuum("1/2", 0)
    assert squeezed.glauber_p().delta_expansion() is None
    assert squeezed.glauber_p().characteristic(0, 0) == 1
    assert squeezed.wigner_negativity() is None

    vacuum = qoptics.SingleModeState.fock(0)
    even = qoptics.SingleModeState.cat([0, 0], qoptics.CatParity.Even)
    assert even.husimi_q("x", "p") == vacuum.husimi_q("x", "p")
    odd = qoptics.SingleModeState.cat([1, 0], qoptics.CatParity.Odd)
    assert odd.glauber_p().delta_expansion() is None
    assert odd.wigner(0, 0).without_conditions().evalf({}) == pytest.approx(-1 / pi)


def test_gaussian_symplectic_evolution_preserves_pure_vacuum_invariants() -> None:
    assert qoptics.symplectic_form(1) == [[0, 1], [-1, 0]]
    assert qoptics.phase_shift(0).matrix == [[1, 0], [0, 1]]
    assert qoptics.beam_splitter(0).modes == 2
    assert qoptics.single_mode_squeezing(0).embed(2, [1]).modes == 2
    vacuum = qoptics.Covariance.vacuum(2)
    assert vacuum.matrix[0][0] == Fraction(1, 2)
    transformed = vacuum.transformed(qoptics.two_mode_squeezing(Fraction(1, 2)))
    assert transformed.modes == 2
    assert transformed.uncertainty() is True
    assert transformed.purity() == 1
    spectrum = transformed.williamson_spectrum()
    assert spectrum.eigenvalues == [Fraction(1, 2), Fraction(1, 2)]
    assert spectrum.squared_polynomial is None
    assert qoptics.tmsv_log_negativity("-3/2") == 3


def test_gaussian_spectrum_can_be_returned_as_polynomial() -> None:
    spectrum = qoptics.Covariance.vacuum(3).williamson_spectrum()
    assert spectrum.eigenvalues is None
    assert spectrum.squared_polynomial == [1, Fraction(-3, 4), Fraction(3, 16), Fraction(-1, 64)]

    nonphysical = qoptics.Covariance([["1/4", 0], [0, "1/4"]])
    assert nonphysical.uncertainty() is False
    with pytest.raises(ValueError, match="quantum uncertainty"):
        nonphysical.purity()


def test_driven_cavity_transport_jaynes_cummings_and_hom() -> None:
    plane = qoptics.PhasePlane("x", "p")
    cavity = qoptics.DrivenCavity(1, 2, 0, (0, 0))
    assert cavity.susceptibility(1) == 1
    assert cavity.reflection(1, external_loss=2) == -1
    assert cavity.kerr_wigner(plane, 2).order == 3
    assert cavity.kerr_fokker_planck(plane, 2).order == 2

    lossless = qoptics.DrivenCavity(0, 0, 0, [0, 0])
    jc = lossless.jaynes_cummings(plane, atomic_detuning=3, coupling=1)
    assert jc.generator(qoptics.PauliComponent.X, qoptics.PauliComponent.Y).apply(1) == -3
    components = jc.apply([0, 1, 0, 0])
    assert components[:3] == [0, 0, 3]
    assert components[3].evalf({Expr("p"): 1}) == pytest.approx(sqrt(2))
    assert qoptics.hong_ou_mandel_coincidence([Fraction(3, 5), "4/5"]).is_zero()


def test_quantum_optics_rejects_invalid_coordinates_states_and_rates() -> None:
    with pytest.raises(ValueError, match="distinct symbols"):
        qoptics.PhasePlane("x", "x")
    with pytest.raises(TypeError, match="symbol expression"):
        qoptics.PhasePlane(Expr("x + 1"), "p")
    assert qoptics.PhasePlane("x", "p").bracket("sin(x)", "p") == Expr("cos(x)")
    with pytest.raises(ValueError, match="not polynomial"):
        qoptics.PhasePlane("x", "p").bracket("sin(x)", "cos(p)")
    with pytest.raises(ValueError, match="nonzero displacement"):
        qoptics.SingleModeState.cat([0, 0], qoptics.CatParity.Odd)
    with pytest.raises(ValueError, match="nonzero even square"):
        qoptics.Covariance([[1]])
    with pytest.raises(ValueError, match="nonnegative"):
        qoptics.DrivenCavity(0, -1, 0, [0, 0])


def test_wigner_symbols_and_reduced_matrix_elements() -> None:
    zero_row = [0, 0, 0]
    assert amo.wigner_3j(zero_row, zero_row) == 1
    assert amo.wigner_6j([zero_row] * 2) == 1
    assert amo.wigner_9j([zero_row] * 3) == 1

    bra, ket = amo.MagneticState(2, 2), amo.MagneticState(0, 0)
    assert (bra.twice_j, bra.twice_m) == (2, 2)
    coefficient = amo.wigner_eckart_coefficient(bra, 2, 2, ket)
    assert coefficient.evalf({}) == pytest.approx(1 / sqrt(3))
    assert amo.wigner_eckart_coefficient(bra, 2, 0, ket).is_zero()
    assert amo.tensor_selection_allows(bra, 2, 2, ket)
    assert amo.multipole_selection_allows(
        (bra, amo.Parity.Odd), amo.Multipole.electric(1), 2, (ket, amo.Parity.Even)
    )

    singlet = amo.CoupledMomentum((1, 1), 0)
    triplet = amo.CoupledMomentum((1, 1), 2)
    first = amo.recouple_first_factor(triplet, 2, singlet)
    product = amo.recouple_tensor_product(triplet, (2, 0), 2, singlet)
    assert first.evalf({}) == pytest.approx(1 / sqrt(2))
    assert product.evalf({}) == pytest.approx(0.5)
    assert amo.lande_g(singlet, [1, 2]) is None
    assert amo.lande_g(amo.CoupledMomentum([2, 1], 3), [1, "2"]) == Fraction(4, 3)
    assert amo.zeeman_shift(amo.MagneticState(3, -3), Fraction(4, 3), 1, 1) == -2


def test_molecular_character_projection_and_water_salcs() -> None:
    table = amo.PointGroup.C2v.table()
    assert table.order == 4
    assert table.classes[0] == ("E", 1)
    assert table.irrep("unknown") is None
    decomp = table.decompose([2, 0, 0, 2])
    assert [(irrep.label, multiplicity) for irrep, multiplicity in decomp] == [("A1", 1), ("B2", 1)]

    positive = amo.Sign.Positive
    identity = amo.SignedPermutation([(0, positive), (1, positive)])
    swap = amo.SignedPermutation([(1, positive), (0, positive)])
    actions = [[identity], [swap], [swap], [identity]]
    assert table.project_basis_vector(actions, "A1", seed=0) == [Fraction(1, 2), Fraction(1, 2)]
    assert table.salc_basis(actions, "B2") == [[Fraction(1), Fraction(-1)]]
    assert table.salc_basis(actions, "A2") == []
    assert table.vibrational_activity("B2") == (True, True)
    modes = table.vibrational_modes([3, 1, 1, 3])
    assert [(mode.irrep.label, mode.multiplicity) for mode in modes] == [("A1", 2), ("B2", 1)]
    assert all(mode.infrared and mode.raman for mode in modes)


def test_boys_functions_and_unnormalized_cartesian_gaussian_integrals() -> None:
    assert amo.boys_expr(2, 0) == Fraction(1, 5)
    assert amo.boys_derivative(2, Expr(0)) == Fraction(-1, 7)
    assert amo.boys_recurrence_rhs(2, "0").is_zero()
    assert amo.boys_table_f64(2, 0) == pytest.approx([1, 1 / 3, 1 / 5])
    assert amo.boys_expr(0, 1) == Fraction(1, 2) * func("erf", 1) * func("sqrt", sr_pi)
    assert sqrt(pi) * erf(1) / 2 == pytest.approx(amo.boys_f64(0, 1))

    s = amo.CartesianGaussian("1", [Fraction(0), Expr(0), "0"])
    px = amo.CartesianGaussian(1, (0, 0, 0), powers=(1, 0, 0))
    assert isinstance(s.exponent, Fraction)
    assert s.center == (Fraction(0),) * 3
    assert px.powers == (1, 0, 0)
    assert amo.overlap_exact(s, px).is_zero()
    overlap = amo.overlap_exact(s, s).evalf({})
    assert overlap == pytest.approx((pi / 2) ** 1.5)
    assert s.normalization_exact().without_conditions() == (
        Expr(2) ** Fraction(3, 4) * sr_pi ** Fraction(-3, 4)
    ).without_conditions()
    assert amo.kinetic_exact(s, s).evalf({}) == pytest.approx(1.5 * overlap)
    assert amo.nuclear_attraction_exact(s, s, [0, 0, 0], 1) == -sr_pi
    assert amo.electron_repulsion_exact(s, s, s, s).evalf({}) == pytest.approx(pi**2.5 / 4)
def test_amo_validation_keeps_type_and_domain_failures_distinct() -> None:
    with pytest.raises(ValueError, match="incompatible"):
        amo.MagneticState(1, 0)
    with pytest.raises(ValueError, match="cannot couple"):
        amo.CoupledMomentum([1, 1], 4)
    with pytest.raises(ValueError, match="expected 4 conjugacy classes"):
        amo.PointGroup.C2v.table().salc_basis([], "A1")
    with pytest.raises(ValueError, match="strictly positive"):
        amo.CartesianGaussian(0, [0, 0, 0])
    alpha = Symbol("alpha", positive=True)
    symbolic_s = amo.CartesianGaussian(alpha, [0, 0, 0])
    assert isinstance(symbolic_s.exponent, Expr)
    assert symbolic_s.exponent.without_conditions() == alpha.without_conditions()
    with pytest.raises(ValueError, match="strictly positive"):
        amo.CartesianGaussian("alpha", [0, 0, 0])
    with pytest.raises(TypeError, match="exact rational constant"):
        amo.CartesianGaussian(1, ["a", 0, 0])
    with pytest.raises(ValueError, match="nonnegative"):
        amo.boys_f64(0, -0.5)


def test_vector_spherical_harmonic_gram_and_differential_identities() -> None:
    harmonic = optics.SphericalHarmonic(1, 0)
    radial, poloidal, toroidal = (
        optics.VectorFamily.Radial,
        optics.VectorFamily.Poloidal,
        optics.VectorFamily.Toroidal,
    )
    assert harmonic.quantum_numbers == (1, 0)
    assert harmonic.angular_eigenvalue == 2
    assert harmonic.inner_product(radial, harmonic, radial) == 1
    assert harmonic.inner_product(poloidal, harmonic, poloidal) == 2
    assert harmonic.inner_product(poloidal, harmonic, toroidal) == 0
    assert harmonic.vector(radial, 0, 0) == (harmonic.scalar(0, 0), 0, 0)
    assert harmonic.divergence(radial, 2, 4, 4) == 8
    assert harmonic.divergence(toroidal, 2, 4, 4).is_zero()
    assert harmonic.curl(radial, 2, 4, 4) == (0, 0, -2)


def test_mie_no_contrast_and_exact_rayleigh_efficiency() -> None:
    assert tuple(e.simplify() for e in optics.riccati_bessel(0, 0).regular) == (0, 1)
    assert tuple(e.simplify() for e in optics.riccati_bessel(0, 0).irregular) == (-1, 0)
    mode = optics.mie_multipole(1, "x", 1, 1)
    assert mode.electric.is_zero() and mode.magnetic.is_zero()
    dipoles = optics.rayleigh_dipoles(1, 2, 1)
    assert im(dipoles.electric) == Fraction(-1, 3)
    assert im(dipoles.magnetic) == Fraction(-1, 15)
    assert optics.rayleigh_scattering_efficiency("1/2", 2, 1).without_conditions() == Fraction(
        1, 24
    )
    theorem = optics.lossless_optical_theorem(2, Fraction(1, 2), 1, 1)
    assert theorem.efficiency.is_zero()
    assert all(part.is_zero() for part in theorem.forward_amplitude)
    efficiencies = optics.mie_efficiencies(1, "1/2", 1, 1)
    assert all(area.is_zero() for area in efficiencies.cross_sections(2))


def test_anisotropic_fresnel_dispersion_and_chiral_indices() -> None:
    epsilon = [[4, 0, 0], [0, 4, 0], [0, 0, 9]]
    inverse_mu = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    n = [2, 0, 0]
    assert optics.fresnel_matrix(epsilon, inverse_mu, n) == [[4, 0, 0], [0, 0, 0], [0, 0, 5]]
    assert optics.fresnel_determinant(epsilon, inverse_mu, n).is_zero()
    sheets = optics.uniaxial_sheets(4, 9, 1, n)
    assert sheets.ordinary.is_zero() and sheets.extraordinary == -20
    assert tuple(
        simplify(e, full=True).without_conditions() for e in optics.uniaxial_indices(4, 9, 1, 0)
    ) == (2, 2)
    medium = optics.BiIsotropic(4, 1, 0, "1/2")
    for helicity, expected in [
        (optics.Helicity.Positive, Fraction(5, 2)),
        (optics.Helicity.Negative, Fraction(3, 2)),
    ]:
        assert medium.refractive_index(helicity) == expected
        assert medium.dispersion(expected, helicity).is_zero()


def test_zernike_aberrations_preserve_exact_coefficients_and_norm() -> None:
    defocus = optics.ZernikeMode(2, 0)
    assert defocus.azimuthal_order == 0
    assert defocus.radial.coefficients == [(2, 2), (0, -1)]
    assert defocus.radial.evaluate("1/2") == Fraction(-1, 2)
    assert defocus.radial.inner_product(defocus.radial) == Fraction(1, 6)
    assert defocus.to_expr(1, "theta") == 1
    assert defocus.disk_inner_product(optics.ZernikeMode(0, 0)).is_zero()
    assert defocus.disk_inner_product(defocus).eval_f64({}) == pytest.approx(pi / 3)


def test_jones_and_mueller_agree_on_polarization() -> None:
    x = optics.ComplexExpr.from_real(1)
    y = optics.ComplexExpr(0, 1)
    input_field = (x, y)
    input_stokes = optics.PurePolarizationCertificate(input_field).stokes()
    assert input_stokes.components == (2, 0, 0, 2)

    polarizer = optics.JonesMatrix.linear_polarizer(0)
    output = polarizer.apply(input_field)
    assert (output[0].real, output[1].imaginary) == (1, 0)
    assert polarizer.to_mueller().entries[0] == [Fraction(1, 2), Fraction(1, 2), 0, 0]
    predicted = polarizer.to_mueller().apply(input_stokes)
    certificate = optics.PurePolarizationCertificate(output)
    assert predicted.components == (1, 1, 0, 0)
    assert certificate.verify_stokes(predicted) is True
    assert certificate.degree_of_polarization() == 1


def test_abcd_composition_and_gaussian_upper_half_plane() -> None:
    space = optics.AbcdMatrix.free_space(1)
    lens = optics.AbcdMatrix.thin_lens(2)
    system = space.then(lens)
    assert system.determinant() == 1
    assert system.entries == [[1, 1], [Fraction(-1, 2), Fraction(1, 2)]]
    ray = system.propagate_ray(optics.Ray(1, 1))
    assert (ray.height, ray.angle) == (2, 0)
    beam = optics.GaussianQ(0, 2)
    assert space.propagate_q(beam).parts == (1, 2)
    assert lens.propagate_q(beam).parts == (-1, 1)


def test_optics_rejects_invalid_modes_and_singular_parameters() -> None:
    with pytest.raises(ValueError, match="order 2 is out of range for degree 1"):
        optics.SphericalHarmonic(1, 2)
    with pytest.raises(ValueError, match="Zernike indices"):
        optics.ZernikeRadial(2, 1)
    with pytest.raises(ValueError, match="order must be at least one"):
        optics.mie_multipole(0, 1, 1, 1)
    with pytest.raises(ValueError, match="positive real size"):
        optics.mie_efficiencies(1, -1, 1, 1)
    with pytest.raises(ValueError, match="positive imaginary part"):
        optics.GaussianQ(0, 0)
    with pytest.raises(ValueError):
        optics.AbcdMatrix.thin_lens(0)
    zero = optics.ComplexExpr.from_real(0)
    with pytest.raises(ValueError, match="zero intensity"):
        optics.PurePolarizationCertificate([zero, zero]).degree_of_polarization()
