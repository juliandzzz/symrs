"""End-to-end checks for black-hole, binary, and cosmological perturbations."""

from __future__ import annotations

from collections.abc import Iterator
from fractions import Fraction
from importlib import import_module
from itertools import permutations
from typing import cast

import pytest
from symrs import Expr, I, pi, symbols
from symrs.gravity import bhpt, cosmology, pn_eft


def test_gravity_namespaces_are_importable() -> None:
    assert import_module("symrs.gravity.bhpt") is bhpt
    assert import_module("symrs.gravity.pn_eft") is pn_eft
    assert import_module("symrs.gravity.cosmology") is cosmology
    assert bhpt.SecondOrderOde is cosmology.SecondOrderOde


@pytest.mark.parametrize(
    "spin, expected", [(0, Fraction(20, 81)), (1, Fraction(2, 9)), (2, Fraction(4, 27))]
)
def test_regge_wheeler_potential_at_photon_sphere(spin: int, expected: Fraction) -> None:
    assert bhpt.regge_wheeler("3", Expr(1), Fraction(2), spin=spin) == expected


def test_schwarzschild_master_odes_use_tortoise_derivatives() -> None:
    assert bhpt.zerilli(3, 1, 2) == Fraction(110, 729)
    axial = bhpt.regge_wheeler_ode(3, 1, 2, Fraction(1, 2))
    polar = bhpt.zerilli_ode(3, 1, 2, "1/2")
    assert (axial.second, axial.first) == (1, 0)
    assert axial.value == Fraction(1, 4) - Fraction(4, 27)
    assert polar.residual(2, "slope", -1) == 2 * (Fraction(1, 4) - Fraction(110, 729)) - 1


def test_darboux_intertwiner_and_algebraically_special_frequency() -> None:
    r, u, du, omega_squared = symbols("r u du omega_squared")
    pair = bhpt.DarbouxPair(r, 1, 2)
    assert pair.certify()
    assert pair.beta == -4
    assert pair.regge_wheeler == bhpt.regge_wheeler(r, 1, 2)
    assert pair.zerilli == bhpt.zerilli(r, 1, 2)
    assert pair.reflection_phase(0) == 1

    polar = pair.axial_to_polar(u, du)
    d_w_star = (1 - 2 / r) * pair.superpotential.diff(r)
    d_polar = (pair.regge_wheeler - omega_squared) * u + d_w_star * u + pair.superpotential * du
    recovered = pair.polar_to_axial(polar, d_polar, omega_squared)
    assert (recovered - u).cancel(conditions=False) == 0

    with pytest.raises(ValueError):
        pair.polar_to_axial(polar, d_polar, pair.beta)
    with pytest.raises(ValueError, match="independent of radial coordinate"):
        bhpt.DarbouxPair("r", "r", 2)


def test_teukolsky_kerr_angular_and_radial_normalizations() -> None:
    mode = bhpt.TeukolskyMode(-2, 2, 1, "1/2", 1, 4)
    assert mode.radial_separation_constant == Fraction(9, 4)
    angular = mode.angular(Fraction(1, 2))
    assert (angular.second, angular.first, angular.value) == (Fraction(3, 4), -1, Fraction(83, 48))
    radial = mode.radial(2)
    assert (radial.second, radial.first) == (Fraction(1, 4), -2)


def test_static_scalar_teukolsky_equations_have_legendre_solution() -> None:
    mode = bhpt.TeukolskyMode(0, 0, 1, 0, 0, 6)
    u = Expr("u")
    p2 = (3 * u**2 - 1) / 2
    for ode in (mode.angular(u), mode.radial(u + 1)):
        assert ode.residual(p2, 3 * u, 3).cancel(conditions=False) == 0


def test_spheroidal_and_radial_separation_series_are_exact() -> None:
    angular = bhpt.spheroidal_eigenvalue_series(-2, 2, 2, 3)
    radial = bhpt.radial_separation_series(-2, 2, 2, 3)
    assert all(isinstance(value, Fraction) for value in angular)
    assert angular == [4, Fraction(-8, 3), Fraction(-139, 189), Fraction(-100, 1701)]
    assert radial == [angular[0], angular[1] - 4, angular[2] + 1, angular[3]]
    assert bhpt.spheroidal_eigenvalue_series(0, 0, 0, 0) == [0]


def test_leaver_static_recurrence_and_kerr_limit() -> None:
    schwarzschild = bhpt.schwarzschild_leaver_radial(-2, 2, 0)
    kerr = bhpt.kerr_leaver_radial(-2, 2, 0, 0, 4)
    for n in range(4):
        row = schwarzschild.coefficients(n)
        assert row == kerr.coefficients(n)
        assert (row.alpha, row.beta, row.gamma) == (
            (n + 1) * (n + 3),
            -2 * n * (n + 1) - 3,
            n * (n - 2),
        )
    assert complex(bhpt.schwarzschild_leaver_residual(-2, 2, "0", 0)) == -3


def test_schwarzschild_fundamental_passes_a_deeper_continued_fraction() -> None:
    omega = bhpt.schwarzschild_gravitational_fundamental()
    assert complex(omega) == pytest.approx(0.3736716844180419 - 0.0889623156889357j, abs=5e-14)
    assert abs(complex(bhpt.schwarzschild_leaver_residual(-2, 2, omega, 1536))) < 1e-16


def test_static_tides_and_mst_keep_exact_coefficients() -> None:
    spin = bhpt.Spin.Gravitational
    kerr = bhpt.KerrMode(bhpt.Spin.Scalar, 1, 1, "3/5")
    static = bhpt.static_response(kerr)
    assert static.certifies_horizon_polynomial()
    assert static.polynomial_coefficients() == [1, Fraction(32, 25) - Fraction(24, 25) * I]
    assert static.horizon_drag == Fraction(3, 8)
    assert static.connection_coefficient == Fraction(-25, 512) * I
    assert static.conservative_love == Fraction(0)

    mst = bhpt.mst_low_frequency(bhpt.KerrMode.schwarzschild(spin, 2))
    assert mst.nu2 == Fraction(-107, 210)
    assert dict(mst.weights())[0] == (1, 0, 0)
    assert [row[0] for row in mst.horizon_series(4)] == [1, 2, 1, 0, 0]


def test_tangherlini_response_separates_resonant_cases() -> None:
    vanishing = bhpt.tangherlini_scalar_response(4, 3)
    assert (vanishing.kind, vanishing.finite_coefficient, vanishing.logarithmic_coefficient) == (
        "vanishing",
        None,
        None,
    )
    running = bhpt.tangherlini_tensor_response(7, 2)
    assert (running.kind, running.logarithmic_coefficient) == ("logarithmic", Fraction(-1, 32))
    finite = bhpt.tangherlini_scalar_response(6, 1)
    assert finite.kind == "finite"
    assert finite.finite_coefficient is not None
    assert finite.logarithmic_coefficient is None


def test_bhpt_rejects_bad_modes_and_singular_values() -> None:
    with pytest.raises(ValueError, match="spin"):
        bhpt.regge_wheeler(3, 1, 2, spin=-1)
    with pytest.raises(ValueError):
        bhpt.zerilli(0, 1, 2)
    with pytest.raises(ValueError, match="spin weight"):
        bhpt.TeukolskyMode(3, 0, 1, 0, 0, 2)
    with pytest.raises(ValueError, match="degree"):
        bhpt.spheroidal_eigenvalue_series(-2, 1, 0, 0)
    with pytest.raises(ValueError, match="Kerr spin"):
        bhpt.KerrMode(bhpt.Spin.Scalar, 0, 0, 1)
    mono = bhpt.mst_low_frequency(bhpt.KerrMode.schwarzschild(bhpt.Spin.Scalar, 0))
    assert mono.nu2 == Fraction(-7, 6)
    assert dict(mono.weights())[-1][0] == Fraction(-2, 9)
    with pytest.raises(ValueError):
        bhpt.tangherlini_scalar_response(5, -1)
    with pytest.raises(ValueError):
        bhpt.tangherlini_tensor_response(5, -1)
    with pytest.raises(ValueError):
        bhpt.KerrMode.schwarzschild(bhpt.Spin.Scalar, -1)
    with pytest.raises(ValueError, match="harmonics require"):
        bhpt.tangherlini_tensor_response(4, 2)
    with pytest.raises(TypeError):
        bhpt.KerrMode(bhpt.Spin.Scalar, 0, 0, "chi")
    with pytest.raises(TypeError):
        bhpt.regge_wheeler(cast(Expr, object()), 1, 2)


def test_cartesian_stf_projection_is_traceless_before_normalizing() -> None:
    v = [Expr("x"), "y", Fraction(2)]
    xx, yy, zz = (
        pn_eft.stf_direction_component(v, powers) for powers in ((2, 0, 0), (0, 2, 0), (0, 0, 2))
    )
    assert (xx + yy + zz).expand() == 0
    assert pn_eft.stf_direction_component(v, (0, 0, 0)) == 1
    assert pn_eft.sphere_average_monomial((2, 2, 2)) == Fraction(1, 105)
    assert pn_eft.sphere_average_monomial((1, 2, 2)) == 0
    assert pn_eft.sphere_average_stf_product((2, 0, 0), (0, 2, 0)) == Fraction(-2, 45)
    assert pn_eft.sphere_average_stf_product((0, 0, 0), (0, 0, 1)) == 0


def test_radiative_multipoles_use_cartesian_multiplicities() -> None:
    def off_diagonal(powers: tuple[int, int, int]) -> Fraction:
        return Fraction(3 if powers == (1, 1, 0) else 0)

    mass, current = pn_eft.MultipoleKind.Mass, pn_eft.MultipoleKind.Current
    assert pn_eft.contract_symmetric(2, off_diagonal, off_diagonal) == 18
    assert pn_eft.multipole_energy_coefficient(mass, 2) == Fraction(1, 5)
    assert pn_eft.multipole_energy_coefficient(mass, 3) == Fraction(1, 189)
    assert pn_eft.multipole_energy_coefficient(current, 2) == Fraction(16, 45)
    assert pn_eft.multipole_energy_flux(mass, 2, off_diagonal, 1, 1) == Fraction(18, 5)
    assert pn_eft.multipole_energy_flux(current, 2, off_diagonal, 1, 2) == Fraction(1, 20)


def test_multipole_callbacks_receive_each_component_once_in_order() -> None:
    seen: list[tuple[int, int, int]] = []

    def component(powers: tuple[int, int, int]) -> int:
        seen.append(powers)
        return 1

    assert pn_eft.contract_symmetric(1, component, lambda _: 1) == 3
    assert seen == [(0, 0, 1), (0, 1, 0), (1, 0, 0)]


def test_harmonic_adm_and_circular_2pn_energies() -> None:
    u = Fraction(1, 10)
    harmonic = pn_eft.binding_energy_2pn(0, u, 0, 0)
    adm = pn_eft.adm_hamiltonian_2pn(0, u, 0, 0)
    assert harmonic.newtonian == adm.newtonian == -u
    assert harmonic.one_pn == adm.one_pn == u**2 / 2
    assert (harmonic.two_pn, adm.two_pn) == (-(u**3) / 2, -(u**3) / 4)
    assert pn_eft.adm_position_shift(0, u, [1, 0, 0], [0, 1, 0]) == [-u / 4, 0, 0]

    energy = pn_eft.circular_binding_energy_2pn(0, u)
    assert energy.through_2pn() == -u / 2 + 3 * u**2 / 8 + 27 * u**3 / 16
    assert pn_eft.circular_periastron_advance_2pn(0, u).through_2pn() == 1 + 3 * u + 27 * u**2 / 2
    assert pn_eft.periastron_advance_2pn(0, -u / 2, 2).one_pn == Fraction(3, 4)


def test_peters_mathews_and_relative_1pn_flux() -> None:
    circular = pn_eft.peters_mathews_circular_flux(1, 1, 1, 1, 2)
    assert circular == Fraction(1, 5)
    assert pn_eft.peters_mathews_eccentric_flux(1, 1, 1, 1, 2, 0) == circular
    assert pn_eft.circular_relative_1pn_coefficient(0) == Fraction(-1247, 336)
    x, nu = Fraction(1, 16), Fraction(1, 4)
    correction = Fraction(-1247, 336) - Fraction(35, 12) * nu
    assert pn_eft.circular_energy_flux_1pn(1, 1, x, nu) == Fraction(32, 5) * nu**2 * x**5 * (
        1 + correction * x
    )


def test_eob_probe_limit_and_energy_map() -> None:
    potentials = pn_eft.eob_potentials_2pn(0, "3/8")
    assert (potentials.a, potentials.d) == (Fraction(1, 4), 1)
    assert potentials.effective_hamiltonian(0, 0) == Fraction(1, 2)
    assert pn_eft.eob_real_energy_per_m(Fraction(1, 4), Fraction(17, 8)) == Fraction(5, 4)
    assert pn_eft.eob_binding_energy_per_mu(Fraction(1, 4), Fraction(17, 8)) == 1
    assert pn_eft.eob_binding_energy_per_mu(0, Fraction(3, 2)) == Fraction(1, 2)


def test_pm_energy_gauge_and_quadrupolar_tidal_scattering() -> None:
    probe = pn_eft.ScatteringKinematics("5/4", 0)
    assert probe.cm_momentum_per_mu() == Fraction(3, 4)
    assert probe.angular_momentum(8) == 6
    assert probe.impact_parameter_over_gm(6) == 8
    assert probe.point_mass_at_b(8).one_pm == Fraction(17, 18)
    assert probe.eob_mass_shell_correction_2pm("u") == 0

    binary = pn_eft.ScatteringKinematics("17/8", "1/4")
    assert binary.eob_point_mass_2pm_at_j(24) == binary.point_mass_at_b(16).two_pm
    assert binary.eob_mass_shell_correction_2pm(Fraction(1, 8)) == Fraction(4143, 40960)
    for electric, magnetic in ((1, 0), (0, 1)):
        tides = binary.quadrupolar_tides_at_b(8, electric, magnetic)
        assert tides.electric.is_zero() == (electric == 0)
        assert tides.magnetic.is_zero() == (magnetic == 0)


def test_pn_domain_and_callback_errors_propagate() -> None:
    def broken_component(_powers: tuple[int, int, int]) -> Expr:
        raise RuntimeError("component failure")

    with pytest.raises(ValueError, match="rank >= 2"):
        pn_eft.multipole_energy_flux(pn_eft.MultipoleKind.Mass, 1, broken_component, 1, 1)
    with pytest.raises(RuntimeError, match="component failure"):
        pn_eft.contract_symmetric(2, broken_component, broken_component)
    with pytest.raises(ValueError):
        pn_eft.ScatteringKinematics(1, 0)
    with pytest.raises(ValueError):
        pn_eft.periastron_advance_2pn(0, -1, 0)
    with pytest.raises(ValueError):
        pn_eft.peters_mathews_eccentric_flux(1, 1, 1, 1, 2, 1)
    with pytest.raises(ValueError):
        pn_eft.stf_direction_component([1, 2], (1, 1, 0))


def test_de_sitter_and_gauge_invariant_perturbations() -> None:
    background = cosmology.FlrwBackground(1, 2, 0, 12, 1)
    assert background.friedmann(0, 0, 4) == (0, 0)
    assert (background.scale_factor, background.conformal_hubble) == (1, 2)
    pure_gauge = cosmology.ScalarMetric(-5, 2, 2, 4, 1, 1)
    assert pure_gauge.bardeen(2) == (0, 0)
    assert pure_gauge.comoving_curvature(2, -1, 1) == 0


def test_mukhanov_sasaki_fluid_modes_and_slow_roll() -> None:
    mode = cosmology.mukhanov_sasaki(2, "1/2", 3, 6)
    assert (mode.second, mode.first, mode.value) == (1, 0, 0)
    fluid = cosmology.flat_fluid_potential(0, Fraction(1, 3), 1, -1)
    assert fluid.value == 0
    assert fluid.residual(1, -3, 12) == 0
    spectrum = cosmology.slow_roll_spectrum("1/100", Expr(Fraction(1, 50)))
    assert spectrum.scalar_tilt_minus_one == Fraction(-1, 25)
    assert spectrum.tensor_tilt == Fraction(-1, 50)
    assert spectrum.tensor_to_scalar == -8 * spectrum.tensor_tilt


def test_bispectrum_templates_and_single_clock_consistency_relation() -> None:
    template = cosmology.BispectrumTemplate
    for shape in (template.Local, template.Equilateral, template.Orthogonal):
        assert shape.evaluate(1, [8, 8, 8]) == Fraction(18 * 64, 5)
    tilt = Fraction(24, 25)
    assert cosmology.maldacena_squeezed_bispectrum(10, 5, tilt) == 2
    assert cosmology.maldacena_squeezed_local_f_nl(tilt) == Fraction(1, 60)


def test_wavefunction_and_equal_time_correlators() -> None:
    interaction = cosmology.ScalarInteraction.conformal_rescaled_cubic(3)
    cubic = interaction.psi3([2, 2, 1])
    channel = interaction.psi4_exchange_channel([2, 2], [2, 2], 1)
    assert cubic == Fraction(3, 5)
    assert channel == Fraction(-9, 200)
    assert interaction.psi4_exchange([2, 2, 2, 2], [1, 1, 1]) == 3 * channel
    p_external = cosmology.power_spectrum(2)
    p_internal = cosmology.power_spectrum(1)
    assert cosmology.connected_bispectrum([p_external, p_external, p_internal], cubic) == Fraction(
        -3, 80
    )
    exchange = cosmology.BoundaryExchange(cubic, cubic, p_internal)
    result = cosmology.connected_trispectrum([p_external] * 4, channel, iter((exchange,)))
    assert result == Fraction(81, 25600)


def test_bootstrap_total_energy_poles_match_flat_space_amplitudes() -> None:
    energy = Expr("E_total")
    conformal = cosmology.ScalarInteraction.conformal_rescaled_cubic("3")
    exchange = conformal.psi4_exchange_channel([1, 2], [4, energy - 7], 1)
    pole = cosmology.leading_total_energy_pole(exchange, energy)
    assert pole is not None
    assert pole.order == 1
    assert pole.coefficient == -conformal.flat_space_exchange_channel_amplitude([1, 2, 4], 1)
    assert conformal.flat_space_cubic_amplitude([1, 2]) == -3
    assert cosmology.leading_total_energy_pole(energy + 2, "E_total") is None

    derivative = cosmology.ScalarInteraction.massless_time_derivative_cubic(2, 1)
    pole = cosmology.leading_total_energy_pole(derivative.psi3([1, 2, energy - 3]), energy)
    assert pole is not None
    assert (pole.order, pole.coefficient) == (3, -144)
    assert derivative.hubble == 1
    assert derivative.model == "massless_time_derivative_cubic"
    assert derivative.flat_space_cubic_amplitude([1, 2]) == 12 * I
    derivative_exchange = derivative.psi4_exchange_channel([1, 2], [4, energy - 7], 1)
    exchange_pole = cosmology.leading_total_energy_pole(derivative_exchange, energy)
    assert exchange_pole is not None
    assert exchange_pole.order == 5
    amplitude = derivative.flat_space_exchange_channel_amplitude([1, 2, 4], 1)
    assert exchange_pole.coefficient == -24 * 1 * 2 * 4 * (-7) * amplitude


def test_constant_bulk_conformal_cubic_is_not_the_rescaled_model() -> None:
    theory = cosmology.BulkConformalCubic(4, 2)
    assert theory.psi3([1, 2, 4], 7).simplify() == pi
    assert theory.psi4_exchange_channel([1, 1], [1, 1], 2).simplify() == pi**2 / 6


def test_eds_kernels_and_eft_power_counterterm() -> None:
    orthogonal = cosmology.eds_second_order(1, 1, 0)
    assert (orthogonal.density, orthogonal.velocity) == (Fraction(5, 7), Fraction(3, 7))
    opposite = cosmology.eds_second_order(1, 1, -1)
    assert (opposite.density, opposite.velocity) == (0, 0)
    for momenta in permutations(((2, 0, 0), (3, 0, 0), (-3, 0, 0))):
        assert cosmology.eds_third_order(momenta) == Fraction(-2, 27)
    assert cosmology.power_counterterm(3, 4, 5) == -120


def test_cosmology_reports_singular_inputs_and_bad_shapes() -> None:
    def excess_powers() -> Iterator[int]:
        yield from (1, 1, 1, 1)
        raise AssertionError("must not consume past the first extra power")

    with pytest.raises(ValueError, match="exactly 3"):
        cosmology.connected_bispectrum(excess_powers(), 1)
    with pytest.raises(ValueError):
        cosmology.mukhanov_sasaki(1, 1, 0, 1)
    with pytest.raises(ValueError):
        cosmology.power_spectrum(0)
    with pytest.raises(ValueError):
        cosmology.connected_bispectrum([1, 2], 1)
    with pytest.raises(ValueError):
        cosmology.eds_third_order([(1, 0, 0), (0, 1, 0), (0, 0, 0)])
    with pytest.raises(TypeError):
        cosmology.leading_total_energy_pole("1/E_total", Expr(2))
