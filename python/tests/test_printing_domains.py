"""Plain-text representations of domain values exposed by the Python bindings."""

import pytest
import symrs.hep as hep
from symrs import crnt
from symrs.continuum import plasma
from symrs.gravity import bhpt


def test_plasma_reprs_identify_runtime_values() -> None:
    species = plasma.ColdSpecies(3, -2)
    dielectric = plasma.StixDielectric(5, [species])
    roots = dielectric.appleton_hartree(1).finite_roots()

    assert repr(plasma.ColdMode.RightHand) == "ColdMode.RightHand"
    assert repr(species).startswith("ColdSpecies(")
    assert "plasma_frequency_squared" in repr(species)
    assert repr(dielectric).startswith("StixDielectric(S=")
    assert "kind='quadratic'" in repr(roots)


def test_static_response_repr() -> None:
    kerr = bhpt.KerrMode(bhpt.Spin.Scalar, 1, 1, "3/5")
    static = bhpt.static_response(kerr)
    assert repr(static).startswith("StaticRadial(")


def test_propagator_repr() -> None:
    massive = hep.Propagator([1, 0], [0], 3)
    assert repr(massive).startswith("Propagator")


@pytest.mark.parametrize(
    "name",
    ["phi3", "phi_3_4", "qed", "qcd", "standard_model"],
)
def test_builtin_model_repr(name) -> None:
    model = getattr(hep.Model, name)()
    assert repr(model) == f'Model("{model.name}")'


def test_grouped_molecular_formula_preserves_notation() -> None:
    formula = crnt.MolecularFormula("[Fe(OH)2]2^3+")
    assert str(formula) == "[Fe(OH)2]2^3+"
