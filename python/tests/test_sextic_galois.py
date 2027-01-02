"""Exact sextic actions when opposite pairs have coincident sums."""

import pytest
from symrs import ant


@pytest.mark.parametrize(
    ("coefficients", "name", "order"),
    [
        ([-6, 0, 0, 0, 0, 0, 1], "D6", 12),
        ([3, 0, 0, 0, 0, 0, 1], "S3Regular", 6),
        # SU(3) Q₂: translating by -7 exposes three opposite pairs.
        ([4312, 17304, 14172, 4592, 654, 42, 1], "C2WreathS3", 48),
    ],
)
def test_sextic_galois_action(coefficients: list[int], name: str, order: int) -> None:
    group = ant.galois_group(coefficients)
    assert (group.name, group.order, group.is_solvable) == (name, order, True)


def test_reducible_sextic_is_not_certified() -> None:
    with pytest.raises(ValueError, match="reducible"):
        ant.galois_group([-4, 0, 0, 0, 0, 0, 1])
