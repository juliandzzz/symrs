"""Exact sextic Galois actions, including the 18 SU(3) Bethe projections."""

from __future__ import annotations

from fractions import Fraction
from math import comb

import pytest
from symrs import ant


@pytest.mark.parametrize(
    ("coefficients", "name", "order"),
    [
        # The first eight use a²+a for a root a of an even sextic.
        ([13, 38, 91, 86, 42, 10, 1], "C6", 6),
        ([12, 18, 27, 6, 0, 0, 1], "S3Regular", 6),
        ([30, -36, -54, -12, 0, 0, 1], "D6", 12),
        ([1, -6, -11, -14, -2, 2, 1], "A4Sextic", 12),
        ([2, 0, -6, -4, -2, -2, 1], "S4SexticEven", 24),
        ([8, 12, 18, 8, 4, -2, 1], "S4SexticOdd", 24),
        ([-1, -4, 7, 2, 0, -4, 1], "C2WreathC3", 24),
        ([1, 2, 7, 2, 0, -2, 1], "C2WreathS3", 48),
        ([4, -36, 36, 6, -12, 0, 1], "C3WreathC2", 18),
        ([-14, -12, 9, 4, -6, 0, 1], "G36Odd", 36),
        ([-28, 36, -9, 4, -6, 0, 1], "G36Even", 36),
        ([-31, -60, 18, 2, -12, 0, 1], "S3WreathC2", 72),
        (
            [6_553_600_000_000, -557_056_000_000, 7_168_000_000, -71_680_000, 352_000, -800, 1],
            "A5Sextic",
            60,
        ),
        ([102_400, -3_091_456, 44_800, 8_960, 880, 40, 1], "S5Sextic", 120),
        ([-20, 24, 0, 0, 0, 0, 1], "A6", 360),
        ([-1, -1, 0, 0, 0, 0, 1], "S6", 720),
    ],
)
def test_transitive_sextic_actions(coefficients: list[int], name: str, order: int) -> None:
    # Nonmonic presentation f(2z+1) has the same permutation action.
    affine = [2**i * sum(comb(j, i) * coefficients[j] for j in range(i, 7)) for i in range(7)]
    for polynomial in (coefficients, affine):
        group = ant.galois_group(polynomial)
        assert (group.name, group.order) == (name, order)
        assert group.is_solvable == (name not in {"A5Sextic", "S5Sextic", "A6", "S6"})


@pytest.mark.parametrize(
    ("coefficients", "name", "order"),
    [
        # Original rational coordinates from track_a_w2_su3. Each Q1/Q2 pair
        # generates the same point field, even when only Q2 centers to an even sextic.
        pytest.param(
            "-107980203/625 14074566/125 9234279/625 -426748/125 -33343/75 6/5 1",
            "D6",
            12,
            id="periodic-6-orbits-0-Q1",
        ),
        pytest.param("-192/625 0 1184/625 0 -196/75 0 1", "D6", 12, id="periodic-6-orbits-0-Q2"),
        pytest.param(
            "18241271/75 5183854/25 9653047/225 -4108/25 -10549/25 -26/5 1",
            "D6",
            12,
            id="periodic-6-orbits-3-Q1",
        ),
        pytest.param("-64/675 0 224/225 0 -164/75 0 1", "D6", 12, id="periodic-6-orbits-3-Q2"),
        pytest.param(
            "-308699/49 4898/7 17505/7 12/7 -109 -2 1", "C6", 6, id="periodic-8-orbits-0-Q1"
        ),
        pytest.param("-1/7 0 2 0 -3 0 1", "C6", 6, id="periodic-8-orbits-0-Q2"),
        pytest.param(
            "-263591/49 8206/7 1215 -1020/7 -73 2 1", "C6", 6, id="periodic-8-orbits-1-Q1"
        ),
        pytest.param("-1/7 0 1 0 -2 0 1", "C6", 6, id="periodic-8-orbits-1-Q2"),
        pytest.param("-1/7 0 3 0 -5 0 1", "C6", 6, id="periodic-8-one_body-0"),
        pytest.param(
            "607294 10967921/25 3138101/25 91978/5 36608/25 301/5 1",
            "S4SexticEven",
            24,
            id="inhomogeneous-3-orbits-0-Q1",
        ),
        pytest.param(
            "9072/125 65907/250 713493/2000 29544/125 4111/50 72/5 1",
            "S4SexticEven",
            24,
            id="inhomogeneous-3-orbits-0-Q2",
        ),
        pytest.param(
            "-130 -1142/7 599 -3160/7 990/7 -138/7 1", "S6", 720, id="inhomogeneous-8-one_body-0"
        ),
        pytest.param("-73535 -91530 1551 6132 975 54 1", "C2WreathS3", 48, id="twist-0-Q1"),
        pytest.param("4312 17304 14172 4592 654 42 1", "C2WreathS3", 48, id="twist-0-Q2"),
        pytest.param("-1979/36 -450 723 -432 126 -18 1", "C2WreathS3", 48, id="twist-0-energy"),
        pytest.param("-6 0 0 0 0 0 1", "D6", 12, id="twist-3-momentum"),
        pytest.param("100636849 20164404 678831 -51120 -2385 12 1", "S6", 720, id="twist-5-Q1"),
        pytest.param("727330 602958 185355 27068 2001 72 1", "S6", 720, id="twist-5-Q2"),
    ],
)
def test_su3_sextic_projections(coefficients: str, name: str, order: int) -> None:
    group = ant.galois_group([Fraction(c) for c in coefficients.split()])
    assert (group.name, group.order) == (name, order)


def test_repeated_irreducible_cubic_is_not_a_sextic_action() -> None:
    with pytest.raises(ValueError, match="reducible"):
        ant.galois_group([4, 0, 0, -4, 0, 0, 1])
