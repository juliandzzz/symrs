"""Work with integer arithmetic, partitions, and exact polynomial elimination.

Use `is_prime`, `factor_int`, and `divisors` for nonnegative integers.
Primality tests are deterministic through ``2**64 - 1``; larger candidates
are tested for probable primality. For polynomial elimination, pass exact
polynomials to `resultant` or `discriminant` and specify the eliminated
variable; other symbols remain polynomial parameters.
For a square system of homogeneous forms, `macaulay_resultant` instead
uses the ordered coordinates to test homogeneity; all other symbols remain polynomial parameters.

Examples
--------
>>> from symrs import E
>>> from symrs.ntheory import crt, factor_int, partition_number, resultant
>>> factor_int(360)
{2: 3, 3: 2, 5: 1}

Solve two compatible congruences whose moduli are not coprime:

>>> crt([(2, 6), (5, 9)])
(14, 18)

Quadratic square roots use a nested list for the repeating block:

>>> from symrs import sqrt
>>> from symrs.ntheory import continued_fraction
>>> continued_fraction(sqrt(2))
[1, [2]]

Count the unrestricted partitions of 5:

>>> partition_number(5)
7

Parse polynomial strings with `E` before calling `resultant`:

>>> resultant(E("x^2 - 1"), E("x - 2"), "x") == E(3)
True
"""

from ._symrs import (
    continued_fraction,
    crt,
    diophantine_linear,
    diophantine_pell,
    discrete_log,
    discriminant,
    divisors,
    factor_int,
    factor_int_batch,
    integer_partitions,
    is_prime,
    macaulay_resultant,
    mobius,
    mod_inverse,
    next_prime,
    partition_number,
    prev_prime,
    prime_pi,
    primitive_root,
    resultant,
    sieve_primes,
    sqrt_mod,
    totient,
)

__all__ = [
    "continued_fraction",
    "crt",
    "diophantine_linear",
    "diophantine_pell",
    "discrete_log",
    "discriminant",
    "divisors",
    "factor_int",
    "factor_int_batch",
    "integer_partitions",
    "is_prime",
    "macaulay_resultant",
    "mobius",
    "mod_inverse",
    "next_prime",
    "partition_number",
    "prev_prime",
    "prime_pi",
    "primitive_root",
    "resultant",
    "sieve_primes",
    "sqrt_mod",
    "totient",
]
