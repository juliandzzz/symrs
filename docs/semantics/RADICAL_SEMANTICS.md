# Real Rational Powers and Radicals

## Semantic contract

A rational exponent is represented by the reduced fraction p/q, with integer numerator p, positive integer denominator q, and gcd(|p|, q) = 1. The exponent's denominator parity is tested only after reduction.

- **Odd denominator.** For odd q, x^(p/q) means (root_q(x))^p, where root_q(x) is the unique real odd root. Negative bases are therefore real: the root of a negative number is negative, and the result's sign follows the parity of p. Negative p is allowed only for x != 0.
- **Even denominator.** For even q, x^(p/q) means the integer power of the principal nonnegative q-th root. Its real domain requires x >= 0; negative bases have no real value. If p < 0, x must additionally be nonzero, so the domain is x > 0.
- **Zero.** If p > 0, zero is in the domain and 0^(p/q) = 0. Zero to exponent zero or a negative rational exponent is undefined. In particular, the reduced zero exponent is 0/1, and it follows the existing Expr convention: symbolic x^0 retains a NonZero guard and exact 0^0 is rejected.

The public rational-power constructor accepts only an exact rational exponent. It uses existing Expr::pow for q = 1. Noninteger powers are represented by a distinct real-rational-power head with an opaque package domain requirement; even denominators additionally retain a real-nonnegative requirement, and negative numerators retain an explicit NonZero requirement. Known exact negative bases with even denominator and known exact zero bases with nonpositive numerator are rejected with typed errors. Symbolic bases are retained with their requirements. A stored predicate is a requirement, not a proof that the base satisfies it.

## Relationship to real_power and complex branches

The existing real_power(base, exponent) is a separate real head for a general real exponent and requires a strictly positive real base. A rational exponent does not weaken that precondition on that head. The new rational-power head has exact rational exponent and uses the parity rules above; neither constructor is rewritten into the other. In particular, negative bases with odd denominator are admitted by the rational-power semantics, but not by real_power.

This is real semantics, not the complex principal branch. For example, with exponent 1/3, the real odd root of -8 is -2, while SymPy's ordinary principal Pow(-8, 1/3) is a complex value (SymPy 1.14.0 prints 2*(-1)**(1/3), whose expanded form is 1 + sqrt(3)*I). No constructor silently selects that complex branch.

## Normalization boundaries

The identity (x^a)^b = x^(a*b) is not a general real identity for rational a, b. For example, ((-8)^(2/3))^(1/2) = 2, but (-8)^(1/3) = -2. At zero, flattening can also change definedness. The safe general-purpose region for flattening is x > 0. This implementation has no positivity-certificate API and performs no flattening even inside that region; it preserves nested heads rather than guessing. In particular, no opaque domain requirement is accepted as proof of x > 0, and a flattening attempt outside the stated region must be refused.

No product-of-radicals or common-radicand rewrite is performed across distinct denominators without a separate proof step establishing the real domains and the intended branch. Construction preserves exact syntax and guards instead of guessing a compatible branch.

## Scope and implementation limits

- **Parity with real-root semantics**: For negative bases with odd denominator, SymRS matches real-root semantics (e.g. `(-8)^(1/3) = -2`, equivalent to SymPy's `real_root(-8, 3)`) rather than the complex principal branch `2*(-1)^(1/3)`.
- **Conservative preservation**: The symbolic `Expr` constructor preserves exact syntax and domain predicates; it does not infer positivity from opaque predicates or flatten nested rational powers without an explicit positivity proof.
