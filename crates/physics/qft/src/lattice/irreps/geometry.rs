use symrs_core::Expr;

use super::exact::Exact;

/// An exact cubic element `(q, inversion)` in the binary octahedral realization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CubicElement {
    pub(super) q: Quaternion,
    pub(super) inverted: bool,
}

impl CubicElement {
    /// Quaternion coordinates `(w, x, y, z)`. For the single cover these give a canonical lift.
    pub fn quaternion(self) -> [Expr; 4] {
        self.q.coordinates().map(Exact::into_expr)
    }

    /// True for an improper spatial transformation, i.e. `-R(q)`.
    pub fn inverted(self) -> bool {
        self.inverted
    }

    /// Signed permutation matrix acting on polar vectors (including inversion).
    pub fn rotation(self) -> [[i8; 3]; 3] {
        let sign = if self.inverted { -1 } else { 1 };
        self.q.rotation().map(|row| row.map(|entry| sign * entry))
    }

    pub(super) fn multiply(self, rhs: Self) -> Self {
        Self {
            q: self.q.multiply(rhs.q),
            inverted: self.inverted ^ rhs.inverted,
        }
    }
}

/// Coordinates share the factor `1/2` or `sqrt(2)/2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Quaternion {
    numerators: [i8; 4],
    radical: bool,
}

impl Quaternion {
    pub(super) const IDENTITY: Self = Self::new([2, 0, 0, 0], false);

    const fn new(numerators: [i8; 4], radical: bool) -> Self {
        Self {
            numerators,
            radical,
        }
    }

    pub(super) fn canonical_lifts() -> Vec<Self> {
        let mut result = Vec::with_capacity(24);
        for axis in 0..4 {
            let mut numerators = [0; 4];
            numerators[axis] = 2;
            result.push(Self::new(numerators, false));
        }
        for x in [1, -1] {
            for y in [1, -1] {
                for z in [1, -1] {
                    result.push(Self::new([1, x, y, z], false));
                }
            }
        }
        for first in 0..4 {
            for second in (first + 1)..4 {
                for sign in [1, -1] {
                    let mut numerators = [0; 4];
                    numerators[first] = 1;
                    numerators[second] = sign;
                    result.push(Self::new(numerators, true));
                }
            }
        }
        result
    }

    pub(super) fn negated(self) -> Self {
        Self::new(self.numerators.map(|v| -v), self.radical)
    }

    pub(super) fn canonical(self) -> Self {
        if self
            .numerators
            .into_iter()
            .find(|&v| v != 0)
            .expect("unit quaternion")
            < 0
        {
            self.negated()
        } else {
            self
        }
    }

    pub(super) fn multiply(self, rhs: Self) -> Self {
        let [a, b, c, d] = self.numerators;
        let [e, f, g, h] = rhs.numerators;
        let denominator = if self.radical && rhs.radical { 1 } else { 2 };
        let numerators = [
            a * e - b * f - c * g - d * h,
            a * f + b * e + c * h - d * g,
            a * g - b * h + c * e + d * f,
            a * h + b * g - c * f + d * e,
        ];
        Self::new(
            numerators.map(|v| {
                debug_assert_eq!(v % denominator, 0);
                v / denominator
            }),
            self.radical ^ rhs.radical,
        )
    }

    pub(super) fn coordinates(self) -> [Exact; 4] {
        self.numerators
            .map(|v| Exact::term(usize::from(self.radical), v, 2))
    }

    pub(super) fn twice_scalar(self) -> Exact {
        Exact::term(usize::from(self.radical), self.numerators[0], 1)
    }

    pub(super) fn central_sign(self) -> Option<i8> {
        if self == Self::IDENTITY {
            Some(1)
        } else if self == Self::IDENTITY.negated() {
            Some(-1)
        } else {
            None
        }
    }

    pub(super) fn rotation(self) -> [[i8; 3]; 3] {
        let [w, x, y, z] = self.numerators;
        let scale = if self.radical { 1 } else { 2 };
        [
            [
                1 - (y * y + z * z) / scale,
                (x * y - z * w) / scale,
                (x * z + y * w) / scale,
            ],
            [
                (x * y + z * w) / scale,
                1 - (x * x + z * z) / scale,
                (y * z - x * w) / scale,
            ],
            [
                (x * z - y * w) / scale,
                (y * z + x * w) / scale,
                1 - (x * x + y * y) / scale,
            ],
        ]
    }
}
