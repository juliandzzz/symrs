//! Color-ordered Berends–Giele recursion with coupling and overall `i` stripped.

use super::field::SpinorField;
use super::kinematics::{
    Bispinor, SpinorError, SpinorKinematics, SpinorPair, canonical_spinor, outer, wedge,
};

/// Helicity sign of an outgoing gluon, massless quark, or antiquark.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Helicity {
    Plus,
    Minus,
}

/// Color-ordered gluon tree amplitude divided by `i g^(n-2)`, in the
/// Parke–Taylor convention. `order` permutes the zero-based leg labels;
/// helicities and optional references are indexed by leg, not by order.
pub fn gluon_amplitude<F: SpinorField>(
    point: &SpinorKinematics<F>,
    order: &[usize],
    helicities: &[Helicity],
    references: Option<&[SpinorPair<F::Scalar>]>,
) -> Result<F::Scalar, SpinorError> {
    validate_states(point, order, helicities, references)?;
    let f = point.field();
    let v = Vectors::new(f);
    let (&root, words) = order.split_last().expect("validated cyclic order");
    let currents = Currents::build(&v, point, words, helicities, references, true)?;
    let root = polarization_at(point, root, helicities, references)?;
    let result = f.mul(
        &f.integer(2),
        &v.dot(currents.get(0, words.len()).vector(), &root),
    );
    f.canonicalize(&result)
        .ok_or(SpinorError::SingularExpression)
}

/// Ordered tree with one massless quark line. The first and last labels of
/// `order` are the outgoing quark and antiquark. All other entries are gluons.
/// The result is divided by `i g^(n-2)`; quark endpoint wavefunctions use
/// the wedge convention of [`SpinorKinematics::angle`].
pub fn quark_gluon_amplitude<F: SpinorField>(
    point: &SpinorKinematics<F>,
    order: &[usize],
    helicities: &[Helicity],
    references: Option<&[SpinorPair<F::Scalar>]>,
) -> Result<F::Scalar, SpinorError> {
    validate_states(point, order, helicities, references)?;
    let f = point.field();
    let q = order[0];
    let qbar = order[order.len() - 1];
    if helicities[q] == helicities[qbar] {
        return Ok(f.integer(0));
    }
    let v = Vectors::new(f);
    let gluons = &order[1..order.len() - 1];
    let currents = Currents::build(&v, point, gluons, helicities, references, false)?;
    let undotted = helicities[q] == Helicity::Minus;
    let start = &point.legs()[q];
    let end = &point.legs()[qbar];
    let wave = if undotted {
        start.lambda()
    } else {
        start.lambda_tilde()
    };
    let endpoint = if undotted {
        end.lambda_tilde()
    } else {
        end.lambda()
    };
    let root = fermion_current(f, &v, &currents, point.momentum(q)?, wave, undotted)?;
    f.canonicalize(&wedge(f, endpoint, &root))
        .ok_or(SpinorError::SingularExpression)
}

/// Compare amplitudes with independently chosen gauge references. Exact
/// domains compare residues/rationals; binary64 uses a relative/absolute
/// tolerance of `tolerance * max(1, |a|, |b|)`.
pub fn gluon_gauge_invariant<F: SpinorField>(
    point: &SpinorKinematics<F>,
    order: &[usize],
    helicities: &[Helicity],
    first: &[SpinorPair<F::Scalar>],
    second: &[SpinorPair<F::Scalar>],
    tolerance: f64,
) -> Result<bool, SpinorError> {
    let a = gluon_amplitude(point, order, helicities, Some(first))?;
    let b = gluon_amplitude(point, order, helicities, Some(second))?;
    Ok(point.field().agrees(&a, &b, tolerance))
}

/// Spinor-helicity polarization in bispinor coordinates, divided by `√2`
/// so both helicities are defined over every supported field. Restore the
/// usual normalization by multiplying by `√2` when needed. `None` chooses
/// a nonsingular reference from the two basis spinors.
pub fn reduced_polarization<F: SpinorField>(
    point: &SpinorKinematics<F>,
    leg: usize,
    helicity: Helicity,
    reference: Option<&SpinorPair<F::Scalar>>,
) -> Result<Bispinor<F::Scalar>, SpinorError> {
    let f = point.field();
    let p = point
        .legs()
        .get(leg)
        .ok_or(SpinorError::LegOutOfRange(leg))?;
    let u = match helicity {
        Helicity::Plus => p.lambda(),
        Helicity::Minus => p.lambda_tilde(),
    };
    let q = match reference {
        Some(reference) => canonical_spinor(
            f,
            match helicity {
                Helicity::Plus => reference.lambda(),
                Helicity::Minus => reference.lambda_tilde(),
            },
            leg,
        )
        .map_err(|_| SpinorError::SingularReference(leg))?,
        None => {
            if f.is_zero(&u[1]) {
                [f.integer(0), f.integer(1)]
            } else {
                [f.integer(1), f.integer(0)]
            }
        }
    };
    let inverse = f
        .div(&f.integer(1), &wedge(f, &q, u))
        .ok_or(SpinorError::SingularReference(leg))?;
    let q = q.map(|x| f.mul(&x, &inverse));
    Ok(match helicity {
        Helicity::Plus => outer(f, &q, p.lambda_tilde()),
        Helicity::Minus => outer(f, p.lambda(), &q),
    })
}

fn validate_states<F: SpinorField>(
    point: &SpinorKinematics<F>,
    order: &[usize],
    helicities: &[Helicity],
    references: Option<&[SpinorPair<F::Scalar>]>,
) -> Result<(), SpinorError> {
    let n = point.legs().len();
    if helicities.len() != n || references.is_some_and(|r| r.len() != n) {
        return Err(SpinorError::InvalidExternalStates);
    }
    let mut seen = vec![false; n];
    if order.len() != n
        || order
            .iter()
            .any(|&i| i >= n || std::mem::replace(&mut seen[i], true))
    {
        return Err(SpinorError::InvalidOrder);
    }
    Ok(())
}

fn polarization_at<F: SpinorField>(
    point: &SpinorKinematics<F>,
    leg: usize,
    helicities: &[Helicity],
    references: Option<&[SpinorPair<F::Scalar>]>,
) -> Result<Bispinor<F::Scalar>, SpinorError> {
    reduced_polarization(point, leg, helicities[leg], references.map(|r| &r[leg]))
}

struct Currents<S> {
    rows: Vec<Vec<Current<S>>>,
}

struct Current<S> {
    momentum: Bispinor<S>,
    vector: Bispinor<S>,
}

impl<S> Current<S> {
    fn vector(&self) -> &Bispinor<S> {
        &self.vector
    }
}

impl<S: Clone> Currents<S> {
    fn build<F: SpinorField<Scalar = S>>(
        v: &Vectors<F>,
        point: &SpinorKinematics<F>,
        words: &[usize],
        helicities: &[Helicity],
        references: Option<&[SpinorPair<S>]>,
        amputate_root: bool,
    ) -> Result<Self, SpinorError> {
        let n = words.len();
        let mut rows = Vec::with_capacity(n);
        for (start, &leg) in words.iter().enumerate() {
            let mut row = Vec::with_capacity(n - start);
            row.push(Current {
                momentum: point.momentum(leg)?,
                vector: polarization_at(point, leg, helicities, references)?,
            });
            rows.push(row);
        }
        let mut table = Self { rows };
        for width in 2..=n {
            for start in 0..=n - width {
                let end = start + width;
                let momentum = v.add(
                    &table.get(start, end - 1).momentum,
                    &table.get(end - 1, end).momentum,
                );
                let numerator = table.vertex_sum(v, start, end);
                let vector = if amputate_root && width == n {
                    numerator
                } else {
                    v.scale(&numerator, &v.inverse_square(&momentum, start, end)?)
                };
                table.rows[start].push(Current { momentum, vector });
            }
        }
        Ok(table)
    }

    fn get(&self, start: usize, end: usize) -> &Current<S> {
        &self.rows[start][end - start - 1]
    }

    fn vertex_sum<F: SpinorField<Scalar = S>>(
        &self,
        v: &Vectors<F>,
        start: usize,
        end: usize,
    ) -> Bispinor<S> {
        let mut sum = v.zero();
        for first in start + 1..end {
            let left = self.get(start, first);
            let right = self.get(first, end);
            sum = v.add(&sum, &v.cubic(left, right));
            for second in first + 1..end {
                sum = v.add(
                    &sum,
                    &v.quartic(
                        left.vector(),
                        self.get(first, second).vector(),
                        self.get(second, end).vector(),
                    ),
                );
            }
        }
        sum
    }
}

fn fermion_current<F: SpinorField>(
    f: F,
    v: &Vectors<F>,
    gluons: &Currents<F::Scalar>,
    quark: Bispinor<F::Scalar>,
    wave: &[F::Scalar; 2],
    undotted: bool,
) -> Result<[F::Scalar; 2], SpinorError> {
    let n = gluons.rows.len();
    let mut line = Vec::with_capacity(n);
    line.push(wave.clone());
    for end in 1..=n {
        let mut numerator = [f.integer(0), f.integer(0)];
        for (start, spinor) in line.iter().enumerate() {
            let term = slash(f, gluons.get(start, end).vector(), spinor, undotted);
            numerator = std::array::from_fn(|i| f.add(&numerator[i], &term[i]));
        }
        if end == n {
            return Ok(numerator);
        }
        let momentum = v.add(&quark, &gluons.get(0, end).momentum);
        // Opposite propagator sign to the gluon current in this ordering.
        let residue = f.sub(&f.integer(0), &v.inverse_square(&momentum, 0, end + 1)?);
        line.push(slash(f, &momentum, &numerator, !undotted).map(|x| f.mul(&x, &residue)));
    }
    unreachable!("at least one ordered gluon")
}

fn slash<F: SpinorField>(
    f: F,
    p: &Bispinor<F::Scalar>,
    u: &[F::Scalar; 2],
    undotted: bool,
) -> [F::Scalar; 2] {
    std::array::from_fn(|i| {
        if undotted {
            f.sub(&f.mul(&p[1][i], &u[0]), &f.mul(&p[0][i], &u[1]))
        } else {
            f.sub(&f.mul(&p[i][0], &u[1]), &f.mul(&p[i][1], &u[0]))
        }
    })
}

struct Vectors<F: SpinorField> {
    f: F,
    half: F::Scalar,
}

impl<F: SpinorField> Vectors<F> {
    fn new(f: F) -> Self {
        Self {
            f,
            half: f
                .div(&f.integer(1), &f.integer(2))
                .expect("odd characteristic"),
        }
    }

    fn cubic(&self, left: &Current<F::Scalar>, right: &Current<F::Scalar>) -> Bispinor<F::Scalar> {
        let (p, q, x, y) = (
            &left.momentum,
            &right.momentum,
            left.vector(),
            right.vector(),
        );
        let sum = self.add(p, q);
        let a = self.scale(&self.sub(p, q), &self.dot(x, y));
        let b = self.scale(y, &self.dot(&self.add(&sum, q), x));
        let c = self.scale(x, &self.dot(&self.add(&sum, p), y));
        self.sub(&self.add(&a, &b), &c)
    }

    fn quartic(
        &self,
        x: &Bispinor<F::Scalar>,
        y: &Bispinor<F::Scalar>,
        z: &Bispinor<F::Scalar>,
    ) -> Bispinor<F::Scalar> {
        let xy = self.dot(x, y);
        let xz = self.dot(x, z);
        let yz = self.dot(y, z);
        self.sub(
            &self.scale(y, &self.f.add(&xz, &xz)),
            &self.add(&self.scale(x, &yz), &self.scale(z, &xy)),
        )
    }

    fn inverse_square(
        &self,
        p: &Bispinor<F::Scalar>,
        start: usize,
        end: usize,
    ) -> Result<F::Scalar, SpinorError> {
        self.f
            .div(&self.f.integer(1), &wedge(self.f, &p[0], &p[1]))
            .ok_or(SpinorError::PropagatorPole { start, end })
    }

    fn dot(&self, a: &Bispinor<F::Scalar>, b: &Bispinor<F::Scalar>) -> F::Scalar {
        self.f.mul(
            &self.half,
            &self
                .f
                .sub(&wedge(self.f, &a[0], &b[1]), &wedge(self.f, &a[1], &b[0])),
        )
    }

    fn zero(&self) -> Bispinor<F::Scalar> {
        std::array::from_fn(|_| std::array::from_fn(|_| self.f.integer(0)))
    }

    fn add(&self, a: &Bispinor<F::Scalar>, b: &Bispinor<F::Scalar>) -> Bispinor<F::Scalar> {
        std::array::from_fn(|r| std::array::from_fn(|c| self.f.add(&a[r][c], &b[r][c])))
    }

    fn sub(&self, a: &Bispinor<F::Scalar>, b: &Bispinor<F::Scalar>) -> Bispinor<F::Scalar> {
        std::array::from_fn(|r| std::array::from_fn(|c| self.f.sub(&a[r][c], &b[r][c])))
    }

    fn scale(&self, a: &Bispinor<F::Scalar>, by: &F::Scalar) -> Bispinor<F::Scalar> {
        std::array::from_fn(|r| std::array::from_fn(|c| self.f.mul(&a[r][c], by)))
    }
}
