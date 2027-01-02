//! Box contraction for square systems. A Newton image contains all zeros
//! in a cell, independently of whether it proves that any zero exists.

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_algebra::ball::{
    Error, KrawczykBox, RealBall, Result, certify_unique_root_nd, interval_newton_step, linear,
};
use symrs_core::check_cancelled;

use super::model::Equation;
use super::rolle::{self, ScalarStep};

pub(super) struct System {
    equations: Vec<Equation>,
    partials: Vec<Vec<Equation>>,
    deficient: bool,
}

pub(super) enum Step {
    Empty,
    Unique {
        proof: Vec<RealBall>,
        enclosure: Vec<RealBall>,
    },
    Open(Vec<RealBall>),
    Deficient,
}

impl System {
    pub(super) fn new(equations: Vec<Equation>) -> Result<Self> {
        let n = equations.len();
        let mut partials = Vec::with_capacity(n);
        for equation in &equations {
            check_cancelled()?;
            let row = (0..n)
                .map(|axis| equation.partial(axis))
                .collect::<Result<Vec<_>>>()?;
            partials.push(row);
        }
        let deficient =
            equations.iter().enumerate().any(|(i, equation)| {
                equation.terms().is_empty() || equations[..i].contains(equation)
            }) || (0..n).any(|axis| partials.iter().all(|row| row[axis].terms().is_empty()));
        Ok(Self {
            equations,
            partials,
            deficient,
        })
    }

    pub(super) fn contract(
        &self,
        cell: &[RealBall],
        domain: &[RealBall],
        delta: &BigRational,
    ) -> Result<Step> {
        if cell.len() == 1 && !self.deficient {
            return Ok(
                match rolle::contract(&self.equations[0], &self.partials[0][0], &cell[0])? {
                    ScalarStep::Empty => Step::Empty,
                    ScalarStep::Unique(root) if root.width() <= *delta => Step::Unique {
                        proof: cell.to_vec(),
                        enclosure: vec![root],
                    },
                    ScalarStep::Unique(x) | ScalarStep::Possible(x) => Step::Open(vec![x]),
                },
            );
        }
        for equation in &self.equations {
            if !equation.evaluate(cell)?.contains_zero() {
                return Ok(Step::Empty);
            }
        }
        if self.deficient {
            return Ok(Step::Deficient);
        }

        let center = points(cell);
        let value = self.values(&center)?;
        let jacobian = self.jacobian(cell)?;
        let mut candidate = cell.to_vec();
        if let Some(inverse) = preconditioner(&jacobian)? {
            let map = KrawczykBox::new(cell, &value, &jacobian, &inverse)?;
            if !map.contract(&mut candidate)? {
                return Ok(Step::Empty);
            }
            if let Some((proof, enclosure)) = self.prove(cell, map, &inverse, delta)? {
                if value.iter().all(RealBall::is_exact_zero) {
                    return Ok(Step::Unique {
                        proof,
                        enclosure: center,
                    });
                }
                if covers(domain, &enclosure) && width(&enclosure) <= *delta {
                    return Ok(Step::Unique { proof, enclosure });
                }
            }
        }
        if !propagate(cell, &center, &value, &jacobian, &mut candidate)? {
            return Ok(Step::Empty);
        }
        Ok(Step::Open(candidate))
    }

    fn values(&self, region: &[RealBall]) -> Result<Vec<RealBall>> {
        self.equations.iter().map(|f| f.evaluate(region)).collect()
    }

    fn jacobian(&self, region: &[RealBall]) -> Result<Vec<Vec<RealBall>>> {
        self.partials
            .iter()
            .map(|row| row.iter().map(|df| df.evaluate(region)).collect())
            .collect()
    }

    fn prove(
        &self,
        cell: &[RealBall],
        map: KrawczykBox,
        inverse: &[Vec<BigRational>],
        delta: &BigRational,
    ) -> Result<Option<(Vec<RealBall>, Vec<RealBall>)>> {
        match map.certify() {
            Ok(image) => return Ok(Some((cell.to_vec(), image))),
            Err(Error::NoCertificate) => {}
            Err(error) => return Err(error),
        }
        // A zero on a shared face cannot be strictly interior to either child.
        // Prove uniqueness on a larger box, but require the final enclosure
        // to lie inside the requested domain before counting the root.
        let proof = cell
            .iter()
            .map(|x| inflate(x, delta))
            .collect::<Result<Vec<_>>>()?;
        let mut enclosure =
            match certify_unique_root_nd(&proof, inverse, |x| self.values(x), |x| self.jacobian(x))
            {
                Ok(image) => image,
                Err(Error::NoCertificate) => return Ok(None),
                Err(error) => return Err(error),
            };
        // The proved root need not lie in the child. Never clip this
        // enclosure to the child, even when its faces are exact rationals.
        while width(&enclosure) > *delta {
            check_cancelled()?;
            let previous = width(&enclosure);
            let values = self.values(&points(&enclosure))?;
            let jacobian = self.jacobian(&enclosure)?;
            let map = KrawczykBox::new(&enclosure, &values, &jacobian, inverse)?;
            if !map.contract(&mut enclosure)? {
                return Err(Error::NoCertificate);
            }
            let current = width(&enclosure);
            if &current + &current > previous {
                break;
            }
        }
        Ok(Some((proof, enclosure)))
    }
}

pub(super) fn covers(outer: &[RealBall], inner: &[RealBall]) -> bool {
    outer.iter().zip(inner).all(|(x, y)| x.encloses(y))
}

pub(super) fn width(cell: &[RealBall]) -> BigRational {
    cell.iter()
        .map(RealBall::width)
        .max()
        .expect("nonempty system")
}

fn points(cell: &[RealBall]) -> Vec<RealBall> {
    cell.iter()
        .map(|x| RealBall::from_rational(x.midpoint(), x.precision()))
        .collect()
}

fn preconditioner(jacobian: &[Vec<RealBall>]) -> Result<Option<Vec<Vec<BigRational>>>> {
    let midpoints: Vec<_> = jacobian.iter().map(|row| points(row)).collect();
    let inverse = linear::inverse(&midpoints, jacobian[0][0].precision())?;
    Ok(inverse.map(|rows| {
        rows.iter()
            .map(|row| row.iter().map(|x| x.midpoint().clone()).collect())
            .collect()
    }))
}

fn inflate(x: &RealBall, delta: &BigRational) -> Result<RealBall> {
    let mut extra = if x.radius().is_zero() {
        delta.clone()
    } else {
        x.radius().clone()
    };
    if !x.contains_zero() {
        let gap = x.midpoint().abs() - x.radius();
        extra = extra.min(gap / num_bigint::BigInt::from(2));
    }
    RealBall::from_midpoint_radius(x.midpoint().clone(), x.radius() + extra, x.precision())
}

/// For each equation and pivot i, solve the mean-value inclusion
/// `0 in F(m) + sum_j J_j(X) (x_j - m_j)` for coordinate i. This also
/// contracts systems whose midpoint Jacobian has no certified inverse.
fn propagate(
    cell: &[RealBall],
    center: &[RealBall],
    value: &[RealBall],
    jacobian: &[Vec<RealBall>],
    candidate: &mut [RealBall],
) -> Result<bool> {
    for (row, f) in jacobian.iter().zip(value) {
        for (i, slope) in row.iter().enumerate() {
            check_cancelled()?;
            if slope.contains_zero() {
                continue;
            }
            let mut residual = f.clone();
            for (j, partial) in row.iter().enumerate() {
                if i != j && !partial.is_exact_zero() {
                    residual = residual.add(&partial.mul(&candidate[j].sub(&center[j])));
                }
            }
            let image = interval_newton_step(&cell[i], &residual, slope)?;
            let Some(overlap) = candidate[i].intersect(&image) else {
                return Ok(false);
            };
            candidate[i] = overlap;
        }
    }
    Ok(true)
}
