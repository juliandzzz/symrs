use std::collections::{BTreeMap, btree_map::Entry};

use num_rational::BigRational;

use crate::Symbol;
use crate::curves::CurveError;
use crate::curves::plane::FieldEquation;
use crate::extension::{AlgExtElem, AlgebraicExtension, ExtPoly};
use crate::polynomial::{CompactPoly, Monomial, Polynomial, PolynomialError};

use super::polygon::{NewtonEdge, NewtonPolygon, lower_polygon};
use super::residue_field::{ResidueRoot, exact, root_orbits};

pub(super) struct LocalPolynomial {
    field: AlgebraicExtension,
    terms: BTreeMap<(u32, u32), AlgExtElem>,
}

impl LocalPolynomial {
    pub(super) fn from_rational(
        polynomial: &Polynomial,
        axes: [&Symbol; 2],
        field: &AlgebraicExtension,
    ) -> Self {
        let [x_index, y_index] =
            axes.map(|axis| polynomial.variables().iter().position(|v| v == axis));
        let terms = polynomial
            .terms()
            .map(|(powers, coefficient)| {
                let i = x_index.map_or(0, |k| powers[k]);
                let j = y_index.map_or(0, |k| powers[k]);
                ((i, j), field.from_rational(coefficient.clone()))
            })
            .collect();
        Self {
            field: field.clone(),
            terms,
        }
    }

    pub(super) fn from_field(
        polynomial: &Polynomial,
        image: &AlgExtElem,
    ) -> Result<Self, CurveError> {
        let terms = FieldEquation::specialize(polynomial, image)?
            .into_iter()
            .map(|([x, y], c)| ((x, y), c))
            .collect();
        Ok(Self {
            field: image.field().clone(),
            terms,
        })
    }

    pub(super) fn term_count(&self) -> usize {
        self.terms.len()
    }

    pub(super) fn at_point(
        self,
        [x, y]: &[AlgExtElem; 2],
        term_limit: usize,
    ) -> Result<Self, CurveError> {
        if x.is_zero() && y.is_zero() {
            if self.terms.len() > term_limit {
                return Err(CurveError::LimitExceeded("Puiseux sparse terms"));
            }
            return Ok(self);
        }
        let xs = shifts(x, self.x_degree())?;
        let ys = shifts(y, self.y_degree())?;
        let mut shifted = Self::zero(&self.field);
        for (&(i, j), coefficient) in &self.terms {
            for (p, x) in &xs[i as usize] {
                symrs_core::check_cancelled()?;
                let cx = exact(coefficient.mul(x))?;
                for (q, y) in &ys[j as usize] {
                    shifted.add_term((*p, *q), exact(cx.mul(y))?, term_limit)?;
                }
            }
        }
        Ok(shifted)
    }

    pub(super) fn polygon(&self) -> Result<NewtonPolygon, CurveError> {
        lower_polygon(self.terms.keys().copied())
    }

    pub(super) fn vanishes_at_origin(&self) -> bool {
        !self.terms.contains_key(&(0, 0))
    }

    pub(super) fn projection_degree(&self) -> u32 {
        let (&(i, j), _) = self
            .terms
            .first_key_value()
            .expect("nonzero local polynomial");
        debug_assert_eq!(
            i, 0,
            "projection is finite after removing the vertical component"
        );
        j
    }

    pub(super) fn root_is_simple(&self) -> bool {
        self.terms.contains_key(&(0, 1))
    }

    pub(super) fn remove_coordinate_factor(&mut self, axis: usize) -> bool {
        let coordinate = |&(i, j): &(u32, u32)| [i, j][axis];
        let min = self
            .terms
            .keys()
            .map(coordinate)
            .min()
            .expect("nonzero local polynomial");
        if min == 0 {
            return false;
        }
        self.terms = std::mem::take(&mut self.terms)
            .into_iter()
            .map(|((i, j), c)| {
                let mut powers = [i, j];
                powers[axis] -= min;
                ((powers[0], powers[1]), c)
            })
            .collect();
        true
    }

    pub(super) fn edge_roots(&self, edge: &NewtonEdge) -> Result<Vec<ResidueRoot>, CurveError> {
        let [(i0, j0), (_, j1)] = edge.endpoints();
        let (p, q) = edge.exponent();
        let w = weight(i0, j0, p, q);
        let mut coefficients = crate::curves::dense_coefficients((j1 - j0) / q, self.field.zero())?;
        for (&(i, j), coefficient) in &self.terms {
            if weight(i, j, p, q) == w {
                coefficients[((j - j0) / q) as usize] = coefficient.clone();
            }
        }
        root_orbits(&exact(ExtPoly::new(&self.field, coefficients))?)
    }

    pub(super) fn transform(
        &self,
        edge: &NewtonEdge,
        root: &ResidueRoot,
        scale: &AlgExtElem,
        leading: &AlgExtElem,
        term_limit: usize,
    ) -> Result<Self, CurveError> {
        let (p, q) = edge.exponent();
        let [(i0, j0), _] = edge.endpoints();
        let w = weight(i0, j0, p, q);
        let ys = shifts(leading, self.y_degree())?;
        let mut next = Self::zero(root.value.field());
        let mut x_scales = BTreeMap::new();
        for (&(i, j), coefficient) in &self.terms {
            symrs_core::check_cancelled()?;
            let k = exponent(weight(i, j, p, q) - w)?;
            let x = match x_scales.entry(i) {
                Entry::Vacant(slot) => slot.insert(exact(scale.pow(i.into()))?),
                Entry::Occupied(slot) => slot.into_mut(),
            };
            let c = exact(root.lift(coefficient)?.mul(x))?;
            for (l, y) in &ys[j as usize] {
                next.add_term((k, *l), exact(c.mul(y))?, term_limit)?;
            }
        }
        if next.terms.contains_key(&(0, 0)) {
            return Err(CurveError::Arithmetic(
                "Puiseux characteristic root did not cancel",
            ));
        }
        Ok(next)
    }

    pub(super) fn evaluate(
        &self,
        x: &ExtPoly,
        y: &ExtPoly,
        base_image: &AlgExtElem,
        order: u32,
    ) -> Result<ExtPoly, CurveError> {
        let field = base_image.field();
        let xs = powers_through(field, x, self.x_degree(), order)?;
        let ys = powers_through(field, y, self.y_degree(), order)?;
        let mut value = ExtPoly::zero(field);
        for (&(i, j), c) in &self.terms {
            symrs_core::check_cancelled()?;
            let product = trunc_product(field, &xs[i as usize], &ys[j as usize], order)?;
            let coefficient = exact(c.map_generator(base_image))?;
            value = exact(value.add(&exact(product.scale(&coefficient))?))?;
        }
        Ok(value)
    }

    fn x_degree(&self) -> u32 {
        self.terms.keys().next_back().map_or(0, |&(i, _)| i)
    }

    fn y_degree(&self) -> u32 {
        self.terms.keys().map(|&(_, j)| j).max().unwrap_or(0)
    }

    fn zero(field: &AlgebraicExtension) -> Self {
        Self {
            field: field.clone(),
            terms: BTreeMap::new(),
        }
    }

    fn add_term(
        &mut self,
        powers: (u32, u32),
        c: AlgExtElem,
        limit: usize,
    ) -> Result<(), CurveError> {
        if !c.is_zero() {
            match self.terms.entry(powers) {
                Entry::Vacant(slot) => {
                    slot.insert(c);
                }
                Entry::Occupied(mut slot) => {
                    let sum = exact(slot.get().add(&c))?;
                    if sum.is_zero() {
                        slot.remove();
                    } else {
                        slot.insert(sum);
                    }
                }
            }
        }
        if self.terms.len() > limit {
            return Err(CurveError::LimitExceeded("Puiseux sparse terms"));
        }
        Ok(())
    }
}

pub(super) fn validate_input(
    polynomial: &Polynomial,
    axes: [&Symbol; 2],
    max_degree: u32,
    max_terms: usize,
) -> Result<(), CurveError> {
    if axes[0] == axes[1] || polynomial.variables().iter().any(|v| !axes.contains(&v)) {
        return Err(CurveError::InvalidInput(
            "expected a polynomial in the given distinct plane axes",
        ));
    }
    if polynomial.is_zero() {
        return Err(CurveError::InvalidInput(
            "zero does not define a plane curve",
        ));
    }
    if polynomial.term_count() > max_terms {
        return Err(CurveError::LimitExceeded("Puiseux sparse terms"));
    }
    if polynomial.terms().any(|(powers, _)| {
        powers.iter().map(|&n| u64::from(n)).sum::<u64>() > u64::from(max_degree)
    }) {
        return Err(CurveError::LimitExceeded("Puiseux input degree"));
    }
    Ok(())
}

pub(super) fn reduced_polynomial(
    polynomial: &Polynomial,
    limits: crate::GcdLimits,
) -> Result<Polynomial, CurveError> {
    let input = CompactPoly::from_polynomial(polynomial).0;
    let mut gcd = input.clone();
    for variable in 0..polynomial.variables().len() {
        let terms: BTreeMap<_, _> = polynomial
            .terms()
            .filter_map(|(powers, c)| {
                let n = powers[variable];
                if n == 0 {
                    return None;
                }
                let mut diff = powers.to_vec().into_boxed_slice();
                diff[variable] -= 1;
                Some((Monomial(diff), c * BigRational::from_integer(n.into())))
            })
            .collect();
        if terms.is_empty() {
            continue;
        }
        let derivative = CompactPoly::from_polynomial(&Polynomial {
            variables: polynomial.variables().to_vec(),
            terms,
        })
        .0;
        gcd = gcd
            .gcd_zp64_with_limits(&derivative, limits)
            .map_err(|error| match error {
                PolynomialError::Cancelled(e) => e.into(),
                PolynomialError::ResourceLimit(_) | PolynomialError::ExponentOverflow => {
                    CurveError::LimitExceeded("Puiseux square-free GCD")
                }
                _ => CurveError::Arithmetic("Puiseux square-free GCD failed"),
            })?;
        if gcd.term_count() == 1
            && gcd
                .to_polynomial()
                .terms()
                .all(|(powers, _)| powers.iter().all(|&n| n == 0))
        {
            return Ok(polynomial.clone());
        }
    }
    let quotient = input.div_exact(&gcd).map_err(|error| match error {
        PolynomialError::Cancelled(e) => e.into(),
        PolynomialError::ResourceLimit(_) | PolynomialError::ExponentOverflow => {
            CurveError::LimitExceeded("Puiseux square-free division")
        }
        _ => CurveError::Arithmetic("Puiseux square-free division failed"),
    })?;
    quotient
        .map(|q| q.to_polynomial())
        .ok_or(CurveError::Arithmetic(
            "Puiseux square-free GCD did not divide its input",
        ))
}

pub(super) fn exponent(value: u128) -> Result<u32, CurveError> {
    u32::try_from(value).map_err(|_| CurveError::LimitExceeded("Puiseux exponent"))
}

fn weight(i: u32, j: u32, p: u32, q: u32) -> u128 {
    u128::from(i) * u128::from(q) + u128::from(j) * u128::from(p)
}

fn shifts(amount: &AlgExtElem, degree: u32) -> Result<Vec<Vec<(u32, AlgExtElem)>>, CurveError> {
    let field = amount.field();
    if amount.is_zero() {
        return Ok((0..=degree).map(|n| vec![(n, field.one())]).collect());
    }
    let linear = exact(ExtPoly::new(field, vec![amount.clone(), field.one()]))?;
    let mut power = ExtPoly::one(field);
    let mut result = vec![vec![(0, field.one())]];
    for n in 1..=degree {
        symrs_core::check_cancelled()?;
        power = exact(power.mul(&linear))?;
        result.push(
            (0..=n)
                .filter_map(|i| {
                    let c = power.coefficient(i as usize);
                    (!c.is_zero()).then_some((i, c))
                })
                .collect(),
        );
    }
    Ok(result)
}

fn powers_through(
    field: &AlgebraicExtension,
    poly: &ExtPoly,
    degree: u32,
    order: u32,
) -> Result<Vec<ExtPoly>, CurveError> {
    let mut out = vec![ExtPoly::one(field)];
    for _ in 0..degree {
        symrs_core::check_cancelled()?;
        out.push(trunc_product(
            field,
            out.last().expect("contains power zero"),
            poly,
            order,
        )?);
    }
    Ok(out)
}

fn trunc_product(
    field: &AlgebraicExtension,
    a: &ExtPoly,
    b: &ExtPoly,
    order: u32,
) -> Result<ExtPoly, CurveError> {
    let product = exact(a.mul(b))?;
    if product
        .degree()
        .is_some_and(|degree| degree > order as usize)
    {
        exact(ExtPoly::new(
            field,
            (0..=order as usize)
                .map(|i| product.coefficient(i))
                .collect(),
        ))
    } else {
        Ok(product)
    }
}
