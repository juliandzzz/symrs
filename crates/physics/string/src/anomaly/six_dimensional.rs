use std::num::NonZeroU32;

use num_rational::BigRational;
use num_traits::{Signed, Zero};

use super::polynomial::q;
use super::{AnomalyError, CharacteristicPolynomial as Poly, GaugeAlgebra, Invariant, TracePower};

/// Hypermultiplets in one representation of the full gauge algebra.
///
/// `trace2` and `trace4` are traces over the **entire** representation, in the
/// reference invariants of the ordered gauge factors. Include all mixed and
/// abelian terms for a product representation. To specify neutral matter use
/// dimension one and zero traces. Trace coefficients and representations
/// are supplied data; this module does not certify their representation-theoretic
/// origin or whether the representation admits a half-hypermultiplet.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Hypermultiplet {
    dimension: NonZeroU32,
    half_hypers: NonZeroU32,
    trace2: Poly,
    trace4: Poly,
}

impl Hypermultiplet {
    /// A full hypermultiplet counts as two units of `half_hypers`.
    ///
    /// # Errors
    /// Returns an error unless the traces have form degrees four and eight, respectively.
    pub fn new(
        dimension: NonZeroU32,
        half_hypers: NonZeroU32,
        trace2: Poly,
        trace4: Poly,
    ) -> Result<Self, AnomalyError> {
        for (trace, expected) in [(&trace2, 4), (&trace4, 8)] {
            if !trace.is_homogeneous(expected) {
                return Err(AnomalyError::WrongFormDegree { expected });
            }
        }
        Ok(Self {
            dimension,
            half_hypers,
            trace2,
            trace4,
        })
    }

    fn multiplicity(&self) -> BigRational {
        q(i64::from(self.half_hypers.get()), 2)
    }
}

/// Verified local polynomial identity `I₈ = (1/2) Ωᵢⱼ X₄ⁱ X₄ʲ`.
/// Does not test charge lattices, anomaly quantization or global anomalies.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GreenSchwarz6d {
    four_forms: Vec<Poly>,
    pairing: Vec<Vec<BigRational>>,
}

impl GreenSchwarz6d {
    pub fn four_forms(&self) -> &[Poly] {
        &self.four_forms
    }
    pub fn pairing(&self) -> &[Vec<BigRational>] {
        &self.pairing
    }
}

/// The irreducible gravitational count defect `H − V + 29 T − 273`.
/// Counts hypers with representation dimension and half-hyper weights, and
/// vectors with adjoint dimension. Zero is necessary for local cancellation.
pub fn gravitational_count_defect_6d(
    gauge: &GaugeAlgebra,
    tensors: u32,
    hypers: &[Hypermultiplet],
) -> BigRational {
    let h: BigRational = hypers
        .iter()
        .map(|hyper| hyper.multiplicity() * q(i64::from(hyper.dimension.get()), 1))
        .sum();
    h - BigRational::from_integer(gauge.dimension()) + q(29 * i64::from(tensors) - 273, 1)
}

/// Form-degree-eight local anomaly for one `N=(1,0)` gravity multiplet.
/// Hyperinos have positive chirality in the index convention; gauginos
/// and gravitini have negative chirality. The gravity multiplet contributes
/// `−[Â(ch(T_C)−1)]₈ + L₈/8`; each tensor multiplet gives `[Â−L/8]₈`.
///
/// # Errors
/// Returns an error if a matter trace contains a generator outside the supported
/// gauge basis (including gravity, a missing factor, or a redundant trace).
pub fn anomaly_polynomial_6d(
    gauge: &GaugeAlgebra,
    tensors: u32,
    hypers: &[Hypermultiplet],
) -> Result<Poly, AnomalyError> {
    spectrum_polynomial(
        gauge,
        tensors,
        hypers,
        gravitational_count_defect_6d(gauge, tensors, hypers),
    )
}

/// Certifies the supplied Green–Schwarz four-forms and exact tensor pairing.
///
/// # Errors
/// Returns an error if the gravitational count fails, the spectrum or four-forms
/// use invalid invariants, the pairing is not symmetric of signature `(1,T)`,
/// there are not `T+1` tensor slots, or the exact polynomial identity fails.
pub fn certify_green_schwarz_6d(
    gauge: &GaugeAlgebra,
    tensors: u32,
    hypers: &[Hypermultiplet],
    four_forms: &[Poly],
    pairing: &[Vec<BigRational>],
) -> Result<GreenSchwarz6d, AnomalyError> {
    let defect = gravitational_count_defect_6d(gauge, tensors, hypers);
    if !defect.is_zero() {
        return Err(AnomalyError::IrreducibleGravity6d { defect });
    }
    let anomaly = spectrum_polynomial(gauge, tensors, hypers, defect)?;
    validate_tensor_form(gauge, tensors, four_forms, pairing)?;
    if tensor_square(four_forms, pairing) != anomaly {
        return Err(AnomalyError::NonFactorizing6d);
    }
    Ok(GreenSchwarz6d {
        four_forms: four_forms.to_vec(),
        pairing: pairing.to_vec(),
    })
}

fn spectrum_polynomial(
    gauge: &GaugeAlgebra,
    tensors: u32,
    hypers: &[Hypermultiplet],
    defect: BigRational,
) -> Result<Poly, AnomalyError> {
    use TracePower::{Four, Two};
    let mut trace2 = gauge.adjoint_trace(Two).scale(&q(-1, 1));
    let mut trace4 = gauge.adjoint_trace(Four).scale(&q(-1, 1));
    for (index, hyper) in hypers.iter().enumerate() {
        if !uses_gauge_basis(&hyper.trace2, gauge) || !uses_gauge_basis(&hyper.trace4, gauge) {
            return Err(AnomalyError::InvalidMatterInvariant { index });
        }
        let multiplicity = hyper.multiplicity();
        trace2 = &trace2 + &hyper.trace2.scale(&multiplicity);
        trace4 = &trace4 + &hyper.trace4.scale(&multiplicity);
    }

    let p1 = Poly::invariant(Invariant::P1);
    let p2 = Poly::invariant(Invariant::P2);
    let reducible = q(9 - i64::from(tensors), 32) + &defect * q(7, 5760);
    let gravity = &(&p1 * &p1).scale(&reducible) + &p2.scale(&(defect * q(-1, 1440)));
    Ok(&(&gravity + &(&p1 * &trace2).scale(&q(-1, 48))) + &trace4.scale(&q(1, 24)))
}

fn uses_gauge_basis(poly: &Poly, gauge: &GaugeAlgebra) -> bool {
    poly.terms().all(|(monomial, _)| {
        monomial
            .iter()
            .all(|&invariant| gauge.supports_matter_invariant(invariant))
    })
}

fn validate_tensor_form(
    gauge: &GaugeAlgebra,
    tensors: u32,
    four_forms: &[Poly],
    pairing: &[Vec<BigRational>],
) -> Result<(), AnomalyError> {
    let expected = u64::from(tensors) + 1;
    let n = four_forms.len();
    if n as u64 != expected || pairing.len() != n || pairing.iter().any(|row| row.len() != n) {
        return Err(AnomalyError::WrongTensorShape { expected });
    }
    for (index, form) in four_forms.iter().enumerate() {
        if !form.is_homogeneous(4) {
            return Err(AnomalyError::WrongFormDegree { expected: 4 });
        }
        if !form.terms().all(|(monomial, _)| {
            monomial.iter().all(|&invariant| {
                invariant == Invariant::P1 || gauge.supports_matter_invariant(invariant)
            })
        }) {
            return Err(AnomalyError::InvalidFourFormInvariant { index });
        }
    }
    if (0..n).any(|i| (0..i).any(|j| pairing[i][j] != pairing[j][i])) {
        return Err(AnomalyError::NonSymmetricTensorPairing);
    }
    if !has_lorentzian_signature(pairing) {
        return Err(AnomalyError::WrongTensorSignature { tensors });
    }
    Ok(())
}

fn tensor_square(four_forms: &[Poly], pairing: &[Vec<BigRational>]) -> Poly {
    let mut product = Poly::default();
    for (i, (form, row)) in four_forms.iter().zip(pairing).enumerate() {
        if !row[i].is_zero() {
            product = &product + &(form * form).scale(&(&row[i] * q(1, 2)));
        }
        for (other, coefficient) in four_forms[..i].iter().zip(&row[..i]) {
            if !coefficient.is_zero() {
                product = &product + &(form * other).scale(coefficient);
            }
        }
    }
    product
}

fn has_lorentzian_signature(pairing: &[Vec<BigRational>]) -> bool {
    let mut matrix = pairing.to_vec();
    let n = matrix.len();
    let mut positives = 0;
    for k in 0..n {
        let Some(pivot) = nonzero_diagonal(&mut matrix, k) else {
            return false;
        };
        matrix.swap(k, pivot);
        for row in &mut matrix {
            row.swap(k, pivot);
        }
        let diagonal = matrix[k][k].clone();
        if diagonal.is_positive() {
            positives += 1;
            if positives > 1 {
                return false;
            }
        }
        // Exact Schur complement: congruence splits off the pivot without changing inertia.
        for i in k + 1..n {
            let ratio = &matrix[i][k] / &diagonal;
            for j in i..n {
                let entry = &matrix[i][j] - &ratio * &matrix[k][j];
                matrix[i][j] = entry.clone();
                matrix[j][i] = entry;
            }
        }
    }
    positives == 1
}

// If the real symmetric form is nonzero but has zero diagonal, e_i + e_j
// has a nonzero norm for any nonzero (i,j) entry.
fn nonzero_diagonal(matrix: &mut [Vec<BigRational>], start: usize) -> Option<usize> {
    let n = matrix.len();
    if let Some(i) = (start..n).find(|&i| !matrix[i][i].is_zero()) {
        return Some(i);
    }
    let (i, j) = (start..n)
        .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
        .find(|&(i, j)| !matrix[i][j].is_zero())?;
    for k in start..n {
        if k != i {
            let entry = &matrix[i][k] + &matrix[j][k];
            matrix[i][k] = entry.clone();
            matrix[k][i] = entry;
        }
    }
    matrix[i][i] = &matrix[i][j] * q(2, 1);
    Some(i)
}
