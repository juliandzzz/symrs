//! Certified, fully split kernels and Vélu quotients over prime fields.

use std::collections::BTreeSet;

use super::{EccError, PrimeCurve, PrimePoint};

/// Maximum order of an explicitly represented Vélu kernel.
pub const MAX_VELU_KERNEL_ORDER: usize = 256;

/// A separable isogeny certified by a subgroup of rational points on the source.
#[derive(Clone, Debug)]
pub struct VeluIsogeny {
    source: PrimeCurve,
    target: PrimeCurve,
    kernel: Box<[PrimePoint]>,
}

/// Certifies an explicit kernel containing the identity and constructs its quotient.
///
/// # Errors
/// Rejects kernels outside the order bound, duplicates, points not on `source`,
/// and sets without the identity or without closure under addition.
pub fn velu_isogeny(source: &PrimeCurve, kernel: &[PrimePoint]) -> Result<VeluIsogeny, EccError> {
    require_kernel_order(kernel.len())?;
    let mut keys = BTreeSet::new();
    for p in kernel {
        source.require(p)?;
        if !keys.insert(p.coordinates()) {
            return Err(EccError::DuplicateKernelPoint);
        }
    }
    if !keys.contains(&None) {
        return Err(EccError::KernelNotSubgroup);
    }
    for (i, p) in kernel.iter().enumerate() {
        for q in &kernel[i..] {
            if !keys.contains(&source.add_same_curve(p, q).coordinates()) {
                return Err(EccError::KernelNotSubgroup);
            }
        }
    }
    Ok(VeluIsogeny::quotient(*source, kernel.to_vec()))
}

impl VeluIsogeny {
    /// Constructs the quotient by a cyclic subgroup of the specified exact order.
    ///
    /// # Errors
    /// Rejects orders outside the kernel bound or a point of different order.
    pub fn from_generator(generator: &PrimePoint, order: usize) -> Result<Self, EccError> {
        require_kernel_order(order)?;
        let source = generator.curve();
        let mut kernel = Vec::with_capacity(order);
        let mut point = source.identity();
        for i in 0..order {
            if i != 0 && point.is_identity() {
                return Err(EccError::WrongKernelGeneratorOrder { order });
            }
            kernel.push(point);
            point = source.add_same_curve(&point, generator);
        }
        if !point.is_identity() {
            return Err(EccError::WrongKernelGeneratorOrder { order });
        }
        Ok(Self::quotient(source, kernel))
    }

    /// Returns the curve on which the kernel was certified.
    pub fn source(&self) -> PrimeCurve {
        self.source
    }

    /// Returns the short Weierstrass equation of the normalized quotient.
    pub fn target(&self) -> PrimeCurve {
        self.target
    }

    /// Returns the subgroup, including the identity.
    pub fn kernel(&self) -> &[PrimePoint] {
        &self.kernel
    }

    /// Returns the degree of the separable isogeny, equal to the kernel order.
    pub fn degree(&self) -> usize {
        self.kernel.len()
    }

    /// Evaluates the quotient map at a point, sending kernel points to the identity.
    ///
    /// # Errors
    /// Returns [`EccError::DifferentCurves`] if the point is not on the source.
    pub fn evaluate(&self, point: &PrimePoint) -> Result<PrimePoint, EccError> {
        self.source.require(point)?;
        if self
            .kernel
            .binary_search_by_key(&point.coordinates(), PrimePoint::coordinates)
            .is_ok()
        {
            return Ok(self.target.identity());
        }
        let f = self.source.field();
        let (mut x, mut y) = point
            .coordinates()
            .expect("certified kernel contains the identity");
        for q in &self.kernel[1..] {
            let (qx, qy) = q
                .coordinates()
                .expect("only the first kernel entry is the identity");
            let sum = self.source.add_same_curve(point, q);
            let (sx, sy) = sum
                .coordinates()
                .expect("a point outside the subgroup cannot cancel a kernel point");
            x = f.add(x, f.subtract(sx, qx));
            y = f.add(y, f.subtract(sy, qy));
        }
        Ok(self
            .target
            .point(x, y)
            .expect("Vélu image satisfies the quotient equation"))
    }

    fn quotient(source: PrimeCurve, mut kernel: Vec<PrimePoint>) -> Self {
        kernel.sort_unstable_by_key(PrimePoint::coordinates);
        let f = source.field();
        let (a, b) = source.coefficients();
        let (mut t, mut w) = (0, 0);
        for q in &kernel[1..] {
            let (x, y) = q
                .coordinates()
                .expect("only the first kernel entry is the identity");
            let t_q = f.add(f.multiply(3, f.multiply(x, x)), a);
            // Summing over both Q and −Q splits the usual u_Q = 4y² contribution.
            let w_q = f.add(f.multiply(x, t_q), f.multiply(2, f.multiply(y, y)));
            t = f.add(t, t_q);
            w = f.add(w, w_q);
        }
        let a_new = f.subtract(a, f.multiply(5, t));
        let b_new = f.subtract(b, f.multiply(7, w));
        let target =
            PrimeCurve::new(f, a_new, b_new).expect("certified Vélu quotient is nonsingular");
        Self {
            source,
            target,
            kernel: kernel.into_boxed_slice(),
        }
    }
}

fn require_kernel_order(order: usize) -> Result<(), EccError> {
    if !(1..=MAX_VELU_KERNEL_ORDER).contains(&order) {
        return Err(EccError::InvalidKernelOrder {
            order,
            max: MAX_VELU_KERNEL_ORDER,
        });
    }
    Ok(())
}
