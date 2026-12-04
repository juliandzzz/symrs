use super::*;
use crate::topology::symbolic_bloch::{Hopping, fourier_hamiltonian};
use symrs::{ExprExt, sym};

#[test]
fn tilted_massive_dirac_cone_has_exact_band_selective_curvature() -> Result<(), GeometryError> {
    let (x, y) = (sym("x"), sym("y"));
    let model = TwoBand {
        scalar: 8 * &x,
        pauli: [2 * &x, 3 * &y, 2.into()],
    };
    for (band, sign) in [(Band::Plus, -1), (Band::Minus, 1)] {
        let q = model.geometry(band, &Symbol::new("x"), &Symbol::new("y"))?;
        let at = |e: &Expr| {
            e.subs([(&x, 0_i64), (&y, 0_i64)])
                .map(|v| v.as_rational().cloned())
        };
        let rational = |n: i64, d: i64| Some(BigRational::new(n.into(), d.into()));
        assert_eq!(at(&q.curvature)?, rational(3 * sign, 4));
        assert_eq!(at(&q.metric[0])?, rational(1, 4));
        assert_eq!(at(&q.metric[1])?, rational(0, 1));
        assert_eq!(at(&q.metric[2])?, rational(9, 16));
        assert_eq!(at(&q.trace_bound_squares()[0])?, rational(-5, 16));
    }
    Ok(())
}

#[test]
fn degenerate_bands_have_no_quantum_geometry() {
    assert!(
        TwoBand {
            scalar: 1.into(),
            pauli: [0.into(), 0.into(), 0.into()]
        }
        .geometry(Band::Plus, &Symbol::new("x"), &Symbol::new("y"))
        .is_err()
    );
}

#[test]
fn fourier_hopping_is_paired_with_its_conjugate()
-> Result<(), crate::topology::symbolic_bloch::BlochError> {
    let h = fourier_hamiltonian(
        &[0.into(), 2.into()],
        &[Hopping {
            orbitals: (0, 1),
            cell: [0],
            amplitude: [1.into(), 3.into()],
        }],
        &[sym("k")],
    )?;
    let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    assert_eq!(h.entry(0, 1)?, 1 + 3 * &i);
    assert_eq!(h.entry(1, 0)?, 1 - 3 * &i);
    Ok(())
}
