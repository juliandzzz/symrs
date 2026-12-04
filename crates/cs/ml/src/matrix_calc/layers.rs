use num_rational::BigRational;
use symrs::Expr;

use super::{Dimension, MatrixExpr, ScalarMap, Shape};

impl MatrixExpr {
    /// Row-wise softmax for a token-by-feature matrix. The denominator is
    /// broadcast by a matrix product, so its derivative couples all row entries.
    pub fn softmax(&self) -> Self {
        let exp = self.map(ScalarMap::Exp);
        exp.had_unchecked(
            &exp.row_sum_broadcast()
                .power(BigRational::from_integer((-1).into())),
        )
    }

    pub fn sigmoid(&self) -> Self {
        let ones = Self::fill(self.shape().clone(), Expr::integer(1));
        ones.add_unchecked(&self.scale(Expr::integer(-1)).map(ScalarMap::Exp))
            .power(BigRational::from_integer((-1).into()))
    }

    pub fn tanh(&self) -> Self {
        let minus_one = Self::fill(self.shape().clone(), Expr::integer(-1));
        self.scale(Expr::integer(2))
            .sigmoid()
            .scale(Expr::integer(2))
            .add_unchecked(&minus_one)
    }

    /// ReLU, with Fréchet derivatives defined only off its kink.
    pub fn relu(&self) -> Self {
        self.add_unchecked(&self.map(ScalarMap::Abs))
            .scale(Expr::rational(1, 2).expect("nonzero denominator"))
    }

    pub fn row_centered(&self) -> Self {
        self.add_unchecked(&self.row_mean_broadcast().scale(Expr::integer(-1)))
    }

    /// X / sqrt(mean(X²) + epsilon), independently for each row, before affine gain.
    /// Defined where the denominator is real and strictly positive.
    pub fn rms_norm(&self, epsilon: Expr) -> Self {
        let square_mean = self.had_unchecked(self).row_mean_broadcast();
        let moment = square_mean.add_unchecked(&Self::fill(self.shape().clone(), epsilon));
        self.had_unchecked(&moment.power(BigRational::new((-1).into(), 2.into())))
    }

    /// Center first, then normalize by the biased (population) row variance plus epsilon.
    pub fn layer_norm(&self, epsilon: Expr) -> Self {
        self.row_centered().rms_norm(epsilon)
    }

    fn row_mean_broadcast(&self) -> Self {
        let width = Self::extent(self.shape().cols.clone());
        width
            .power(BigRational::from_integer((-1).into()))
            .kronecker(&self.row_sum_broadcast())
    }

    fn row_sum_broadcast(&self) -> Self {
        let ones = Self::fill(
            Shape::new(self.shape().cols.clone(), Dimension::one()),
            Expr::integer(1),
        );
        self.mul_unchecked(&ones).mul_unchecked(&ones.transpose())
    }

    pub(super) fn power(&self, exponent: BigRational) -> Self {
        self.map(ScalarMap::Power(exponent))
    }
}
