use num_rational::Ratio;

pub trait RatioInteger {
    type Integer;
}

impl<T> RatioInteger for Ratio<T> {
    type Integer = T;
}
