//! Declarative PyO3 wrappers for native resource budgets.

// `fields` and `accessors` expose getters; `builders` is write-only. Nested
// policies use `keywords` to keep their initialization logic with the domain.
macro_rules! py_limits {
    (
        $name:ident($native:ty);
        $mode:ident $args:tt $(=> $body:block)?
        $(unbounded: $doc:literal;)?
        $(html($title:literal, $subtitle:literal) |$limits:ident| {
            $($label:literal => $value:expr),+ $(,)?
        })?
    ) => {
        impl $name {
            pub(crate) fn native(limits: Option<&Self>) -> $native {
                limits.map(|limits| limits.0).unwrap_or_default()
            }
        }

        $crate::support::py_limits!(@new $name, $native, $mode $args $(=> $body)?);

        $(
            #[pyo3::pymethods]
            impl $name {
                #[doc = $doc]
                #[staticmethod]
                fn unbounded() -> Self {
                    Self(<$native>::unbounded())
                }
            }
        )?

        $(
            #[pyo3::pymethods]
            impl $name {
                fn _repr_html_(&self) -> String {
                    let $limits = &self.0;
                    $crate::display::html::card($title, $subtitle, &[
                        $(($label, ($value).to_string())),+
                    ])
                }
            }
        )?
    };

    (@new $name:ident, $native:ty, fields {
        $($(#[$attr:meta])* $arg:ident: $ty:ty $(=> $parent:ident.$field:ident)?),+ $(,)?
    }) => {
        #[pyo3::pymethods]
        impl $name {
            #[new]
            #[pyo3(signature = (*, $($arg=None),+))]
            #[allow(clippy::too_many_arguments, reason = "each native budget is an independent Python keyword")]
            fn new($($arg: Option<$ty>),+) -> Self {
                let mut limits = <$native>::default();
                $(if let Some(value) = $arg {
                    $crate::support::py_limits!(@field limits, $arg $(=> $parent.$field)?) = value;
                })+
                Self(limits)
            }

            $(
                $(#[$attr])*
                #[getter]
                fn $arg(&self) -> $ty {
                    $crate::support::py_limits!(@field self.0, $arg $(=> $parent.$field)?)
                }
            )+
        }
    };
    (@field $obj:expr, $arg:ident) => { $obj.$arg };
    (@field $obj:expr, $arg:ident => $parent:ident.$field:ident) => { $obj.$parent.$field };

    (@new $name:ident, $native:ty, accessors {
        $($arg:ident: $ty:ty => $setter:ident),+ $(,)?
    }) => {
        $crate::support::py_limits!(@new $name, $native, builders { $($arg: $ty => $setter),+ });

        #[pyo3::pymethods]
        impl $name {
            $(
                #[getter]
                fn $arg(&self) -> $ty { self.0.$arg() }
            )+
        }
    };

    (@new $name:ident, $native:ty, builders {
        $($arg:ident: $ty:ty => $setter:ident),+ $(,)?
    }) => {
        $crate::support::py_limits!(@new $name, $native, keywords {
            $($arg: Option<$ty> = None),+
        } => {
            let mut limits = <$native>::default();
            $(if let Some(value) = $arg {
                limits = limits.$setter(value);
            })+
            Self(limits)
        });
    };

    (@new $name:ident, $native:ty, keywords {
        $($arg:ident: $ty:ty = $default:tt),+ $(,)?
    } => $body:block) => {
        #[pyo3::pymethods]
        impl $name {
            #[new]
            #[pyo3(signature = (*, $($arg=$default),+))]
            #[allow(clippy::too_many_arguments, reason = "each native budget is an independent Python keyword")]
            fn new($($arg: $ty),+) -> Self $body
        }
    };

    (@new $name:ident, $native:ty, required { $($arg:ident: $ty:ty),+ $(,)? }) => {
        #[pyo3::pymethods]
        impl $name {
            #[new]
            fn new($($arg: $ty),+) -> Self {
                Self(<$native>::new($($arg),+))
            }
        }
    };
}

pub(crate) use py_limits;
