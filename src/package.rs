use crate::{
    abc, builtins,
    collections::{
        self,
        sorted::{self, debug},
    },
    constructors, decorators, iterators, mixins, option, result,
};
use pyo3::{
    prelude::*,
    types::{PyIterator, PyMapping, PySequence, PyString},
};
use pyo3_ext::{prelude::*, pylibs, types};
use sorted_rs::iter::PySortedIter;

/// All the submodules of `pyochain` that need to be initialized and added to the package.
#[derive(Debug, Clone, Copy)]
pub(super) enum Package {
    Option,
    Result,
    Iterator,
    Builtins,
    Abc,
    Collections,
    Constructors,
    Decorators,
    Mixins,
    Prelude,
    Sorted,
}
impl Package {
    const NAME: &str = "pyochain";
    pub(super) fn build(m: &Bound<'_, PyModule>) -> PyResult<()> {
        let py = m.py();
        pylibs::sys::add_module(Self::NAME, m)?;
        Self::build_modules(m)?;
        create_abcs(py)?;
        register_all(py)?;
        Ok(())
    }
    fn build_modules(m: &Bound<'_, PyModule>) -> PyResult<()> {
        Self::Option.add_to(m)?;
        Self::Result.add_to(m)?;
        Self::Builtins.add_to(m)?;
        let iterator = Self::Iterator.add_to(m)?;
        Self::Abc.add_to(m)?;
        Self::Mixins.add_to(m)?;
        Self::Constructors.add_to(m)?;
        Self::Decorators.add_to(m)?;
        Self::Collections
            .add_to(m)
            .and_then(|collections| Self::Sorted.add_to(&collections))?;
        Self::Prelude
            .add_to(m)
            .and_then(|prelude| prelude.add_submodule(&iterator))?;
        Ok(())
    }
    const fn in_submodule(self) -> bool {
        !matches!(self, Self::Sorted)
    }
    const fn name(self) -> &'static str {
        match self {
            Self::Option => "option",
            Self::Result => "result",
            Self::Iterator => "iterator",
            Self::Abc => "abc",
            Self::Builtins => "builtins",
            Self::Collections => "collections",
            Self::Constructors => "constructors",
            Self::Decorators => "decorators",
            Self::Mixins => "mixins",
            Self::Prelude => "prelude",
            Self::Sorted => "sorted",
        }
    }
    #[allow(clippy::too_many_lines)]
    fn init(self, m: &Bound<'_, PyModule>) -> PyResult<()> {
        let py = m.py();
        match self {
            Self::Option => {
                m.add_class::<option::PyochainOption>()?;
                m.add_class::<option::PyochainOptionType>()?;
                m.add_class::<option::PySome>()?;
                m.add_class::<option::PyNull>()?;
                m.add_class::<option::OptionUnwrapError>()?;
                m.add_function(wrap_pyfunction!(option::functions::then_if_some, m)?)?;
                m.add_function(wrap_pyfunction!(option::functions::then_if_true, m)?)?;
                m.add_function(wrap_pyfunction!(option::functions::new_option, m)?)?;
                option::NONE
                    .get_or_try_init(py, || Py::new(py, option::PyNull))
                    .and_then(|null| m.add("NONE", null))
            }
            Self::Result => {
                m.add_class::<result::PyoOk>()?;
                m.add_class::<result::PyoErr>()?;
                m.add_class::<result::ResultUnwrapError>()?;
                m.add_class::<result::PyochainResult>()?;
                m.add_class::<result::PyochainResultType>()
            }
            Self::Builtins => {
                m.add_class::<builtins::Range>()?;
                m.add_class::<builtins::Seq>()?;
                m.add_class::<builtins::PyoVec>()?;
                m.add_class::<builtins::Set>()?;
                m.add_class::<builtins::SetMut>()?;
                m.add_class::<builtins::Dict>()?;
                Ok(())
            }
            Self::Iterator => {
                m.add_class::<iterators::Iter>()?;
                m.add_class::<iterators::Peekable>()?;
                m.add_class::<iterators::window::MapWindow>()?;
                m.add_class::<iterators::window::MapWindowStar>()?;
                m.add_class::<iterators::window::MapWindowStarMedium>()?;
                m.add_function(wrap_pyfunction!(iterators::once, m)?)?;
                m.add_function(wrap_pyfunction!(iterators::once_with, m)?)?;
                m.add_function(wrap_pyfunction!(iterators::from_count, m)?)?;
                m.add_function(wrap_pyfunction!(iterators::from_fn, m)?)?;
                m.add_function(wrap_pyfunction!(iterators::repeat, m)?)?;
                m.add_function(wrap_pyfunction!(iterators::successors, m)?)?;
                m.add_function(wrap_pyfunction!(iterators::new, m)?)?;
                m.add_function(wrap_pyfunction!(iterators::from_iter, m)?)?;
                m.add_function(wrap_pyfunction!(iterators::of, m)?)?;
                m.add_function(wrap_pyfunction!(iterators::empty, m)?)?;

                Ok(())
            }
            Self::Abc => {
                m.add_class::<abc::PyoIterable>()?;
                m.add_class::<abc::PyoIterator>()?;
                m.add_class::<abc::PyoContainer>()?;
                m.add_class::<abc::PyoSized>()?;
                m.add_class::<abc::PyoCollection>()?;
                m.add_class::<abc::PyoReversible>()?;
                m.add_class::<abc::PyoSequence>()?;
                m.add_class::<abc::PyoMutableSequence>()?;
                m.add_class::<abc::PyoSet>()?;
                m.add_class::<abc::PyoMutableSet>()?;
                m.add_class::<abc::PyoMappingView>()?;
                m.add_class::<abc::PyoMapping>()?;
                m.add_class::<abc::PyoKeysView>()?;
                m.add_class::<abc::PyoValuesView>()?;
                m.add_class::<abc::PyoItemsView>()?;
                m.add_class::<abc::PyoMutableMapping>()
            }
            Self::Mixins => {
                m.add_class::<mixins::Checkable>()?;
                m.add_class::<mixins::Fluent>()?;
                m.add_class::<mixins::PyoPipe>()?;
                m.add_class::<mixins::PyoTap>()
            }
            Self::Prelude => {
                m.add_class::<builtins::Dict>()?;
                m.add_class::<builtins::Range>()?;
                m.add_class::<builtins::Seq>()?;
                m.add_class::<builtins::Set>()?;
                m.add_class::<builtins::SetMut>()?;
                m.add_class::<builtins::PyoVec>()?;
                m.add_class::<iterators::Iter>()?;
                m.add_class::<iterators::Peekable>()?;
                m.add_class::<option::PyochainOption>()?;
                m.add_class::<option::PyochainOptionType>()?;
                m.add_class::<option::PySome>()?;
                m.add_class::<option::PyNull>()?;
                m.add_class::<option::OptionUnwrapError>()?;
                m.add_class::<result::PyochainResult>()?;
                m.add_class::<result::PyochainResultType>()?;
                m.add_class::<result::PyoOk>()?;
                m.add_class::<result::PyoErr>()?;
                m.add_class::<result::ResultUnwrapError>()?;
                m.add_function(wrap_pyfunction!(option::functions::then_if_some, m)?)?;
                m.add_function(wrap_pyfunction!(option::functions::then_if_true, m)?)?;
                m.add_function(wrap_pyfunction!(option::functions::new_option, m)?)?;
                m.add("NONE", option::PyNull::get(py))?;
                m.add_function(wrap_pyfunction!(__install, m)?)
            }
            Self::Constructors => {
                m.add_class::<constructors::KwargsWrapper>()?;
                m.add_class::<constructors::ArgsWrapper>()?;
                m.add_class::<constructors::Wrapper>()?;
                m.add_class::<constructors::FromKwargs>()?;
                m.add_class::<constructors::FromArgs>()?;
                m.add_class::<constructors::FromIter>()
            }
            Self::Decorators => {
                m.add_class::<decorators::PyoCatch>()?;
                m.add_class::<decorators::PyoFrom>()?;
                m.add_class::<decorators::PyoInto>()
            }
            Self::Collections => {
                m.add_class::<collections::StableSet>()?;
                m.add_class::<collections::Deque>()?;
                m.add_class::<collections::PyoCounter>()?;
                m.add_class::<collections::Heap>()?;
                m.add_class::<collections::HeapMax>()?;
                m.add_class::<collections::HeapMin>()?;
                m.add_class::<collections::SliceView>()?;
                Ok(())
            }
            Self::Sorted => {
                sorted::iter::SortedIter::install(py);
                sorted::iter::SortedIterRev::install(py);
                sorted::iter::SortedIterBounded::install(py);
                sorted::iter::SortedIterBoundedRev::install(py);
                m.add_class::<sorted::SortedList>()?;
                m.add_class::<sorted::SortedKeyList>()?;
                m.add_class::<sorted::SortedSet>()?;
                m.add_class::<sorted::SortedKeySet>()?;
                m.add_class::<sorted::SortedDict>()?;
                m.add_class::<sorted::SortedKeyDict>()?;
                m.add_class::<sorted::SortedKeysView>()?;
                m.add_class::<sorted::SortedValuesView>()?;
                m.add_class::<sorted::SortedItemsView>()?;
                m.add_class::<sorted::SortedByKeyKeysView>()?;
                m.add_class::<sorted::SortedByKeyValuesView>()?;
                m.add_class::<sorted::SortedByKeyItemsView>()?;
                m.add_function(wrap_pyfunction!(debug::check_list, m)?)?;
                m.add_function(wrap_pyfunction!(debug::check_key_list, m)?)?;
                m.add_function(wrap_pyfunction!(debug::assert_list_empty, m)?)?;
                m.add_function(wrap_pyfunction!(debug::check_set, m)?)?;
                m.add_function(wrap_pyfunction!(debug::check_dict, m)?)
            }
        }
    }
    fn add_to<'py>(self, parent: &Bound<'py, PyModule>) -> PyResult<Bound<'py, PyModule>> {
        let name = self.name();
        let full_name = if self.in_submodule() {
            format!("{}.{name}", Self::NAME)
        } else {
            format!("{}.{}.{name}", Self::NAME, parent.name()?)
        };
        let module = PyModule::new(parent.py(), name)?;
        parent.add_submodule(&module)?;
        pylibs::sys::add_module(&full_name, &module)?;
        self.init(&module)?;
        Ok(module)
    }
}

#[pyfunction]
#[pyo3(pass_module)]
fn __install(prelude: &Bound<'_, PyModule>) -> PyResult<()> {
    let builtins = pylibs::modules::BUILTINS.import(prelude.py())?;
    prelude.index()?.iter().try_for_each(|name| {
        let name = name.cast_into::<PyString>()?;
        builtins.setattr(&name, prelude.getattr(&name)?)
    })
}

macro_rules! impl_abc {
    ($($builtin:ty => $pyochain:ty),* $(,)?) => {
        $(
            impl VirtualSubclass for $pyochain {}
            impl ABCMethods<'_> for $pyochain {}
        )*
        /// Switch every pyochain ABC to the `ABCMeta` metaclass,\
        /// and register it as a virtual subclass of its `collections.abc` counterpart.
        /// # Warning
        /// Must run **after** `init_all`.\
        /// Every pyclass extending a pyochain ABC has to exist before its metaclass is switched.
        fn create_abcs(py: Python<'_>) -> PyResult<()> {
            $(
                <$pyochain>::into_abc(py)?;
                <$builtin>::register::<$pyochain>(py)?;
            )*
            Ok(())
        }
    };
}
macro_rules! register {
    ($($parent:ty => [$($child:ty),+ $(,)?]),+ $(,)?) => {
        /// Register pyochain classes as virtual subclasses of the pyochain ABCs they can't inherit from, since pyclasses only have one base class.
        fn register_all(py: Python<'_>) -> PyResult<()> {
            $($(<$parent>::register::<$child>(py)?;)+)+
            Ok(())
        }
    };
}
impl_abc!(
    types::PyIterable => abc::PyoIterable,
    PyIterator => abc::PyoIterator,
    types::PySized => abc::PyoSized,
    types::PyContainer => abc::PyoContainer,
    types::PyCollection => abc::PyoCollection,
    types::PyReversible => abc::PyoReversible,
    PySequence => abc::PyoSequence,
    types::PyMutableSequence => abc::PyoMutableSequence,
    types::PyAbstractSet => abc::PyoSet,
    types::PyMutableSet => abc::PyoMutableSet,
    PyMapping => abc::PyoMapping,
    types::PyMutableMapping => abc::PyoMutableMapping,
    types::PyMappingView => abc::PyoMappingView,
    types::PyKeysView => abc::PyoKeysView,
    types::PyItemsView => abc::PyoItemsView,
    types::PyValuesView => abc::PyoValuesView,
);
register!(
    abc::PyoSized => [abc::PyoCollection],
    abc::PyoContainer => [abc::PyoCollection],
    abc::PyoReversible => [
        abc::PyoSequence,
        builtins::Dict,
        collections::PyoCounter,
        sorted::SortedDict,
        sorted::SortedKeyDict
    ],
    abc::PyoSequence => [sorted::SortedSet, sorted::SortedKeySet],
    abc::PyoMappingView => [abc::PyoKeysView, abc::PyoItemsView, abc::PyoValuesView],
    abc::PyoKeysView => [sorted::SortedKeysView, sorted::SortedByKeyKeysView],
    abc::PyoItemsView => [sorted::SortedItemsView, sorted::SortedByKeyItemsView],
    abc::PyoValuesView => [sorted::SortedValuesView, sorted::SortedByKeyValuesView],
);
