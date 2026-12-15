pub use pyo3::prelude::*;
use pyo3::{
    PyTypeInfo, intern,
    types::{DerefToPyAny, PyFrozenSet, PySet},
};

use crate::ext_methods::{copy_method, pyany::PyAnyExtMethods};
pub trait BuiltinSet: PyTypeInfo + DerefToPyAny {}
impl BuiltinSet for PySet {}
impl BuiltinSet for PyFrozenSet {}
pub trait PySetExtMethods<'py>: Sized {
    fn copy(&self) -> PyResult<Self>;
    fn difference<T: IntoPyObject<'py>>(&self, other: T) -> PyResult<Self>;
    fn difference_fast<S: BuiltinSet>(&self, other: &Bound<'py, S>) -> PyResult<Self>;
    fn isdisjoint<T: IntoPyObject<'py>>(&self, s: T) -> PyResult<bool>;
    fn issubset<T: IntoPyObject<'py>>(&self, other: T) -> PyResult<bool>;
    fn issubset_fast<S: BuiltinSet>(&self, other: &Bound<'py, S>) -> PyResult<bool>;
    fn issuperset<T: IntoPyObject<'py>>(&self, other: T) -> PyResult<bool>;
    fn issuperset_fast<S: BuiltinSet>(&self, other: &Bound<'py, S>) -> PyResult<bool>;
    fn intersection<T: IntoPyObject<'py>>(&self, s: T) -> PyResult<Self>;
    fn intersection_fast<S: BuiltinSet>(&self, other: &Bound<'py, S>) -> PyResult<Self>;
    fn symmetric_difference<T: IntoPyObject<'py>>(&self, other: T) -> PyResult<Self>;
    fn symmetric_difference_fast<S: BuiltinSet>(&self, other: &Bound<'py, S>) -> PyResult<Self>;
    fn union<T: IntoPyObject<'py>>(&self, other: T) -> PyResult<Self>;
    fn union_fast<S: BuiltinSet>(&self, other: &Bound<'py, S>) -> PyResult<Self>;
}
pub trait PySetExtMethodsMut<'py>: PySetExtMethods<'py> {
    fn difference_update<O: IntoPyObject<'py>>(&self, s: O) -> PyResult<()>;
    fn difference_update_fast(&self, other: &Bound<'py, impl BuiltinSet>) -> PyResult<()>;
    fn intersection_update<O: IntoPyObject<'py>>(&self, s: O) -> PyResult<()>;
    fn intersection_update_fast(&self, other: &Bound<'py, impl BuiltinSet>) -> PyResult<()>;
    fn insert<T: IntoPyObject<'py>>(&self, element: T) -> PyResult<bool>;
    fn remove<T: IntoPyObject<'py>>(&self, element: T) -> PyResult<()>;
    fn symmetric_difference_update<T: IntoPyObject<'py>>(&self, s: T) -> PyResult<()>;
    fn symmetric_difference_update_fast(&self, other: &Bound<'py, impl BuiltinSet>)
    -> PyResult<()>;
    fn update<O: IntoPyObject<'py>>(&self, s: O) -> PyResult<()>;
    fn update_fast(&self, other: &Bound<'py, impl BuiltinSet>) -> PyResult<()>;
}
impl<'py> PySetExtMethodsMut<'py> for Bound<'py, PySet> {
    fn difference_update<T: IntoPyObject<'py>>(&self, s: T) -> PyResult<()> {
        self.call_method1(intern!(self.py(), "difference_update"), (s,))?;
        Ok(())
    }
    fn intersection_update<T: IntoPyObject<'py>>(&self, s: T) -> PyResult<()> {
        self.call_method1(intern!(self.py(), "intersection_update"), (s,))?;
        Ok(())
    }
    fn insert<T: IntoPyObject<'py>>(&self, element: T) -> PyResult<bool> {
        let len = self.len();
        self.add(element)?;
        Ok(self.len() > len)
    }
    fn remove<T: IntoPyObject<'py>>(&self, element: T) -> PyResult<()> {
        self.call_method1(intern!(self.py(), "remove"), (element,))?;
        Ok(())
    }
    fn symmetric_difference_update<T: IntoPyObject<'py>>(&self, s: T) -> PyResult<()> {
        self.call_method1(intern!(self.py(), "symmetric_difference_update"), (s,))?;
        Ok(())
    }
    fn update<T: IntoPyObject<'py>>(&self, s: T) -> PyResult<()> {
        self.call_method1(intern!(self.py(), "update"), (s,))?;
        Ok(())
    }
    fn difference_update_fast(&self, other: &Bound<'py, impl BuiltinSet>) -> PyResult<()> {
        self.isub(other)?;
        Ok(())
    }
    fn intersection_update_fast(&self, other: &Bound<'py, impl BuiltinSet>) -> PyResult<()> {
        self.iand(other)?;
        Ok(())
    }
    fn symmetric_difference_update_fast(
        &self,
        other: &Bound<'py, impl BuiltinSet>,
    ) -> PyResult<()> {
        self.ixor(other)?;
        Ok(())
    }
    fn update_fast(&self, other: &Bound<'py, impl BuiltinSet>) -> PyResult<()> {
        self.ior(other)?;
        Ok(())
    }
}
impl<'py, U: BuiltinSet> PySetExtMethods<'py> for Bound<'py, U> {
    fn copy(&self) -> PyResult<Self> {
        copy_method(self)
    }
    fn isdisjoint<T: IntoPyObject<'py>>(&self, s: T) -> PyResult<bool> {
        self.call_method1(intern!(self.py(), "isdisjoint"), (s,))
            .map(|x| unsafe { x.cast_into_unchecked() })
            .map(|x| x.is_true())
    }
    fn issubset<T: IntoPyObject<'py>>(&self, other: T) -> PyResult<bool> {
        self.call_method1(intern!(self.py(), "issubset"), (other,))
            .map(|x| unsafe { x.cast_into_unchecked() })
            .map(|x| x.is_true())
    }
    fn issuperset<T: IntoPyObject<'py>>(&self, other: T) -> PyResult<bool> {
        self.call_method1(intern!(self.py(), "issuperset"), (other,))
            .map(|x| unsafe { x.cast_into_unchecked() })
            .map(|x| x.is_true())
    }
    fn issubset_fast<S: BuiltinSet>(&self, other: &Bound<'py, S>) -> PyResult<bool> {
        self.le(other)
    }
    fn issuperset_fast<S: BuiltinSet>(&self, other: &Bound<'py, S>) -> PyResult<bool> {
        self.ge(other)
    }
    fn intersection<T: IntoPyObject<'py>>(&self, s: T) -> PyResult<Self> {
        self.call_method1(intern!(self.py(), "intersection"), (s,))
            .map(|x| unsafe { x.cast_into_unchecked() })
    }
    fn intersection_fast<S: BuiltinSet>(&self, other: &Bound<'py, S>) -> PyResult<Self> {
        self.bitand(other)
            .map(|x| unsafe { x.cast_into_unchecked() })
    }
    fn union<T: IntoPyObject<'py>>(&self, other: T) -> PyResult<Self> {
        self.call_method1(intern!(self.py(), "union"), (other,))
            .map(|x| unsafe { x.cast_into_unchecked() })
    }
    fn union_fast<S: BuiltinSet>(&self, other: &Bound<'py, S>) -> PyResult<Self> {
        self.bitor(other)
            .map(|x| unsafe { x.cast_into_unchecked() })
    }
    fn difference<T: IntoPyObject<'py>>(&self, other: T) -> PyResult<Self> {
        self.call_method1(intern!(self.py(), "difference"), (other,))
            .map(|x| unsafe { x.cast_into_unchecked() })
    }
    fn difference_fast<S: BuiltinSet>(&self, other: &Bound<'py, S>) -> PyResult<Self> {
        self.sub(other).map(|x| unsafe { x.cast_into_unchecked() })
    }
    fn symmetric_difference<T: IntoPyObject<'py>>(&self, other: T) -> PyResult<Self> {
        self.call_method1(intern!(self.py(), "symmetric_difference"), (other,))
            .map(|x| unsafe { x.cast_into_unchecked() })
    }
    fn symmetric_difference_fast<S: BuiltinSet>(&self, other: &Bound<'py, S>) -> PyResult<Self> {
        self.bitxor(other)
            .map(|x| unsafe { x.cast_into_unchecked() })
    }
}
