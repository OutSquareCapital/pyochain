use crate::{
    abc,
    builtins::PyoVec,
    iterators,
    traits::{IntoWrapper, PyWrapper},
};
use derive_more::{AsRef, From};
use either::Either;
use pyo3::{
    PyTypeInfo,
    prelude::*,
    types::{PyList, PyNotImplemented, PySlice, PyTuple, PyType},
};
use pyo3_ext::{prelude::*, pylibs, types::PyIterable};
use pyochain_macros::{BoundFromAny, py_abc, try_cast};
use tap::prelude::*;
/// Enum used to convert various types into a `PyList` for heap operations.
#[derive(BoundFromAny)]
enum IntoHeap<'py> {
    #[cast_exact]
    List(Bound<'py, PyList>),
    #[cast_exact]
    Vec(Bound<'py, PyoVec>),
    Iterable(Bound<'py, PyIterable>),
}
impl IntoHeap<'_> {
    fn convert<F: FnOnce(&Bound<'_, PyList>) -> PyResult<()>>(
        self,
        func: F,
    ) -> PyResult<Py<PyList>> {
        match self {
            Self::List(list) => {
                func(&list)?;
                Ok(list)
            }
            Self::Vec(vec) => {
                let py = vec.py();
                let inner = vec.get().as_ref().clone_ref(py).into_bound(py);
                func(&inner)?;
                Ok(inner)
            }
            Self::Iterable(iterable) => {
                let py = iterable.py();
                let list = PyList::type_object(py)
                    .call1((iterable,))
                    .map(|x| unsafe { x.cast_into_unchecked::<PyList>() })?;
                func(&list)?;
                Ok(list)
            }
        }
        .map(Bound::unbind)
    }
}
#[py_abc(HeapMin, HeapMax)]
trait HeapType: PyWrapper<Wrapped = PyList> {
    #[new]
    fn new(data: IntoHeap<'_>) -> PyResult<PyClassInitializer<Self>>;
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let name = Self::type_object(py).name()?;
        let repr = self.as_ref().bind(py).repr()?;
        Ok(format!("{name}({repr})"))
    }
    fn __reduce__<'py>(&self, py: Python<'py>) -> (Bound<'py, PyType>, (Bound<'py, PyTuple>,)) {
        (Self::type_object(py), (self.as_ref().bind(py).to_tuple(),))
    }
    fn replace<'py>(&self, item: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>>;
    fn push_pop<'py>(&self, item: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>>;
    fn push(&self, item: Bound<'_, PyAny>) -> PyResult<()>;

    #[pyo3(signature = (index=None))]
    fn pop<'py>(
        &self,
        py: Python<'py>,
        index: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>>;
    #[staticmethod]
    fn from_ref<'py>(py: Python<'py>, data: Bound<'_, PyList>) -> PyResult<Bound<'py, Self>>;
    fn __len__(&self, py: Python<'_>) -> usize {
        self.as_ref().bind(py).len()
    }

    fn __getitem__<'py>(
        &self,
        index: Bound<'py, PyAny>,
    ) -> PyResult<Either<Bound<'py, PyoVec>, Bound<'py, PyAny>>> {
        let list = self.as_ref().bind(index.py()).as_any();
        try_cast! {
            match index {
                Case::PySlice(slice) => list
                    .get_item(slice)
                    .map(|x| unsafe { x.cast_into_unchecked::<PyList>() })?
                    .into_wrapper()
                    .map(Either::Left),
                object => list.get_item(object).map(Either::Right),
            }
        }
    }

    fn __setitem__(&self, index: Bound<'_, PyAny>, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.as_ref()
            .bind(index.py())
            .as_any()
            .set_item(index, value)
    }

    fn __delitem__(&self, index: Bound<'_, PyAny>) -> PyResult<()> {
        self.as_ref().bind(index.py()).as_any().del_item(index)
    }

    fn __eq__<'py>(
        &self,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Either<bool, Bound<'py, PyNotImplemented>>> {
        let py = other.py();
        let inner = self.as_ref().bind(py);
        try_cast! {
            match other {
                CaseExact::HeapMax(x) | CaseExact::HeapMin(x) | CaseExact::PyoVec(x) => inner.eq(x.get().as_ref().bind(py)).map(Either::Left),
                Case::PyList(list) => inner.eq(list).map(Either::Left),
                _ => PyNotImplemented::from_cmp(py),
            }
        }
    }

    fn insert(&self, index: Bound<'_, PyAny>, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.as_ref()
            .bind(value.py())
            .call_method1("insert", (index, value))?;
        Ok(())
    }

    #[pyo3(signature = (*others, key=None, reverse=false))]
    fn merge<'py>(
        &self,
        others: Bound<'py, PyTuple>,
        key: Option<Bound<'py, PyAny>>,
        reverse: bool,
    ) -> PyResult<Bound<'py, iterators::Iter>> {
        let py = others.py();
        let args = self
            .as_ref()
            .clone_ref(py)
            .into_bound(py)
            .into_any()
            .pipe(std::iter::once)
            .chain(others.iter())
            .collect::<Vec<_>>()
            .into_iter()
            .collect_pytuple(py)?;
        pylibs::heapq::merge(args, key, reverse)?.into_wrapper()
    }
    #[pyo3(signature = (n, key=None))]
    fn n_smallest<'py>(
        &self,
        py: Python<'py>,
        n: isize,
        key: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, Self>> {
        pylibs::heapq::nsmallest(n, self.as_ref().bind(py).as_any(), key)
            .and_then(|x| Self::from_ref(py, x))
    }
    #[pyo3(signature = (n, key=None))]
    fn n_largest<'py>(
        &self,
        py: Python<'py>,
        n: isize,
        key: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, Self>> {
        pylibs::heapq::nlargest(n, self.as_ref().bind(py).as_any(), key)
            .and_then(|x| Self::from_ref(py, x))
    }
}
/// Present for typing purposes only.
#[pyclass(module = "pyochain.collections",frozen, generic, sequence, extends = abc::PyoMutableSequence, subclass)]
pub struct Heap;
#[derive(From, AsRef)]
#[pyclass(module = "pyochain.collections",frozen, generic, sequence, extends = Heap)]
pub struct HeapMin(Py<PyList>);
impl HeapType for HeapMin {
    fn new(data: IntoHeap<'_>) -> PyResult<PyClassInitializer<Self>> {
        data.convert(pylibs::heapq::heapify)
            .map(Self)
            .map(Init::init)
    }
    fn from_ref<'py>(py: Python<'py>, data: Bound<'_, PyList>) -> PyResult<Bound<'py, Self>> {
        data.unbind().pipe(Self).init().into_bound(py)
    }
    fn push(&self, item: Bound<'_, PyAny>) -> PyResult<()> {
        pylibs::heapq::heappush(self.as_ref().bind(item.py()), item)
    }
    fn pop<'py>(
        &self,
        py: Python<'py>,
        _index: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        pylibs::heapq::heappop(self.as_ref().bind(py))
    }
    fn replace<'py>(&self, item: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        pylibs::heapq::heapreplace(self.as_ref().bind(item.py()), item)
    }

    fn push_pop<'py>(&self, item: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        pylibs::heapq::heappushpop(self.as_ref().bind(item.py()), item)
    }
}
#[derive(From, AsRef)]
#[pyclass(module = "pyochain.collections",frozen, generic, sequence, extends = Heap)]
pub struct HeapMax(Py<PyList>);
impl HeapType for HeapMax {
    fn new(data: IntoHeap<'_>) -> PyResult<PyClassInitializer<Self>> {
        data.convert(pylibs::heapq::heapify_max)
            .map(Self)
            .map(Init::init)
    }
    fn from_ref<'py>(py: Python<'py>, data: Bound<'_, PyList>) -> PyResult<Bound<'py, Self>> {
        data.unbind().pipe(Self).init().into_bound(py)
    }
    fn push(&self, item: Bound<'_, PyAny>) -> PyResult<()> {
        let py = item.py();
        let inner = self.as_ref().bind(py);
        inner.append(item)?;
        self.siftdown(py, 0, inner.len() - 1)
    }
    fn pop<'py>(
        &self,
        py: Python<'py>,
        _index: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let inner = self.as_ref().bind(py);
        let lastelt = inner.pop(inner.len().saturating_sub(1))?;
        if inner.is_empty() {
            Ok(lastelt)
        } else {
            let returnitem = inner.get_item(0)?;
            inner.set_item(0, lastelt)?;
            self.siftup(py, 0)?;
            Ok(returnitem)
        }
    }

    fn replace<'py>(&self, item: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = item.py();
        let inner = self.as_ref().bind(py);
        let returnitem = inner.get_item(0)?; // raises appropriate IndexError if heap is empty
        inner.set_item(0, item)?;
        self.siftup(py, 0)?;
        Ok(returnitem)
    }
    fn push_pop<'py>(&self, item: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = item.py();
        let inner = self.as_ref().bind(py);
        if !(inner.is_empty()) && item.lt(inner.get_item(0)?)? {
            let returnitem = inner.get_item(0)?;
            inner.set_item(0, item)?;
            self.siftup(py, 0)?;
            Ok(returnitem)
        } else {
            Ok(item)
        }
    }
}
impl HeapMax {
    fn siftdown(&self, py: Python<'_>, startpos: usize, mut pos: usize) -> PyResult<()> {
        let inner = self.as_ref().bind(py);
        let newitem = inner.get_item(pos)?;
        // Follow the path to the root, moving parents down until finding a place
        // newitem fits.
        while pos > startpos {
            let parentpos = (pos - 1) >> 1;
            let parent = inner.get_item(parentpos)?;
            if parent.lt(&newitem)? {
                inner.set_item(pos, parent)?;
                pos = parentpos;
                continue;
            }
            break;
        }
        inner.set_item(pos, newitem)
    }

    fn siftup(&self, py: Python<'_>, mut pos: usize) -> PyResult<()> {
        let inner = self.as_ref().bind(py);
        let endpos = inner.len();
        let startpos = pos;
        let newitem = inner.get_item(pos)?;
        // Bubble up the larger child until hitting a leaf.
        let mut childpos = 2 * pos + 1; // leftmost child position
        while childpos < endpos {
            // Set childpos to index of larger child.
            let rightpos = childpos + 1;
            if rightpos < endpos && !(inner.get_item(rightpos)?.lt(inner.get_item(childpos)?)?) {
                childpos = rightpos;
            }
            // Move the larger child up.
            inner.set_item(pos, inner.get_item(childpos)?)?;
            pos = childpos;
            childpos = 2 * pos + 1;
        }
        // The leaf at pos is empty now.  Put newitem there, and bubble it up
        // to its final resting place (by sifting its parents down).
        inner.set_item(pos, newitem)?;
        self.siftdown(py, startpos, pos)
    }
}
