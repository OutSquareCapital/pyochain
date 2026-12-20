# `pyochain.abc._sequences`

Classes:

| Name | Description |
| --- | --- |
| `PyoReversible` | Extends [`PyoIterable[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterable> "            PyoIterable") and `collections.abc.Reversible[T]`. |
| `DoubleEndedIterator` | An `Iterator` that can be reversed. |
| `PyoSequence` | Extends [`PyoCollection[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoCollection> "            PyoCollection") and `collections.abc.Sequence[T]`. |
| `PyoMutableSequence` | Extends [`PyoSequence[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_sequences/index.md#pyochain.abc._sequences.PyoSequence> "            PyoSequence") and `collections.abc.MutableSequence[T]`. |

## `PyoReversible`

Bases: `PyoIterable[T]`, `Protocol`

```

              flowchart TD
              pyochain.abc._sequences.PyoReversible[PyoReversible]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                




              click pyochain.abc._sequences.PyoReversible href "" "pyochain.abc._sequences.PyoReversible"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

Extends [`PyoIterable[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterable> "            PyoIterable") and `collections.abc.Reversible[T]`.

Methods:

| Name | Description |
| --- | --- |
| `rev` | Return an `Iterator` with the elements of the `Sequence` in reverse order. |

### `rev() -> PyoIterator[T]`

Return an `Iterator` with the elements of the `Sequence` in reverse order.

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[T]` | An `Iterator` with the elements in reverse order. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq, Range
>
> assert Seq(1, 2, 3).rev().collect(Seq) == Seq(3, 2, 1)
> assert Range(5).rev().collect(Seq) == Seq(4, 3, 2, 1, 0)
> ```

## `DoubleEndedIterator`

Bases: `PyoIterator[T]`, `Protocol`

```

              flowchart TD
              pyochain.abc._sequences.DoubleEndedIterator[DoubleEndedIterator]
              pyochain.abc._iterator.PyoIterator[PyoIterator]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.abc._iterator.PyoIterator --> pyochain.abc._sequences.DoubleEndedIterator
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._iterator.PyoIterator
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                





              click pyochain.abc._sequences.DoubleEndedIterator href "" "pyochain.abc._sequences.DoubleEndedIterator"
              click pyochain.abc._iterator.PyoIterator href "" "pyochain.abc._iterator.PyoIterator"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

An `Iterator` that can be reversed.

This is similar to [`PyoReversible`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_sequences/index.md#pyochain.abc._sequences.PyoReversible> "            PyoReversible"), but for iterators instead of sequences.

> [!NOTE]
>
> This currently is only provided for type checking purposes when using bounded sorted collections iterators.
>
> Proper support for this protocol will be added in the future (ABC handling, etc...)

**See Also**

- [irange](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/_sorted/_core/index.md#pyochain.collections._sorted._core.SortedCollection.irange> "            irange(minimum: T | None = None, maximum: T | None = None, inclusive: tuple[bool, bool] = (True, True)) -> DoubleEndedIterator[T]")
- [islice](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/_sorted/_core/index.md#pyochain.collections._sorted._core.SortedCollection.islice> "            islice(start: int | None = None, stop: int | None = None) -> DoubleEndedIterator[T]").

## `PyoSequence`

Bases: `PyoReversible[T]`, `PyoCollection[T]`, `Sequence[T]`

```

              flowchart TD
              pyochain.abc._sequences.PyoSequence[PyoSequence]
              pyochain.abc._sequences.PyoReversible[PyoReversible]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.abc._sequences.PyoReversible --> pyochain.abc._sequences.PyoSequence
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                



                pyochain.abc._collection.PyoCollection --> pyochain.abc._sequences.PyoSequence
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                




              click pyochain.abc._sequences.PyoSequence href "" "pyochain.abc._sequences.PyoSequence"
              click pyochain.abc._sequences.PyoReversible href "" "pyochain.abc._sequences.PyoReversible"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

Extends [`PyoCollection[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoCollection> "            PyoCollection") and `collections.abc.Sequence[T]`.

Is the shared ABC for concrete sequences: [`Seq`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Seq> "            Seq"), [`Range`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Range> "            Range") and [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Vec> "            Vec").

Any concrete subclass must implement the required `Sequence` dunder methods:

- `__getitem__`
- `__len__`
- `__contains__`
- `__iter__`

> [!NOTE]
>
> **Example**
>
> ```
> from collections.abc import Iterator
> from pyochain.abc import PyoSequence
> from pyochain import Seq, Some
>
> class MySeq(PyoSequence[int]):
>     def __init__(self, data: list[int]):
>         self._data = data
>     def __getitem__(self, index: int) -> int:
>         return self._data[index]
>
>     def __len__(self) -> int:
>         return len(self._data)
>
>     def __contains__(self, item: int) -> bool:
>         return item in self._data
>
>     def __iter__(self) -> Iterator[int]:
>         return iter(self._data)
>
> my_seq = MySeq([10, 20, 30])
> assert my_seq.first() == 10
> assert my_seq.get(2) == Some(30)
> ```

Methods:

| Name | Description |
| --- | --- |
| `first` | Return the first element of the `Sequence`. |
| `last` | Return the last element of the `Sequence`. |
| `get` | Return the element at the specified index as `Some(value)`, or `None` if the index is out of bounds. |

### `first() -> T`

Return the first element of the `Sequence`.

Returns:

| Type | Description |
| --- | --- |
| `T` | The first element of the `Sequence`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
> from pyochain.collections import StableSet
>
> data = Seq(1, 2)
> assert data.first() == 1
> # With an Iterator, the equivalent would be:
> assert data.iter().next().unwrap() == 1
> ```

### `last() -> T`

Return the last element of the `Sequence`.

This is similar to `my_sequence[-1]`.

Returns:

| Type | Description |
| --- | --- |
| `T` | The last element of the `Sequence`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> assert Seq(1, 2, 3).last() == 3
> ```

### `get(index: int | slice[int | None]) -> Option[T] | Option[Sequence[T]]`

```
get(index: int) -> Option[T]
```

```
get(index: slice[int | None]) -> Option[Sequence[T]]
```

Return the element at the specified index as `Some(value)`, or `None` if the index is out of bounds.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice[int \| None]` | The index or slice of the element to retrieve. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[T] \| Option[Sequence[T]]` | `Some(value)` if the index is valid, otherwise `None`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq, Some
>
> data = Seq(10, 20, 30)
> assert data.get(1) == Some(20)
> assert data.get(5).is_none()
> ```

## `PyoMutableSequence`

Bases: `PyoSequence[T]`, `MutableSequence[T]`

```

              flowchart TD
              pyochain.abc._sequences.PyoMutableSequence[PyoMutableSequence]
              pyochain.abc._sequences.PyoSequence[PyoSequence]
              pyochain.abc._sequences.PyoReversible[PyoReversible]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.abc._sequences.PyoSequence --> pyochain.abc._sequences.PyoMutableSequence
                                pyochain.abc._sequences.PyoReversible --> pyochain.abc._sequences.PyoSequence
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                



                pyochain.abc._collection.PyoCollection --> pyochain.abc._sequences.PyoSequence
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                





              click pyochain.abc._sequences.PyoMutableSequence href "" "pyochain.abc._sequences.PyoMutableSequence"
              click pyochain.abc._sequences.PyoSequence href "" "pyochain.abc._sequences.PyoSequence"
              click pyochain.abc._sequences.PyoReversible href "" "pyochain.abc._sequences.PyoReversible"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

Extends [`PyoSequence[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_sequences/index.md#pyochain.abc._sequences.PyoSequence> "            PyoSequence") and `collections.abc.MutableSequence[T]`.

This ABC is the base class for mutable sequence types in pyochain, such as [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Vec> "            Vec").

This class notably provides various methods inspired from Rust's `Vec` type, which provides memory-efficient in-place operations.

Any concrete subclass must implement the required `MutableSequence` dunder methods:

- `__getitem__`
- `__setitem__`
- `__delitem__`
- `__len__`
- `insert`

Methods:

| Name | Description |
| --- | --- |
| `extend` | Extend a `MutableSequence` with the contents of an `Iterable`. |
| `retain` | Retains only the elements specified by the *predicate*. |
| `truncate` | Shortens the `MutableSequence`, keeping the first *length* elements and dropping the rest. |
| `extract_if` | Creates an [`Iter`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Iter> "            Iter") which uses a *predicate* to determine if an element in `Self` should be removed. |
| `drain` | Removes the subslice indicated by the given *start* and *end* from the [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Vec> "            Vec"), returning an `Iterator` over the removed subslice. |

### `extend(values: Iterable[T]) -> None`

Extend a `MutableSequence` with the contents of an `Iterable`.

`Iterable::__iter__` returns an `Iterator` that produces a series of values, and a `MutableSequence` can also be thought of as a series of values.

This method bridges this gap, allowing you to *extend* a `MutableSequence` by including the contents of that `Iterable`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `values` | `Iterable[T]` | An `Iterable` of values to extend the `MutableSequence` with. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec, Range
>
> a = Vec(1, 2)
> b = Vec(3, 4)
> a.extend(b)
> assert a == Vec(1, 2, 3, 4)
>
> # extend and collect can be considered two sides of the same coin:
> collected = Range(5).iter().collect(Vec)
> extended = Vec()
> extended.extend(collected)
> assert collected == extended
> ```

### `retain(predicate: Callable[[T], bool]) -> None`

Retains only the elements specified by the *predicate*.

In other words, remove all elements for which the *predicate* function returns `False`.

This is similar to filtering, but operates in place, visiting each element exactly once in forward order.

Compared to `.iter().filter(predicate).collect(Seq)`, this avoids creating a new collection.

The order of the retained elements is preserved.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `predicate` | `Callable[[T], bool]` | A function that returns `True` for elements to keep and `False` for elements to remove. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec, Seq
>
> vec = Vec(1, 2, 3, 4)
> assert vec.retain(lambda x: x % 2 == 0) is None
> assert vec == Vec(2, 4)
> ```
>
> External state may be used to decide which elements to keep.
>
> ```
> vec = Vec(1, 2, 3, 4, 5)
> keep = Seq(False, True, True, False, True).iter()
> vec.retain(lambda _: next(keep))
> assert vec == Vec(2, 3, 5)
> ```

### `truncate(length: int) -> None`

Shortens the `MutableSequence`, keeping the first *length* elements and dropping the rest.

If *length* is greater or equal to the `MutableSequence` current `__len__()`, this has no effect.

`Vec::drain` can emulate `Vec::truncate`, but causes the excess elements to be returned instead of dropped.

This is equivalent to `del seq[length:]`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `length` | `int` | The length to truncate the `MutableSequence` to. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec
>
> # Truncating a five element vector to two elements:
> vec = Vec(1, 2, 3, 4, 5)
> vec.truncate(2)
> assert vec == Vec(1, 2)
> ```
>
> No truncation occurs when len is greater than the `MutableSequence` current length:
>
> ```
> vec = Vec(1, 2, 3)
> vec.truncate(8)
> assert vec == Vec(1, 2, 3)
> ```
>
> Truncating when len == 0 is equivalent to calling the clear method.
>
> ```
> vec = Vec(1, 2, 3)
> vec.truncate(0)
> assert vec.is_empty()
> ```

### `extract_if(predicate: Callable[[T], bool], start: int = 0, end: int | None = None) -> PyoIterator[T]`

Creates an [`Iter`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Iter> "            Iter") which uses a *predicate* to determine if an element in `Self` should be removed.

If the *predicate* returns `True`, the element is removed from `Self` and yielded.

If the *predicate* returns `False`, the element remains in `Self` and will not be yielded.

You can specify a range for the extraction.

If the returned `Iterator` is not exhausted, e.g. because it is dropped without iterating or the iteration short-circuits, then the remaining elements will be retained.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `predicate` | `Callable[[T], bool]` | A function that takes an element and returns `True` if it should be extracted, or `False` if it should be retained. | *required* |
| `start` | `int` | The starting index of the range to consider for extraction. Defaults to `0`. | `0` |
| `end` | `int \| None` | The ending index of the range to consider for extraction. Defaults to `None`, which means the end of `Self`. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[T]` | An `Iterator` that yields the extracted elements. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec
>
> data = (1, 2, 3, 4, 5)
> vec = Vec(data)
> extracted = vec.extract_if(lambda x: x % 2 == 0).collect(Vec)
> assert extracted == Vec(2, 4)
> assert vec == Vec(1, 3, 5)
> # Extracting with a range
> vec = Vec(data)
> extracted = vec.extract_if(lambda x: x % 2 == 0, 1, 4).collect(Vec)
> assert extracted == Vec(2, 4)
> assert vec == Vec(1, 3, 5)
> ```

### `drain(start: int | None = None, end: int | None = None) -> PyoIterator[T]`

Removes the subslice indicated by the given *start* and *end* from the [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Vec> "            Vec"), returning an `Iterator` over the removed subslice.

If the `Iterator` is dropped before being fully consumed, it drops the remaining removed elements.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `start` | `int \| None` | Starting index of the subslice to drain. Defaults to `0` if `None`. | `None` |
| `end` | `int \| None` | Ending index of the subslice to drain. Defaults to `len(self)` if `None`. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[T]` | An `Iterator` over the drained elements. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec
>
> v = Vec(1, 2, 3)
> u = v.drain(1).collect(Vec)
> assert v == Vec(
>     1,
> )
> assert u == Vec(2, 3)
> ```
>
> Fully consuming the `Iterator` removes all drained elements
>
> ```
> v = Vec(1, 2, 3)
> v.drain().collect(Vec)
> assert v.is_empty()
> ```
>
> Deleting the `Iterator` will also remove all drained elements.
>
> ```
> vec = Vec(1, 2, 3)
> iterator = vec.drain()
> del iterator
> assert vec.is_empty()
> ```
