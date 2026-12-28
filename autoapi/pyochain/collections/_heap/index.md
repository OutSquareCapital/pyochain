# `pyochain.collections._heap`

Classes:

| Name | Description |
| --- | --- |
| `Heap` | Abstract base class for heaps. |
| `HeapMin` | Heap implementation that maintains the smallest element at the top. |
| `HeapMax` | Heap implementation that maintains the largest element at the top. |

## `Heap[T: SupportsRichComparison]`

Bases: `PyoMutableSequence[T]`, `ABC`

```

              flowchart TD
              pyochain.collections._heap.Heap[Heap]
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

                              pyochain.abc._sequences.PyoMutableSequence --> pyochain.collections._heap.Heap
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
                






              click pyochain.collections._heap.Heap href "" "pyochain.collections._heap.Heap"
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

Abstract base class for heaps.

Methods:

| Name | Description |
| --- | --- |
| `from_ref` | Create a `Heap` instance from an existing `list` without copying. |
| `push` | Push item onto heap, maintaining the heap invariant. |
| `replace` | Pop and return the current smallest value, and add the new item. |
| `push_pop` | Fast version of a heappush followed by a heappop. |
| `pop` | Pop the smallest item off the heap, maintaining the heap invariant. |
| `merge` | Merge *self* and *others* into a single sorted output. |
| `n_smallest` | Find the *n* smallest elements in a dataset. |
| `n_largest` | Find the *n* largest elements in a dataset. |

### `from_ref[S: SupportsRichComparison](data: list[S]) -> Heap[S]`

Create a `Heap` instance from an existing `list` without copying.

Assumes that the provided list already satisfies the corresponding heap invariant.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `data` | `list[S]` | A `list` that already satisfies the corresponding heap invariant. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Heap[S]` | A new `Heap` instance. |

### `push(item: T) -> None`

Push item onto heap, maintaining the heap invariant.

### `replace(item: T) -> T`

Pop and return the current smallest value, and add the new item.

This is more efficient than [`pop()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/_heap/index.md#pyochain.collections._heap.Heap.pop> "            pop(_index: int = -1) -> T           abstractmethod   ") followed by [`push()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/_heap/index.md#pyochain.collections._heap.Heap.push> "            push(item: T) -> None           abstractmethod   "), and can be more appropriate when using a fixed-size heap.

Note that the value returned may be larger than item!

That constrains reasonable uses of this routine unless written as part of a conditional replacement:

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections import HeapMin
>
> heap = HeapMin([1, 2, 3])
> item = 4
> item = heap.replace(item) if item > heap[0] else item
> assert heap == HeapMin([2, 4, 3])
> ```

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `item` | `T` | The new item to be added to the heap. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `T` | The smallest item from the heap. |

### `push_pop(item: T) -> T`

Fast version of a heappush followed by a heappop.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `item` | `T` | The new item to be added to the heap. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `T` | The smallest item from the `Heap`. |

### `pop(_index: int = -1) -> T`

Pop the smallest item off the heap, maintaining the heap invariant.

> [!WARNING]
>
> *index* is kept to maintain compatibility with the `collections.abc.MutableSequence` interface, but it is ignored.
>
> The smallest item is always popped.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `_index` | `int` | Ignored. | `-1` |

Returns:

| Type | Description |
| --- | --- |
| `T` | The smallest item from the heap. |

### `merge[S: SupportsRichComparison](*others: Iterable[S], key: Callable[[T | S], SupportsRichComparison] | None = None, reverse: bool = False) -> PyoIterator[T | S]`

Merge *self* and *others* into a single sorted output.

Similar to `vec.iter().chain(*others).sort()`, but:

- returns an `Iterator`
- does not pull the data into memory all at once
- assumes that each of the input streams is already sorted (smallest to largest).

```
from pyochain.collections import HeapMin

base = [1, 3, 5, 7]
x = HeapMin(base).merge([0, 2, 4, 8], [5, 10, 15, 20], [], [25]).collect(list)
assert x == [0, 1, 2, 3, 4, 5, 5, 7, 8, 10, 15, 20, 25]
```

If *key* is not `None`, applies a key function to each element to determine its sort order.

```
others = ["cat", "fish", "kangaroo"]
x = HeapMin(["dog", "horse"]).merge(others, key=len).collect(list)
assert x == ["dog", "cat", "fish", "horse", "kangaroo"]
```

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `*others` | `Iterable[S]` | Other sorted iterables to merge with *self*. | `()` |
| `key` | `Callable[[T \| S], SupportsRichComparison] \| None` | A function that extracts a comparison key from each element. Defaults to `None`. | `None` |
| `reverse` | `bool` | If `True`, the merged output will be in descending order. Defaults to `False`. | `False` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[T \| S]` | A generator that yields the merged sorted elements from the input iterables. |

### `n_smallest(n: int, key: Callable[[T], SupportsRichComparison] | None = None) -> Self`

```
n_smallest(
    n: int, key: Callable[[T], SupportsRichComparison]
) -> Self
```

```
n_smallest(n: int, key: None = None) -> Self
```

Find the *n* smallest elements in a dataset.

Equivalent to: `iterator.sort(key=key)[:n]`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `n` | `int` | The number of smallest elements to retrieve. | *required* |
| `key` | `Callable[[T], SupportsRichComparison] \| None` | A function that extracts a comparison key from each element. Defaults to `None`. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `Heap` instance containing the *n* smallest elements from the heap. |

### `n_largest(n: int, key: Callable[[T], SupportsRichComparison] | None = None) -> Self`

```
n_largest(
    n: int, key: Callable[[T], SupportsRichComparison]
) -> Self
```

```
n_largest(n: int, key: None = None) -> Self
```

Find the *n* largest elements in a dataset.

Equivalent to: `iterator.sort(key=key, reverse=True)[:n]`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `n` | `int` | The number of largest elements to retrieve. | *required* |
| `key` | `Callable[[T], SupportsRichComparison] \| None` | A function that extracts a comparison key from each element. Defaults to `None`. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `Heap` instance containing the *n* largest elements from the heap. |

## `HeapMin[T: SupportsRichComparison]`

Bases: `Heap[T]`

```

              flowchart TD
              pyochain.collections._heap.HeapMin[HeapMin]
              pyochain.collections._heap.Heap[Heap]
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

                              pyochain.collections._heap.Heap --> pyochain.collections._heap.HeapMin
                                pyochain.abc._sequences.PyoMutableSequence --> pyochain.collections._heap.Heap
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
                







              click pyochain.collections._heap.HeapMin href "" "pyochain.collections._heap.HeapMin"
              click pyochain.collections._heap.Heap href "" "pyochain.collections._heap.Heap"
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

Heap implementation that maintains the smallest element at the top.

## `HeapMax[T: SupportsRichComparison]`

Bases: `Heap[T]`

```

              flowchart TD
              pyochain.collections._heap.HeapMax[HeapMax]
              pyochain.collections._heap.Heap[Heap]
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

                              pyochain.collections._heap.Heap --> pyochain.collections._heap.HeapMax
                                pyochain.abc._sequences.PyoMutableSequence --> pyochain.collections._heap.Heap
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
                







              click pyochain.collections._heap.HeapMax href "" "pyochain.collections._heap.HeapMax"
              click pyochain.collections._heap.Heap href "" "pyochain.collections._heap.Heap"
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

Heap implementation that maintains the largest element at the top.
