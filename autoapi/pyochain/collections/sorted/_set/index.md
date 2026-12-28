# `pyochain.collections.sorted._set`

Classes:

| Name | Description |
| --- | --- |
| `BaseSortedSet` |  |
| `SortedSet` | A `MutableSet` whose values are maintained in sorted order. |

## `BaseSortedSet[T]`

Bases: `PyoMutableSet[T]`, `PyoSequence[T]`, `BaseSortedListSet[T]`, `ABC`

```

              flowchart TD
              pyochain.collections.sorted._set.BaseSortedSet[BaseSortedSet]
              pyochain.abc._mutable_set.PyoMutableSet[PyoMutableSet]
              pyochain.abc._set.PyoSet[PyoSet]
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
              pyochain.collections.sorted._core.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections.sorted._core.SortedCollection[SortedCollection]

                              pyochain.abc._mutable_set.PyoMutableSet --> pyochain.collections.sorted._set.BaseSortedSet
                                pyochain.abc._set.PyoSet --> pyochain.abc._mutable_set.PyoMutableSet
                                pyochain.abc._collection.PyoCollection --> pyochain.abc._set.PyoSet
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                




                pyochain.abc._sequences.PyoSequence --> pyochain.collections.sorted._set.BaseSortedSet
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
                



                pyochain.collections.sorted._core.BaseSortedListSet --> pyochain.collections.sorted._set.BaseSortedSet
                                pyochain.collections.sorted._core.SortedCollection --> pyochain.collections.sorted._core.BaseSortedListSet
                



              click pyochain.collections.sorted._set.BaseSortedSet href "" "pyochain.collections.sorted._set.BaseSortedSet"
              click pyochain.abc._mutable_set.PyoMutableSet href "" "pyochain.abc._mutable_set.PyoMutableSet"
              click pyochain.abc._set.PyoSet href "" "pyochain.abc._set.PyoSet"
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
              click pyochain.collections.sorted._core.BaseSortedListSet href "" "pyochain.collections.sorted._core.BaseSortedListSet"
              click pyochain.collections.sorted._core.SortedCollection href "" "pyochain.collections.sorted._core.SortedCollection"
            
```

Methods:

| Name | Description |
| --- | --- |
| `__contains__` | Return `True` if `value` is an element of the `BaseSortedSet`. |
| `__getitem__` | Return the value at `index` in the `BaseSortedSet`. |
| `__delitem__` | Remove the value at `index` from the `BaseSortedSet`. |
| `__len__` | Return the size of the `BaseSortedSet`. |
| `__iter__` | Return an `Iterator` over the `BaseSortedSet`. |
| `__reversed__` | Return a reverse `Iterator` over the `BaseSortedSet`. |
| `union` | Return a new `BaseSortedSet` with the values of both `self` and `iterable`. |
| `add` | Add `value` to the `BaseSortedSet`. |
| `clear` | Remove all values from the `BaseSortedSet`. |
| `copy` | Return a shallow copy of the `BaseSortedSet`. |
| `count` | Return the number of occurrences of `value` in the `BaseSortedSet`. |
| `discard` | Remove `value` from the `BaseSortedSet` if it is a member. |
| `pop` | Remove and return the value at `index` in the `BaseSortedSet`. |
| `remove` | Remove `value` from the `BaseSortedSet`. |
| `difference` | Return the values that are in the `BaseSortedSet` but not in `other`, as a new `BaseSortedSet`. |
| `difference_update` | Remove all values of `other` from the `BaseSortedSet`, in place. |
| `intersection` | Return the values that are both in the `BaseSortedSet` and in `other`, as a new `BaseSortedSet`. |
| `intersection_update` | Keep only the values that are also in `other`, in place. |
| `symmetric_difference` | Return the values that are in exactly one of the `BaseSortedSet` and `other`, as a new `BaseSortedSet`. |
| `symmetric_difference_update` | Keep only the values that are in exactly one of the `BaseSortedSet` and `other`, in place. |
| `update` | Add the values from `iterable` to the `BaseSortedSet`, in place. |

### `__contains__(value: object) -> bool`

Return `True` if `value` is an element of the `BaseSortedSet`.

Runtime complexity: `O(1)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `object` | Value to search for. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if `value` is in the `BaseSortedSet`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([1, 2, 3, 4, 5])
> assert 3 in ss
> assert not 6 in ss
> ```

### `__getitem__(index: int | slice) -> T | Vec[T]`

```
__getitem__(index: int) -> T
```

```
__getitem__(index: slice) -> Vec[T]
```

Return the value at `index` in the `BaseSortedSet`.

Supports `slice`.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | `int` or `slice` for indexing. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `T \| Vec[T]` | The value, or a [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/index.md#pyochain.builtins.Vec> "            Vec[T]") of values for a `slice`. |

Raises:

| Type | Description |
| --- | --- |
| `IndexError` | If `index` is out of range. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet("abcde")
> assert ss[2] == "c"
> assert ss[-1] == "e"
> assert ss[2:5] == Vec("c", "d", "e")
> ```

### `__delitem__(index: int | slice) -> None`

Remove the value at `index` from the `BaseSortedSet`.

Supports `slice`.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | `int` or `slice` for indexing. | *required* |

Raises:

| Type | Description |
| --- | --- |
| `IndexError` | If `index` is out of range. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
> import pytest
>
> ss = SortedSet("abcde")
> del ss[2]
> assert ss == SortedSet(["a", "b", "d", "e"])
> del ss[:2]
> assert ss == SortedSet(["d", "e"])
> with pytest.raises(IndexError):
>     del ss[10]
> ```

### `__len__() -> int`

Return the size of the `BaseSortedSet`.

Returns:

| Type | Description |
| --- | --- |
| `int` | Size of the `BaseSortedSet`. |

### `__iter__() -> PyoIterator[T]`

Return an `Iterator` over the `BaseSortedSet`.

Adding or deleting values from the `BaseSortedSet` while iterating may skip or repeat values.

### `__reversed__() -> PyoIterator[T]`

Return a reverse `Iterator` over the `BaseSortedSet`.

Adding or deleting values while iterating the `BaseSortedSet` may skip or repeat values.

### `union[O: SupportsHashableAndRichComparison](other: Iterable[O]) -> BaseSortedSet[T | O]`

Return a new `BaseSortedSet` with the values of both `self` and `iterable`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[O]` | Values to add. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `BaseSortedSet[T \| O]` | A new `BaseSortedSet`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([1, 2, 3, 4, 5])
> assert ss.union([4, 5, 6, 7]) == SortedSet([1, 2, 3, 4, 5, 6, 7])
> ```

### `add(value: T) -> None`

Add `value` to the `BaseSortedSet`.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | Value to add. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet()
> ss.add(3)
> ss.add(1)
> ss.add(2)
> ss.add(2)
> assert ss == SortedSet([1, 2, 3])
> ```

### `clear() -> None`

Remove all values from the `BaseSortedSet`.

Runtime complexity: `O(n)`

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([1, 2, 3])
> ss.clear()
> assert ss.is_empty()
> ```

### `copy() -> Self`

Return a shallow copy of the `BaseSortedSet`.

Runtime complexity: `O(n)`

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `BaseSortedSet` with the same values. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([3, 1, 2])
> copied = ss.copy()
> copied.add(4)
> assert ss == SortedSet([1, 2, 3])
> assert copied == SortedSet([1, 2, 3, 4])
> ```

### `count(value: T) -> int`

Return the number of occurrences of `value` in the `BaseSortedSet`.

Since by definition, a `BaseSortedSet` contains no duplicate values, this method returns either 0 or 1.

Runtime complexity: `O(1)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | Value to count. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `int` | Number of occurrences of `value`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([1, 2, 3, 4, 5])
> assert ss.count(3) == 1
> assert ss.count(6) == 0
> ```

### `discard(value: T) -> None`

Remove `value` from the `BaseSortedSet` if it is a member.

If `value` is not a member, do nothing.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | Value to discard. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([1, 2, 3, 4, 5])
> ss.discard(5)
> ss.discard(0)
> assert ss == set([1, 2, 3, 4])
> ```

### `pop(index: int = -1) -> T`

Remove and return the value at `index` in the `BaseSortedSet`.

Negative indices are supported.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int` | Index of the value. | `-1` |

Returns:

| Type | Description |
| --- | --- |
| `T` | Value at `index`. |

Raises:

| Type | Description |
| --- | --- |
| `IndexError` | If the `BaseSortedSet` is empty or `index` is out of range. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet("abcde")
> assert ss.pop() == "e"
> assert ss.pop(2) == "c"
> assert ss == SortedSet(["a", "b", "d"])
> ```

### `remove(value: T) -> None`

Remove `value` from the `BaseSortedSet`.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | Value to remove. | *required* |

Raises:

| Type | Description |
| --- | --- |
| `KeyError` | If `value` is not a member. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
> import pytest
>
> ss = SortedSet([1, 2, 3, 4, 5])
> ss.remove(5)
> assert ss == set([1, 2, 3, 4])
> with pytest.raises(KeyError):
>     ss.remove(0)
> ```

### `difference(other: Iterable[Any]) -> Self`

Return the values that are in the `BaseSortedSet` but not in `other`, as a new `BaseSortedSet`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[Any]` | Values to remove. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `BaseSortedSet`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([1, 2, 3, 4, 5])
> assert ss.difference([4, 5, 6, 7]) == SortedSet([1, 2, 3])
> ```

### `difference_update(other: Iterable[T]) -> None`

Remove all values of `other` from the `BaseSortedSet`, in place.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[T]` | Values to remove. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([1, 2, 3, 4, 5])
> ss.difference_update([4, 5, 6, 7])
> assert ss == SortedSet([1, 2, 3])
> ```

### `intersection(other: Iterable[Any]) -> Self`

Return the values that are both in the `BaseSortedSet` and in `other`, as a new `BaseSortedSet`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[Any]` | Values to intersect with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `BaseSortedSet`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([1, 2, 3, 4, 5])
> assert ss.intersection([4, 5, 6, 7]) == SortedSet([4, 5])
> ```

### `intersection_update(other: Iterable[Any]) -> None`

Keep only the values that are also in `other`, in place.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[Any]` | Values to intersect with. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([1, 2, 3, 4, 5])
> ss.intersection_update([4, 5, 6, 7])
> assert ss == SortedSet([4, 5])
> ```

### `symmetric_difference[O: SupportsHashableAndRichComparison](other: Iterable[O]) -> BaseSortedSet[T | O]`

Return the values that are in exactly one of the `BaseSortedSet` and `other`, as a new `BaseSortedSet`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[O]` | Values to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `BaseSortedSet[T \| O]` | A new `BaseSortedSet`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([1, 2, 3, 4, 5])
> assert ss.symmetric_difference([4, 5, 6, 7]) == SortedSet([1, 2, 3, 6, 7])
> ```

### `symmetric_difference_update(other: Iterable[T]) -> None`

Keep only the values that are in exactly one of the `BaseSortedSet` and `other`, in place.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[T]` | Values to compare with. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([1, 2, 3, 4, 5])
> ss.symmetric_difference_update([4, 5, 6, 7])
> assert ss == SortedSet([1, 2, 3, 6, 7])
> ```

### `update(iterable: Iterable[T]) -> None`

Add the values from `iterable` to the `BaseSortedSet`, in place.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `iterable` | `Iterable[T]` | Values to add. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([1, 2, 3, 4, 5])
> ss.update([4, 5, 6, 7])
> assert ss == SortedSet([1, 2, 3, 4, 5, 6, 7])
> ```

## `SortedSet[T: SupportsHashableAndRichComparison]`

Bases: `BaseSortedSet[T]`

```

              flowchart TD
              pyochain.collections.sorted._set.SortedSet[SortedSet]
              pyochain.collections.sorted._set.BaseSortedSet[BaseSortedSet]
              pyochain.abc._mutable_set.PyoMutableSet[PyoMutableSet]
              pyochain.abc._set.PyoSet[PyoSet]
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
              pyochain.collections.sorted._core.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections.sorted._core.SortedCollection[SortedCollection]

                              pyochain.collections.sorted._set.BaseSortedSet --> pyochain.collections.sorted._set.SortedSet
                                pyochain.abc._mutable_set.PyoMutableSet --> pyochain.collections.sorted._set.BaseSortedSet
                                pyochain.abc._set.PyoSet --> pyochain.abc._mutable_set.PyoMutableSet
                                pyochain.abc._collection.PyoCollection --> pyochain.abc._set.PyoSet
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                




                pyochain.abc._sequences.PyoSequence --> pyochain.collections.sorted._set.BaseSortedSet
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
                



                pyochain.collections.sorted._core.BaseSortedListSet --> pyochain.collections.sorted._set.BaseSortedSet
                                pyochain.collections.sorted._core.SortedCollection --> pyochain.collections.sorted._core.BaseSortedListSet
                




              click pyochain.collections.sorted._set.SortedSet href "" "pyochain.collections.sorted._set.SortedSet"
              click pyochain.collections.sorted._set.BaseSortedSet href "" "pyochain.collections.sorted._set.BaseSortedSet"
              click pyochain.abc._mutable_set.PyoMutableSet href "" "pyochain.abc._mutable_set.PyoMutableSet"
              click pyochain.abc._set.PyoSet href "" "pyochain.abc._set.PyoSet"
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
              click pyochain.collections.sorted._core.BaseSortedListSet href "" "pyochain.collections.sorted._core.BaseSortedListSet"
              click pyochain.collections.sorted._core.SortedCollection href "" "pyochain.collections.sorted._core.SortedCollection"
            
```

A `MutableSet` whose values are maintained in sorted order.

A `SortedSet` uses a `set` for membership tests and set operations, and maintains an internal [`SortedList`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_list/index.md#pyochain.collections.sorted._list.SortedList> "            SortedList[T: SupportsRichComparison]") of values.

Values must be hashable and comparable.

The hash and total ordering of values must not change while they are stored in the `SortedSet`.

A `SortedSet` can be compared with a `set`, a `frozenset` or another `SortedSet`, using subset and superset relations:

- They are equal if and only if each is a subset of the other.
- The `SortedSet` is less than `other` if and only if it is a proper subset of it.
- The `SortedSet` is greater than `other` if and only if it is a proper superset of it.

Comparing with any other type returns `NotImplemented`.

Optional `iterable` argument provides an initial `Iterable` of values to initialize the `SortedSet`.

Runtime complexity: `O(n*log(n))`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `iterable` | `Iterable[T] \| None` | Initial values. | `None` |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([3, 1, 2, 5, 4])
> assert repr(ss) == "SortedSet([1, 2, 3, 4, 5])"
> assert SortedSet([1, 2]) < SortedSet([1, 2, 3])
> assert SortedSet([1, 2]) == {1, 2}
> assert SortedSet([1, 2]) >= frozenset({1})
> assert SortedSet([1, 2]) != [1, 2]
> ```
