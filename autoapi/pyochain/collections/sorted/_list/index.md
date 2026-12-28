# `pyochain.collections.sorted._list`

Classes:

| Name | Description |
| --- | --- |
| `BaseSortedList` |  |
| `SortedList` | A `MutableSequence` that maintains its values in sorted order. |

## `BaseSortedList[T]`

Bases: `BaseSortedListSet[T]`, `PyoMutableSequence[T]`, `ABC`

```

              flowchart TD
              pyochain.collections.sorted._list.BaseSortedList[BaseSortedList]
              pyochain.collections.sorted._core.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections.sorted._core.SortedCollection[SortedCollection]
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

                              pyochain.collections.sorted._core.BaseSortedListSet --> pyochain.collections.sorted._list.BaseSortedList
                                pyochain.collections.sorted._core.SortedCollection --> pyochain.collections.sorted._core.BaseSortedListSet
                

                pyochain.abc._sequences.PyoMutableSequence --> pyochain.collections.sorted._list.BaseSortedList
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
                






              click pyochain.collections.sorted._list.BaseSortedList href "" "pyochain.collections.sorted._list.BaseSortedList"
              click pyochain.collections.sorted._core.BaseSortedListSet href "" "pyochain.collections.sorted._core.BaseSortedListSet"
              click pyochain.collections.sorted._core.SortedCollection href "" "pyochain.collections.sorted._core.SortedCollection"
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

Methods:

| Name | Description |
| --- | --- |
| `__add__` | Return a new `BaseSortedList` containing the values of both `self` and `other`. |
| `__mul__` | Return a new `BaseSortedList` with `num` shallow copies of each value. |
| `__iter__` | Return an `Iterator` over the `BaseSortedList`. |
| `__contains__` | Return `True` if `value` is an element of the `BaseSortedList`. |
| `__eq__` | Return `True` if and only if the `BaseSortedList` is equal to `other`. |
| `__ne__` | Return `True` if and only if the `BaseSortedList` is not equal to `other`. |
| `__lt__` | Return `True` if and only if the `BaseSortedList` is less than `other`. |
| `__gt__` | Return `True` if and only if the `BaseSortedList` is greater than `other`. |
| `__le__` | Return `True` if and only if the `BaseSortedList` is less than or equal to `other`. |
| `__ge__` | Return `True` if and only if the `BaseSortedList` is greater than or equal to `other`. |
| `__delitem__` | Remove the value at `index` from the `BaseSortedList`. |
| `__len__` | Return the size of the `BaseSortedList`. |
| `__getitem__` | Return the value at `index` in the `BaseSortedList`. |
| `__iadd__` | Add the values from `other` to the `BaseSortedList`, in place. |
| `__imul__` | Replace the values of the `BaseSortedList` with `num` shallow copies of each value, in place. |
| `__reversed__` | Return a reverse `Iterator` over the `BaseSortedList`. |
| `__setitem__` | Delete the value at `index` and add `value` to the `BaseSortedList`. |
| `append` | Add `value` to the `BaseSortedList`. |
| `count` | Return the number of occurrences of `value` in the `BaseSortedList`. |
| `insert` | Add `value` to the `BaseSortedList`. Prefer [`append`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_list/index.md#pyochain.collections.sorted._list.BaseSortedList.append> "            append(value: T) -> None") instead. |
| `pop` | Remove and return the value at `index` in the `BaseSortedList`. |
| `extend` | Add all the values from `iterable` to the `BaseSortedList`. |
| `reverse` | Not supported: a `BaseSortedList` maintains its values in sorted order, they may not be reversed in place. |

### `__add__(other: Iterable[T]) -> Self`

Return a new `BaseSortedList` containing the values of both `self` and `other`.

Values in `other` do not need to be in sorted order.

Runtime complexity: `O(n*log(n))`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[T]` | Values to add. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `BaseSortedList`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList, SortedKeyList
> from operator import neg
>
> sl1 = SortedList("bat")
> sl2 = SortedList("cat")
> added = sl1 + sl2
> assert added == SortedList(["a", "a", "b", "c", "t", "t"])
>
> skl1 = SortedKeyList(neg, [5, 4, 3])
> skl2 = SortedKeyList(neg, [2, 1, 0])
> new = skl1 + skl2
> assert new == [5, 4, 3, 2, 1, 0]
> ```

### `__mul__(num: int) -> Self`

Return a new `BaseSortedList` with `num` shallow copies of each value.

Runtime complexity: `O(n*log(n))`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `num` | `int` | Count of shallow copies. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `BaseSortedList`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList, SortedKeyList
> from operator import neg
>
> sl = SortedList("abc")
> new = sl * 3
> assert new == SortedList(["a", "a", "a", "b", "b", "b", "c", "c", "c"])
>
> skl = SortedKeyList(neg, [3, 2, 1])
> new = skl * 2
> assert new == [3, 3, 2, 2, 1, 1]
> ```

### `__iter__() -> PyoIterator[T]`

Return an `Iterator` over the `BaseSortedList`.

Adding or deleting values while iterating may skip or repeat values.

### `__contains__(value: object) -> bool`

Return `True` if `value` is an element of the `BaseSortedList`.

Runtime complexity: `O(log(n))`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `object` | Value to search for. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if `value` is in the `BaseSortedList`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList, SortedKeyList
> from operator import neg
>
> sl = SortedList([1, 2, 3, 4, 5])
> assert 3 in sl
>
> skl = SortedKeyList(neg, [1, 2, 3, 4, 5])
> assert 3 in skl
> ```

### `__eq__(other: object) -> bool`

Return `True` if and only if the `BaseSortedList` is equal to `other`.

Comparisons use lexicographical order, as with any `Sequence`.

If `other` is not a `Sequence`, return `NotImplemented`.

Runtime complexity: `O(n)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | `Sequence` to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if the `BaseSortedList` is equal to `other`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList, SortedSet
>
> sl = SortedList([3, 1, 2])
> assert sl == [1, 2, 3]
> assert sl == (1, 2, 3)
> assert sl == range(1, 4)
> assert sl == Vec(1, 2, 3)
> assert sl == SortedList([1, 2, 3])
> assert sl == SortedSet([1, 2, 3])
> assert not sl == {1, 2, 3}
> ```

### `__ne__(other: object) -> bool`

Return `True` if and only if the `BaseSortedList` is not equal to `other`.

Comparisons use lexicographical order, as with any `Sequence`.

If `other` is not a `Sequence`, return `NotImplemented`.

Runtime complexity: `O(n)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | `Sequence` to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if the `BaseSortedList` is not equal to `other`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList([3, 1, 2])
> assert sl != [1, 2]
> assert sl != (1, 2, 4)
> assert sl != {1, 2, 3}
> ```

### `__lt__(other: object) -> NotImplementedType | bool`

Return `True` if and only if the `BaseSortedList` is less than `other`.

Comparisons use lexicographical order, as with any `Sequence`.

Runtime complexity: `O(n)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | `Sequence` to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `NotImplementedType \| bool` | `True` if the `BaseSortedList` is less than `other`, `NotImplemented` if `other` is not a `Sequence`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList, SortedKeySet
> import pytest
>
> sl = SortedList([1, 2, 3])
> assert sl < [1, 2, 4]
> assert sl < (1, 2, 3, 0)
> assert sl < SortedKeySet(abs, [1, 2, 4])
> assert not sl < [1, 2, 3]
> with pytest.raises(TypeError):
>     sl < {1, 2, 3}
> ```

### `__gt__(other: object) -> NotImplementedType | bool`

Return `True` if and only if the `BaseSortedList` is greater than `other`.

Comparisons use lexicographical order, as with any `Sequence`.

Runtime complexity: `O(n)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | `Sequence` to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `NotImplementedType \| bool` | `True` if the `BaseSortedList` is greater than `other`, `NotImplemented` if `other` is not a `Sequence`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList([1, 2, 3])
> assert sl > [1, 2, 2, 9]
> assert sl > (1, 2)
> assert not sl > [1, 2, 3]
> ```

### `__le__(other: object) -> NotImplementedType | bool`

Return `True` if and only if the `BaseSortedList` is less than or equal to `other`.

Comparisons use lexicographical order, as with any `Sequence`.

Runtime complexity: `O(n)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | `Sequence` to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `NotImplementedType \| bool` | `True` if the `BaseSortedList` is less than or equal to `other`, `NotImplemented` if `other` is not a `Sequence`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList([1, 2, 3])
> assert sl <= [1, 2, 3]
> assert sl <= (1, 3)
> assert not sl <= [1, 2]
> ```

### `__ge__(other: object) -> NotImplementedType | bool`

Return `True` if and only if the `BaseSortedList` is greater than or equal to `other`.

Comparisons use lexicographical order, as with any `Sequence`.

Runtime complexity: `O(n)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | `Sequence` to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `NotImplementedType \| bool` | `True` if the `BaseSortedList` is greater than or equal to `other`, `NotImplemented` if `other` is not a `Sequence`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList([1, 2, 3])
> assert sl >= [1, 2, 3]
> assert sl >= (1, 2)
> assert not sl >= [1, 3]
> ```

### `__delitem__(index: int | slice) -> None`

Remove the value at `index` from the `BaseSortedList`.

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
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList("abcde")
>
> del sl[2]
> assert sl == ["a", "b", "d", "e"]
>
> del sl[:2]
> assert sl == ["d", "e"]
> ```

### `__len__() -> int`

Return the size of the `BaseSortedList`.

Returns:

| Type | Description |
| --- | --- |
| `int` | Size of the `BaseSortedList`. |

### `__getitem__(index: int | slice) -> T | Vec[T]`

```
__getitem__(index: int) -> T
```

```
__getitem__(index: slice) -> Vec[T]
```

Return the value at `index` in the `BaseSortedList`.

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
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList("abcde")
>
> assert sl[1] == "b"
> assert sl[-1] == "e"
> assert sl[2:5] == Vec("c", "d", "e")
> ```

### `__iadd__(other: Iterable[T]) -> Self`

Add the values from `other` to the `BaseSortedList`, in place.

Values in `other` do not need to be in sorted order.

Runtime complexity: `O(k*log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[T]` | Values to add. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | The same `BaseSortedList`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList("bat")
> sl += "cat"
> assert sl == SortedList(["a", "a", "b", "c", "t", "t"])
> ```

### `__imul__(num: int) -> Self`

Replace the values of the `BaseSortedList` with `num` shallow copies of each value, in place.

Runtime complexity: `O(n*log(n))`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `num` | `int` | Count of shallow copies. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | The same `BaseSortedList`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList("abc")
> sl *= 3
> assert sl == SortedList(["a", "a", "a", "b", "b", "b", "c", "c", "c"])
> ```

### `__reversed__() -> PyoIterator[T]`

Return a reverse `Iterator` over the `BaseSortedList`.

Adding or deleting values while iterating may skip or repeat values.

### `__setitem__(index: int | slice, value: T | Iterable[T]) -> None`

```
__setitem__(index: int, value: T) -> None
```

```
__setitem__(index: slice, value: Iterable[T]) -> Never
```

Delete the value at `index` and add `value` to the `BaseSortedList`.

Unlike most `MutableSequence` implementations, there's no guarantee that `sl[index] == value` after this operation.

> [!WARNING]
>
> `slice` assignment is not supported and raises a `TypeError`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | Index of the value to replace. | *required* |
| `value` | `T \| Iterable[T]` | Value to add. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList("abcde")
>
> sl[2] = "f"
> assert sl == SortedList(["a", "b", "d", "e", "f"])
> ```

### `append(value: T) -> None`

Add `value` to the `BaseSortedList`.

Runtime complexity: `O(log(n))` -- approximate.

> [!WARNING]
>
> Unlike `list.append`, this method does not add the value to the end of the `BaseSortedList`.
>
> The value is added in sorted order.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | Value to add. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList, SortedKeyList
> from operator import neg
>
> sl = SortedList()
> sl.append(3)
> sl.append(1)
> sl.append(2)
> assert sl == [1, 2, 3]
>
> skl = SortedKeyList(neg)
> skl.append(3)
> skl.append(1)
> skl.append(2)
> assert skl == [3, 2, 1]
> ```

### `count(value: T) -> int`

Return the number of occurrences of `value` in the `BaseSortedList`.

Runtime complexity: `O(log(n))` -- approximate.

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
> from pyochain.collections.sorted import SortedList, SortedKeyList
> from operator import neg
>
> sl = SortedList([1, 2, 2, 3, 3, 3, 4, 4, 4, 4])
> assert sl.count(3) == 3
>
> skl = SortedKeyList(neg, [4, 4, 4, 4, 3, 3, 3, 2, 2, 1])
> assert skl.count(2) == 2
> ```

### `insert(index: int, value: T) -> None`

Add `value` to the `BaseSortedList`. Prefer [`append`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_list/index.md#pyochain.collections.sorted._list.BaseSortedList.append> "            append(value: T) -> None") instead.

> [!WARNING]
>
> Unlike `list.insert`, this method does not add the value at the specified index, the latter is ignored.
>
> The value is added in sorted order.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int` | Ignored, only here for compatibility with the `MutableSequence` protocol. | *required* |
| `value` | `T` | Value to add. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList([1, 2, 3])
> sl.insert(0, 4)
> assert sl == [1, 2, 3, 4]
> ```

### `pop(index: int = -1) -> T`

Remove and return the value at `index` in the `BaseSortedList`.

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
| `IndexError` | If the `BaseSortedList` is empty or `index` is out of range. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList("abcde")
> assert sl.pop() == "e"
> assert sl.pop(2) == "c"
> assert sl == SortedList(["a", "b", "d"])
> ```

### `extend(iterable: Iterable[T]) -> None`

Add all the values from `iterable` to the `BaseSortedList`.

Runtime complexity: `O(k*log(n))` -- approximate.

> [!WARNING]
>
> Unlike `list.extend`, this method does not add the values to the end of the `BaseSortedList`.
>
> The values are added in sorted order.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `iterable` | `Iterable[T]` | Values to add. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList, SortedKeyList
> from operator import neg
>
> sl = SortedList()
> sl.extend([3, 1, 2])
> assert sl == SortedList([1, 2, 3])
>
> skl = SortedKeyList(neg)
> skl.extend([3, 1, 2])
> assert skl == [3, 2, 1]
> ```

### `reverse() -> None`

Not supported: a `BaseSortedList` maintains its values in sorted order, they may not be reversed in place.

Use `sl.rev()` or `reversed(sl)` for an `Iterator` over values in descending order.

Implemented to override `MutableSequence.reverse`, which provides an erroneous default implementation.

Raises:

| Type | Description |
| --- | --- |
| `NotImplementedError` | Always. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
> import pytest
>
> sl = SortedList([1, 2, 3])
> with pytest.raises(NotImplementedError):
>     sl.reverse()
> assert sl.rev().collect(Seq) == (3, 2, 1)
> ```

## `SortedList[T: SupportsRichComparison]`

Bases: `BaseSortedList[T]`

```

              flowchart TD
              pyochain.collections.sorted._list.SortedList[SortedList]
              pyochain.collections.sorted._list.BaseSortedList[BaseSortedList]
              pyochain.collections.sorted._core.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections.sorted._core.SortedCollection[SortedCollection]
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

                              pyochain.collections.sorted._list.BaseSortedList --> pyochain.collections.sorted._list.SortedList
                                pyochain.collections.sorted._core.BaseSortedListSet --> pyochain.collections.sorted._list.BaseSortedList
                                pyochain.collections.sorted._core.SortedCollection --> pyochain.collections.sorted._core.BaseSortedListSet
                

                pyochain.abc._sequences.PyoMutableSequence --> pyochain.collections.sorted._list.BaseSortedList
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
                







              click pyochain.collections.sorted._list.SortedList href "" "pyochain.collections.sorted._list.SortedList"
              click pyochain.collections.sorted._list.BaseSortedList href "" "pyochain.collections.sorted._list.BaseSortedList"
              click pyochain.collections.sorted._core.BaseSortedListSet href "" "pyochain.collections.sorted._core.BaseSortedListSet"
              click pyochain.collections.sorted._core.SortedCollection href "" "pyochain.collections.sorted._core.SortedCollection"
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

A `MutableSequence` that maintains its values in sorted order.

Values must be comparable.

The total ordering of values must not change while they are stored in the `SortedList`.

A `SortedList` uses lexicographical ordering semantics when compared to any other `Sequence`.

Some methods of `MutableSequence` are not supported: `reverse` and `slice` assignment.

Optional `iterable` argument provides an initial `Iterable` of values to initialize the `SortedList`.

Runtime complexity: `O(n*log(n))`

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList()
> assert repr(sl) == "SortedList([])"
> sl = SortedList([3, 1, 2, 5, 4])
> assert repr(sl) == "SortedList([1, 2, 3, 4, 5])"
> ```
