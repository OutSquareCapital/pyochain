# `pyochain.collections._sorted._list`

Classes:

| Name | Description |
| --- | --- |
| `BaseSortedList` |  |
| `SortedList` | Sorted list is a sorted `MutableSequence`. |

## `BaseSortedList`

Bases: `BaseSortedListSet[T]`, `PyoMutableSequence[T]`, `ABC`

```

              flowchart TD
              pyochain.collections._sorted._list.BaseSortedList[BaseSortedList]
              pyochain.collections._sorted._core.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections._sorted._core.SortedCollection[SortedCollection]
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

                              pyochain.collections._sorted._core.BaseSortedListSet --> pyochain.collections._sorted._list.BaseSortedList
                                pyochain.collections._sorted._core.SortedCollection --> pyochain.collections._sorted._core.BaseSortedListSet
                

                pyochain.abc._sequences.PyoMutableSequence --> pyochain.collections._sorted._list.BaseSortedList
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
                






              click pyochain.collections._sorted._list.BaseSortedList href "" "pyochain.collections._sorted._list.BaseSortedList"
              click pyochain.collections._sorted._core.BaseSortedListSet href "" "pyochain.collections._sorted._core.BaseSortedListSet"
              click pyochain.collections._sorted._core.SortedCollection href "" "pyochain.collections._sorted._core.SortedCollection"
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
| `__add__` | Return new sorted list containing all values in both sequences. |
| `__mul__` | Return new sorted list with `num` shallow copies of values. |
| `__iter__` | Return an iterator over the sorted list. |
| `__contains__` | Return true if `value` is an element of the sorted list. |
| `__eq__` | Return `True` if and only if sorted list is equal to `other`. |
| `__ne__` | Return `True` if and only if sorted list is not equal to `other`. |
| `__lt__` | Return `True` if and only if sorted list is less than `other`. |
| `__gt__` | Return `True` if and only if sorted list is greater than `other`. |
| `__le__` | Return `True` if and only if sorted list is less than or equal to `other`. |
| `__ge__` | Return `True` if and only if sorted list is greater than or equal to `other`. |
| `__delitem__` | Remove value at `index` from sorted list. |
| `__len__` | Return the size of the sorted list. |
| `__getitem__` | Lookup value at `index` in sorted list. |
| `__iadd__` | In-place update of the sorted list with values from `other`. |
| `__imul__` | In-place update of the sorted list with `num` shallow copies of values. |
| `__reversed__` | Return a reverse iterator over the sorted list. |
| `__setitem__` | Delete the element at `index` and add *value* to the sorted list. |
| `append` | Add `value` to the `SortedList`. |
| `count` | Return number of occurrences of `value` in the sorted list. |
| `insert` | Add `value` to the `SortedList`. Prefer using `append` instead. |
| `pop` | Remove and return value at `index` in sorted list. |
| `extend` | Add all the values from *iterable* to the `BaseSortedList`. |
| `reverse` | Warning: raise not-implemented error. |

### `__add__(other: Iterable[T]) -> Self`

Return new sorted list containing all values in both sequences.

`sl.__add__(other)` \<==\> `sl + other`

Values in `other` do not need to be in sorted order.

Runtime complexity: `O(n*log(n))`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[T]` | other iterable | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | new sorted list |

Examples:

```
from pyochain.collections import SortedList, SortedKeyList
from operator import neg

sl1 = SortedList("bat")
sl2 = SortedList("cat")
added = sl1 + sl2
assert added == SortedList(["a", "a", "b", "c", "t", "t"])

skl1 = SortedKeyList(neg, [5, 4, 3])
skl2 = SortedKeyList(neg, [2, 1, 0])
new = skl1 + skl2
assert new == [5, 4, 3, 2, 1, 0]
```

### `__mul__(num: int) -> Self`

Return new sorted list with `num` shallow copies of values.

`sl.__mul__(num)` \<==\> `sl * num`

Runtime complexity: `O(n*log(n))`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `num` | `int` | count of shallow copies | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | new sorted list |

Examples:

```
from pyochain.collections import SortedList, SortedKeyList
from operator import neg

sl = SortedList("abc")
new = sl * 3
assert new == SortedList(["a", "a", "a", "b", "b", "b", "c", "c", "c"])

skl = SortedKeyList(neg, [3, 2, 1])
new = skl * 2
assert new == [3, 3, 2, 2, 1, 1]
```

### `__iter__() -> PyoIterator[T]`

Return an iterator over the sorted list.

`sl.__iter__()` \<==\> `iter(sl)`

Iterating the `BaseSortedList` while adding or deleting values may raise a `RuntimeError` or fail to iterate over all values.

### `__contains__(value: object) -> bool`

Return true if `value` is an element of the sorted list.

`sl.__contains__(value)` \<==\> `value in sl`

Runtime complexity: `O(log(n))`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `object` | search for value in sorted list | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if `value` in sorted list. |

Examples:

```
from pyochain.collections import SortedList, SortedKeyList
from operator import neg

sl = SortedList([1, 2, 3, 4, 5])
assert 3 in sl

skl = SortedKeyList(neg, [1, 2, 3, 4, 5])
assert 3 in skl
```

### `__eq__(other: object) -> bool`

Return `True` if and only if sorted list is equal to `other`.

`sl.__eq__(other)` \<==\> `sl == other`

Comparisons use lexicographical order as with sequences.

Runtime complexity: `O(n)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | `other` sequence | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | true if sorted list is equal to `other` |

### `__ne__(other: object) -> bool`

Return `True` if and only if sorted list is not equal to `other`.

`sl.__ne__(other)` \<==\> `sl != other`

Comparisons use lexicographical order as with sequences.

Runtime complexity: `O(n)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | `other` sequence | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if sorted list is not equal to `other` |

### `__lt__(other: object) -> NotImplementedType | bool`

Return `True` if and only if sorted list is less than `other`.

`sl.__lt__(other)` \<==\> `sl < other`

Comparisons use lexicographical order as with sequences.

Runtime complexity: `O(n)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | `other` sequence | *required* |

Returns: NotImplementedType | bool: `True` if sorted list is less than `other`

### `__gt__(other: object) -> NotImplementedType | bool`

Return `True` if and only if sorted list is greater than `other`.

`sl.__gt__(other)` \<==\> `sl > other`

Comparisons use lexicographical order as with sequences.

Runtime complexity: `O(n)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | `other` sequence | *required* |

Returns:

| Type | Description |
| --- | --- |
| `NotImplementedType \| bool` | `True` if sorted list is greater than `other` |

### `__le__(other: object) -> NotImplementedType | bool`

Return `True` if and only if sorted list is less than or equal to `other`.

`sl.__le__(other)` \<==\> `sl <= other`

Comparisons use lexicographical order as with sequences.

Runtime complexity: `O(n)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | `other` sequence | *required* |

Returns:

| Type | Description |
| --- | --- |
| `NotImplementedType \| bool` | `True` if sorted list is less than or equal to `other` |

### `__ge__(other: object) -> NotImplementedType | bool`

Return `True` if and only if sorted list is greater than or equal to `other`.

`sl.__ge__(other)` \<==\> `sl >= other`

Comparisons use lexicographical order as with sequences.

Runtime complexity: `O(n)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | `other` sequence | *required* |

Returns:

| Type | Description |
| --- | --- |
| `NotImplementedType \| bool` | `True` if sorted list is greater than or equal to `other` |

### `__delitem__(index: int | slice) -> None`

Remove value at `index` from sorted list.

`sl.__delitem__(index)` \<==\> `del sl[index]`

Supports slicing.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | integer or slice for indexing | *required* |

Examples:

```
from pyochain.collections import SortedList

sl = SortedList("abcde")

del sl[2]
assert sl == ["a", "b", "d", "e"]

del sl[:2]
assert sl == ["d", "e"]
```

### `__len__() -> int`

Return the size of the sorted list.

`sl.__len__()` \<==\> `len(sl)`

Returns:

| Type | Description |
| --- | --- |
| `int` | size of sorted list |

### `__getitem__(index: int | slice) -> T | Vec[T]`

```
__getitem__(index: int) -> T
```

```
__getitem__(index: slice) -> Vec[T]
```

Lookup value at `index` in sorted list.

`sl.__getitem__(index)` \<==\> `sl[index]`

Supports slicing.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | integer or slice for indexing | *required* |

Returns:

| Type | Description |
| --- | --- |
| `T \| Vec[T]` | value or list of values |

Examples:

```
from pyochain.collections import SortedList
from pyochain import Vec

sl = SortedList("abcde")

assert sl[1] == "b"
assert sl[-1] == "e"
assert sl[2:5] == Vec("c", "d", "e")
```

### `__iadd__(other: Iterable[T]) -> Self`

In-place update of the sorted list with values from `other`.

`sl.__iadd__(other)` \<==\> `sl += other`

Values in `other` do not need to be in sorted order.

Runtime complexity: `O(k*log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[T]` | other iterable | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | existing sorted list |

Examples:

```
from pyochain.collections import SortedList

sl = SortedList("bat")
sl += "cat"
assert sl == SortedList(["a", "a", "b", "c", "t", "t"])
```

### `__imul__(num: int) -> Self`

In-place update of the sorted list with `num` shallow copies of values.

`sl.__imul__(num)` \<==\> `sl *= num`

Runtime complexity: `O(n*log(n))`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `num` | `int` | count of shallow copies | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | existing sorted list |

Examples:

```
from pyochain.collections import SortedList

sl = SortedList("abc")
sl *= 3
assert sl == SortedList(["a", "a", "a", "b", "b", "b", "c", "c", "c"])
```

### `__reversed__() -> PyoIterator[T]`

Return a reverse iterator over the sorted list.

`sl.__reversed__()` \<==\> `reversed(sl)`

Iterating the sorted list while adding or deleting values may raise a :exc:`RuntimeError` or fail to iterate over all values.

### `__setitem__(index: int | slice, value: T | Iterable[T]) -> None`

```
__setitem__(index: int, value: T) -> None
```

```
__setitem__(index: slice, value: Iterable[T]) -> Never
```

Delete the element at `index` and add *value* to the sorted list.

Unlike most `MutableSequence` implementations, there's no guarantee for `.[index] == value` after this operation.

> [!WARNING]
>
> Currently not implemented for slices.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | integer or slice for indexing | *required* |
| `value` | `T \| Iterable[T]` | value or iterable of values | *required* |

Examples:

```
from pyochain.collections import SortedList

sl = SortedList("abcde")

sl[2] = "f"
assert sl == SortedList(["a", "b", "d", "e", "f"])
```

### `append(value: T) -> None`

Add `value` to the `SortedList`.

Runtime complexity: `O(log(n))` -- approximate.

> [!WARNING]
>
> Unlike `list.append`, this method does not add the value to the end of the sorted list.
>
> The value is added in sorted order.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | value to add to the `SortedList` | *required* |

Examples:

```
from pyochain.collections import SortedList, SortedKeyList
from operator import neg

sl = SortedList()
sl.append(3)
sl.append(1)
sl.append(2)
assert sl == [1, 2, 3]

skl = SortedKeyList(neg)
skl.append(3)
skl.append(1)
skl.append(2)
assert skl == [3, 2, 1]
```

### `count(value: T) -> int`

Return number of occurrences of `value` in the sorted list.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | value to count in sorted list | *required* |

Returns:

| Type | Description |
| --- | --- |
| `int` | count of occurrences of `value` in sorted list |

Examples:

```
from pyochain.collections import SortedList, SortedKeyList
from operator import neg

sl = SortedList([1, 2, 2, 3, 3, 3, 4, 4, 4, 4])
assert sl.count(3) == 3

skl = SortedKeyList(neg, [4, 4, 4, 4, 3, 3, 3, 2, 2, 1])
assert skl.count(2) == 2
```

### `insert(index: int, value: T) -> None`

Add `value` to the `SortedList`. Prefer using `append` instead.

> [!WARNING]
>
> Unlike `list.insert`, this method does not add the value at the specified index, the latter is ignored.
>
> The value is added in sorted order.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int` | ignored, only here for compatibility with `MutableSequence` protocol. | *required* |
| `value` | `T` | value to insert | *required* |

### `pop(index: int = -1) -> T`

Remove and return value at `index` in sorted list.

Raise :exc:`IndexError` if the sorted list is empty or index is out of range.

Negative indices are supported.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int` | index of value (default -1) | `-1` |

Returns:

| Type | Description |
| --- | --- |
| `T` | value at `index` in sorted list |

Examples:

```
from pyochain.collections import SortedList, SortedKeyList

sl = SortedList("abcde")
assert sl.pop() == "e"
assert sl.pop(2) == "c"
assert sl == SortedList(["a", "b", "d"])
```

### `extend(iterable: Iterable[T]) -> None`

Add all the values from *iterable* to the `BaseSortedList`.

Runtime complexity: `O(k*log(n))` -- approximate.

> [!WARNING]
>
> Unlike `list.extend`, this method does not add the values to the end of the sorted list.
>
> The values are added in sorted order.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `iterable` | `Iterable[T]` | iterable of values to add | *required* |

Examples:

```
from pyochain.collections import SortedList, SortedKeyList

sl = SortedList()
sl.extend([3, 1, 2])
assert sl == SortedList([1, 2, 3])

from operator import neg

skl = SortedKeyList(neg)
skl.extend([3, 1, 2])
assert skl == [3, 2, 1]
```

### `reverse() -> None`

Warning: raise not-implemented error.

Sorted list maintains values in ascending sort order.

Values may not be reversed in-place.

Use `reversed(sl)` for an iterator over values in descending sort order.

Implemented to override `MutableSequence.reverse` which provides an erroneous default implementation.

## `SortedList`

Bases: `BaseSortedList[T]`

```

              flowchart TD
              pyochain.collections._sorted._list.SortedList[SortedList]
              pyochain.collections._sorted._list.BaseSortedList[BaseSortedList]
              pyochain.collections._sorted._core.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections._sorted._core.SortedCollection[SortedCollection]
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

                              pyochain.collections._sorted._list.BaseSortedList --> pyochain.collections._sorted._list.SortedList
                                pyochain.collections._sorted._core.BaseSortedListSet --> pyochain.collections._sorted._list.BaseSortedList
                                pyochain.collections._sorted._core.SortedCollection --> pyochain.collections._sorted._core.BaseSortedListSet
                

                pyochain.abc._sequences.PyoMutableSequence --> pyochain.collections._sorted._list.BaseSortedList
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
                







              click pyochain.collections._sorted._list.SortedList href "" "pyochain.collections._sorted._list.SortedList"
              click pyochain.collections._sorted._list.BaseSortedList href "" "pyochain.collections._sorted._list.BaseSortedList"
              click pyochain.collections._sorted._core.BaseSortedListSet href "" "pyochain.collections._sorted._core.BaseSortedListSet"
              click pyochain.collections._sorted._core.SortedCollection href "" "pyochain.collections._sorted._core.SortedCollection"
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

Sorted list is a sorted `MutableSequence`.

Sorted list values are maintained in sorted order and must be comparable.

The total ordering of values must not change while they are stored in the `SortedList`.

Sorted lists use lexicographical ordering semantics when compared to other sequences.

Some methods of `MutableSequence` are not supported and will raise not-implemented error.

Optional `iterable` argument provides an initial iterable of values to initialize the sorted list.

Runtime complexity: `O(n*log(n))`

```
from pyochain.collections import SortedList

sl = SortedList()
assert repr(sl) == "SortedList([])"
sl = SortedList([3, 1, 2, 5, 4])
assert repr(sl) == "SortedList([1, 2, 3, 4, 5])"
```
