# `pyochain.collections._sorted._set`

Classes:

| Name | Description |
| --- | --- |
| `BaseSortedSet` |  |
| `SortedSet` | Sorted set is a `MutableSet` whose values are maintained in sorted order. |

## `BaseSortedSet`

Bases: `PyoMutableSet[T]`, `PyoSequence[T]`, `BaseSortedListSet[T]`, `ABC`

```

              flowchart TD
              pyochain.collections._sorted._set.BaseSortedSet[BaseSortedSet]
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
              pyochain.collections._sorted._core.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections._sorted._core.SortedCollection[SortedCollection]

                              pyochain.abc._mutable_set.PyoMutableSet --> pyochain.collections._sorted._set.BaseSortedSet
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
                




                pyochain.abc._sequences.PyoSequence --> pyochain.collections._sorted._set.BaseSortedSet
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
                



                pyochain.collections._sorted._core.BaseSortedListSet --> pyochain.collections._sorted._set.BaseSortedSet
                                pyochain.collections._sorted._core.SortedCollection --> pyochain.collections._sorted._core.BaseSortedListSet
                



              click pyochain.collections._sorted._set.BaseSortedSet href "" "pyochain.collections._sorted._set.BaseSortedSet"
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
              click pyochain.collections._sorted._core.BaseSortedListSet href "" "pyochain.collections._sorted._core.BaseSortedListSet"
              click pyochain.collections._sorted._core.SortedCollection href "" "pyochain.collections._sorted._core.SortedCollection"
            
```

Methods:

| Name | Description |
| --- | --- |
| `__contains__` | Return true if `value` is an element of the sorted set. |
| `__getitem__` | Lookup value at `index` in sorted set. |
| `__delitem__` | Remove value at `index` from sorted set. |
| `__len__` | Return the size of the sorted set. |
| `__iter__` | Return an iterator over the sorted set. |
| `__reversed__` | Return a reverse iterator over the sorted set. |
| `union` | Return new sorted set with values from itself and `iterable`. |
| `add` | Add `value` to sorted set. |
| `clear` | Remove all values from sorted set. |
| `copy` | Return a shallow copy of the sorted set. |
| `count` | Return number of occurrences of `value` in the sorted set. |
| `discard` | Remove `value` from sorted set if it is a member. |
| `pop` | Remove and return value at `index` in sorted set. |
| `remove` | Remove `value` from sorted set; `value` must be a member. |
| `difference` | Return the difference with `iterable` as a new sorted set. |
| `difference_update` | Remove all values of `iterable` from this sorted set. |
| `intersection` | Return the intersection with `iterable` as a new sorted set. |
| `intersection_update` | In-place update of the sorted set with the intersection of `iterable`. |
| `symmetric_difference` | Return the symmetric difference with `other` as a new sorted set. |
| `symmetric_difference_update` | In-place update of the sorted set with the symmetric difference with `other`. |
| `update` | In-place update of the sorted set, adding values from `iterable`. |

### `__contains__(value: object) -> bool`

Return true if `value` is an element of the sorted set.

`ss.__contains__(value)` \<==\> `value in ss`

Runtime complexity: `O(1)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `object` | search for value in sorted set | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if `value` in sorted set |

Examples:

```
from pyochain.collections import SortedSet

ss = SortedSet([1, 2, 3, 4, 5])
assert 3 in ss
assert not 6 in ss
```

### `__getitem__(index: int | slice) -> T | Vec[T]`

```
__getitem__(index: int) -> T
```

```
__getitem__(index: slice) -> Vec[T]
```

Lookup value at `index` in sorted set.

`ss.__getitem__(index)` \<==\> `ss[index]`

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
from pyochain.collections import SortedSet
from pyochain import Vec

ss = SortedSet("abcde")
assert ss[2] == "c"
assert ss[-1] == "e"
assert ss[2:5] == Vec("c", "d", "e")
```

### `__delitem__(index: int | slice) -> None`

Remove value at `index` from sorted set.

`ss.__delitem__(index)` \<==\> `del ss[index]`

Supports slicing.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | integer or slice for indexing | *required* |

Examples:

```
from pyochain.collections import SortedSet
import pytest

ss = SortedSet("abcde")
del ss[2]
assert ss == SortedSet(["a", "b", "d", "e"])
del ss[:2]
assert ss == SortedSet(["d", "e"])
with pytest.raises(IndexError):
    del ss[10]
```

### `__len__() -> int`

Return the size of the sorted set.

`ss.__len__()` \<==\> `len(ss)`

Returns:

| Type | Description |
| --- | --- |
| `int` | size of sorted set |

### `__iter__() -> PyoIterator[T]`

Return an iterator over the sorted set.

`ss.__iter__()` \<==\> `iter(ss)`

Iterating the sorted set while adding or deleting values may raise a `RuntimeError` or fail to iterate over all values.

### `__reversed__() -> PyoIterator[T]`

Return a reverse iterator over the sorted set.

`ss.__reversed__()` \<==\> `reversed(ss)`

Iterating the sorted set while adding or deleting values may raise a `RuntimeError` or fail to iterate over all values.

### `union[O: SupportsHashableAndRichComparison](iterable: Iterable[O]) -> BaseSortedSet[T | O]`

Return new sorted set with values from itself and `iterable`.

The `union` method also corresponds to operator `|`.

`ss.__or__(iterable)` \<==\> `ss | iterable`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `iterable` | `Iterable[O]` | iterable argument | *required* |

Returns:

| Type | Description |
| --- | --- |
| `BaseSortedSet[T \| O]` | new sorted set |

Examples:

```
from pyochain.collections import SortedSet

ss = SortedSet([1, 2, 3, 4, 5])
assert ss.union([4, 5, 6, 7]) == SortedSet([1, 2, 3, 4, 5, 6, 7])
```

### `add(value: T) -> None`

Add `value` to sorted set.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | value to add to sorted set | *required* |

Examples:

```
from pyochain.collections import SortedSet

ss = SortedSet()
ss.add(3)
ss.add(1)
ss.add(2)
assert ss == SortedSet([1, 2, 3])
```

### `clear() -> None`

Remove all values from sorted set.

Runtime complexity: `O(n)`

### `copy() -> Self`

Return a shallow copy of the sorted set.

Runtime complexity: `O(n)`

Returns:

| Type | Description |
| --- | --- |
| `Self` | new sorted set |

### `count(value: T) -> int`

Return number of occurrences of `value` in the sorted set.

Runtime complexity: `O(1)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | value to count in sorted set | *required* |

Returns:

| Type | Description |
| --- | --- |
| `int` | number of occurrences of `value` in the sorted set |

Examples:

```
from pyochain.collections import SortedSet

ss = SortedSet([1, 2, 3, 4, 5])
assert ss.count(3) == 1
```

### `discard(value: T) -> None`

Remove `value` from sorted set if it is a member.

If `value` is not a member, do nothing.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | `value` to discard from sorted set | *required* |

Examples:

```
from pyochain.collections import SortedSet

ss = SortedSet([1, 2, 3, 4, 5])
ss.discard(5)
ss.discard(0)
assert ss == set([1, 2, 3, 4])
```

### `pop(index: int = -1) -> T`

Remove and return value at `index` in sorted set.

Negative indices are supported.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int` | index of value (default -1) | `-1` |

Returns:

| Type | Description |
| --- | --- |
| `T` | value at `index` |

Examples:

```
from pyochain.collections import SortedSet

ss = SortedSet("abcde")
assert ss.pop() == "e"
assert ss.pop(2) == "c"
assert ss == SortedSet(["a", "b", "d"])
```

### `remove(value: T) -> None`

Remove `value` from sorted set; `value` must be a member.

If `value` is not a member, raise :exc:`KeyError`.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | `value` to remove from sorted set | *required* |

Examples:

```
from pyochain.collections import SortedSet
import pytest

ss = SortedSet([1, 2, 3, 4, 5])
ss.remove(5)
assert ss == set([1, 2, 3, 4])
with pytest.raises(KeyError):
    ss.remove(0)
```

### `difference(iterable: Iterable[Any]) -> Self`

Return the difference with `iterable` as a new sorted set.

The `difference` method also corresponds to operator `-`.

`ss.__sub__(iterable)` \<==\> `ss - iterable`

The difference is all values that are in this sorted set but not in `iterable`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `iterable` | `Iterable[Any]` | iterable argument | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | new sorted set |

Examples:

```
from pyochain.collections import SortedSet

ss = SortedSet([1, 2, 3, 4, 5])
assert ss.difference([4, 5, 6, 7]) == SortedSet([1, 2, 3])
```

### `difference_update(iterable: Iterable[T]) -> None`

Remove all values of `iterable` from this sorted set.

The `difference_update` method also corresponds to operator `-=`.

`ss.__isub__(iterable)` \<==\> `ss -= iterable`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `iterable` | `Iterable[T]` | iterable argument | *required* |

Examples:

```
from pyochain.collections import SortedSet

ss = SortedSet([1, 2, 3, 4, 5])
ss.difference_update([4, 5, 6, 7])
assert ss == SortedSet([1, 2, 3])
```

### `intersection(iterable: Iterable[Any]) -> Self`

Return the intersection with `iterable` as a new sorted set.

The `intersection` method also corresponds to operator `&`.

`ss.__and__(iterable)` \<==\> `ss & iterable`

The intersection is all values that are in this sorted set and in `iterable`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `iterable` | `Iterable[Any]` | iterable argument | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | new sorted set |

Examples:

```
from pyochain.collections import SortedSet

ss = SortedSet([1, 2, 3, 4, 5])
assert ss.intersection([4, 5, 6, 7]) == SortedSet([4, 5])
```

### `intersection_update(iterable: Iterable[Any]) -> None`

In-place update of the sorted set with the intersection of `iterable`.

The `intersection_update` method also corresponds to operator `&=`.

`ss.__iand__(iterable)` \<==\> `ss &= iterable`

Keep only values found in itself and `iterable`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `iterable` | `Iterable[Any]` | iterable argument | *required* |

Examples:

```
from pyochain.collections import SortedSet

ss = SortedSet([1, 2, 3, 4, 5])
ss.intersection_update([4, 5, 6, 7])
assert ss == SortedSet([4, 5])
```

### `symmetric_difference[O: SupportsHashableAndRichComparison](other: Iterable[O]) -> BaseSortedSet[T | O]`

Return the symmetric difference with `other` as a new sorted set.

The `symmetric_difference` method also corresponds to operator `^`.

`ss.__xor__(other)` \<==\> `ss ^ other`

The symmetric difference is all values tha are in exactly one of the sets.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[O]` | `other` iterable | *required* |

Returns:

| Type | Description |
| --- | --- |
| `BaseSortedSet[T \| O]` | new sorted set |

Examples:

```
from pyochain.collections import SortedSet

ss = SortedSet([1, 2, 3, 4, 5])
assert ss.symmetric_difference([4, 5, 6, 7]) == SortedSet([1, 2, 3, 6, 7])
```

### `symmetric_difference_update(other: Iterable[T]) -> None`

In-place update of the sorted set with the symmetric difference with `other`.

The `symmetric_difference_update` method also corresponds to operator `^=`.

`ss.__ixor__(other)` \<==\> `ss ^= other`

Keep only values found in exactly one of itself and `other`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[T]` | `other` iterable | *required* |

Examples:

```
from pyochain.collections import SortedSet

ss = SortedSet([1, 2, 3, 4, 5])
ss.symmetric_difference_update([4, 5, 6, 7])
assert ss == SortedSet([1, 2, 3, 6, 7])
```

### `update(iterable: Iterable[T]) -> None`

In-place update of the sorted set, adding values from `iterable`.

The `update` method also corresponds to operator `|=`.

`ss.__ior__(iterable)` \<==\> `ss |= iterable`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `iterable` | `Iterable[T]` | iterable argument | *required* |

Examples:

```
from pyochain.collections import SortedSet

ss = SortedSet([1, 2, 3, 4, 5])
ss.update([4, 5, 6, 7])
assert ss == SortedSet([1, 2, 3, 4, 5, 6, 7])
```

## `SortedSet`

Bases: `BaseSortedSet[T]`

```

              flowchart TD
              pyochain.collections._sorted._set.SortedSet[SortedSet]
              pyochain.collections._sorted._set.BaseSortedSet[BaseSortedSet]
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
              pyochain.collections._sorted._core.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections._sorted._core.SortedCollection[SortedCollection]

                              pyochain.collections._sorted._set.BaseSortedSet --> pyochain.collections._sorted._set.SortedSet
                                pyochain.abc._mutable_set.PyoMutableSet --> pyochain.collections._sorted._set.BaseSortedSet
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
                




                pyochain.abc._sequences.PyoSequence --> pyochain.collections._sorted._set.BaseSortedSet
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
                



                pyochain.collections._sorted._core.BaseSortedListSet --> pyochain.collections._sorted._set.BaseSortedSet
                                pyochain.collections._sorted._core.SortedCollection --> pyochain.collections._sorted._core.BaseSortedListSet
                




              click pyochain.collections._sorted._set.SortedSet href "" "pyochain.collections._sorted._set.SortedSet"
              click pyochain.collections._sorted._set.BaseSortedSet href "" "pyochain.collections._sorted._set.BaseSortedSet"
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
              click pyochain.collections._sorted._core.BaseSortedListSet href "" "pyochain.collections._sorted._core.BaseSortedListSet"
              click pyochain.collections._sorted._core.SortedCollection href "" "pyochain.collections._sorted._core.SortedCollection"
            
```

Sorted set is a `MutableSet` whose values are maintained in sorted order.

The design of sorted set is simple: sorted set uses a set for set-operations and maintains a sorted list of values.

Sorted set values must be hashable and comparable.

The hash and total ordering of values must not change while they are stored in the sorted set.

Sorted set comparisons use subset and superset relations.

Two sorted sets are equal if and only if every element of each sorted set is contained in the other (each is a subset of the other).

A sorted set is less than another sorted set if and only if the first sorted set is a proper subset of the second sorted set (is a subset, but is not equal).

A sorted set is greater than another sorted set if and only if the first sorted set is a proper superset of the second sorted set (is a superset, but is not equal).

Optional `iterable` argument provides an initial iterable of values to initialize the sorted set.

Runtime complexity: `O(n*log(n))`

```
from pyochain.collections import SortedSet

ss = SortedSet([3, 1, 2, 5, 4])
assert repr(ss) == "SortedSet([1, 2, 3, 4, 5])"
```

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `iterable` | `Iterable[T] \| None` | initial values (optional) | `None` |
