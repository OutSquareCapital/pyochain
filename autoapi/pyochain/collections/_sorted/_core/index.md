# `pyochain.collections._sorted._core`

Classes:

| Name | Description |
| --- | --- |
| `SortedCollection` | Base class for sorted collections. |
| `BaseSortedListSet` |  |
| `KeyedCollection` | Common interface for sorted collections whose values are sorted based on a key function. |

## `SortedCollection`

Bases: `ABC`

```

              flowchart TD
              pyochain.collections._sorted._core.SortedCollection[SortedCollection]

              

              click pyochain.collections._sorted._core.SortedCollection href "" "pyochain.collections._sorted._core.SortedCollection"
            
```

Base class for sorted collections.

Methods:

| Name | Description |
| --- | --- |
| `bisect_left` | Return an index to insert *value* in the `SortedCollection`. |
| `bisect_right` | Return an index to insert `value` in the `SortedCollection`. |
| `index` | Return first index of value in the `SortedCollection`. |
| `irange` | Create a [`DoubleEndedIterator`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.DoubleEndedIterator> "            DoubleEndedIterator") of values between `minimum` and `maximum`. |
| `islice` | Return a [`DoubleEndedIterator`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.DoubleEndedIterator> "            DoubleEndedIterator") that slices the `SortedCollection` from `start` to `stop`. |
| `reset` | Reset the load factor of the `SortedCollection`. |
| `clear` | Remove all values from the `SortedCollection`. |

### `bisect_left(value: T) -> int`

Return an index to insert *value* in the `SortedCollection`.

If the *value* is already present, the insertion point will be before (to the left of) any existing values.

Similar to the `bisect` module in the standard library.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | value to insert in `SortedCollection`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `int` | insertion index of value in `SortedCollection`. |

Examples:

```
from pyochain.collections import SortedList, SortedKeyList
from operator import neg

sl = SortedList([10, 11, 12, 13, 14])
assert sl.bisect_left(12) == 2

skl = SortedKeyList(neg, [5, 4, 3, 2, 1])
assert skl.bisect_left(1) == 4
```

### `bisect_right(value: T) -> int`

Return an index to insert `value` in the `SortedCollection`.

Similar to [`bisect_left`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/_sorted/_core/index.md#pyochain.collections._sorted._core.SortedCollection.bisect_left> "            bisect_left(value: T) -> int") but if *value* is already present, the insertion point will be after (to the right of) any existing values.

Similar to the `bisect` module in the standard library.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | value to insert in `SortedCollection`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `int` | insertion index of value in `SortedCollection`. |

Examples:

```
from pyochain.collections import SortedList, SortedKeyList
from operator import neg

sl = SortedList([10, 11, 12, 13, 14])
assert sl.bisect_right(12) == 3

skl = SortedKeyList(neg, [5, 4, 3, 2, 1])
assert skl.bisect_right(1) == 5
```

### `index(value: T, start: int | None = None, stop: int | None = None) -> int`

Return first index of value in the `SortedCollection`.

Raise `ValueError` if *value* is not present.

Index must be between *start* and *stop* for the *value* to be considered present.

The default value, `None`, for *start* and *stop* indicate the beginning and end of the `SortedCollection`.

Negative indices are supported.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | value in sorted list | *required* |
| `start` | `int \| None` | start index (default None, start of sorted list) | `None` |
| `stop` | `int \| None` | stop index (default None, end of sorted list) | `None` |

Returns:

| Type | Description |
| --- | --- |
| `int` | index of value |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | if value is not present |

Examples:

```
from pyochain.collections import SortedList, SortedKeyList
from operator import neg
import pytest

sl = SortedList("abcde")
assert sl.index("d") == 3
with pytest.raises(ValueError):
    sl.index("z")
skl = SortedKeyList(neg, [5, 4, 3, 2, 1])
assert skl.index(2) == 3
with pytest.raises(ValueError):
    skl.index(0)
```

### `irange(minimum: T | None = None, maximum: T | None = None, inclusive: tuple[bool, bool] = (True, True)) -> DoubleEndedIterator[T]`

Create a [`DoubleEndedIterator`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.DoubleEndedIterator> "            DoubleEndedIterator") of values between `minimum` and `maximum`.

Both `minimum` and `maximum` default to `None` which is automatically inclusive of the beginning and end of the `SortedCollection`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `minimum` | `T \| None` | minimum value to start iterating | `None` |
| `maximum` | `T \| None` | maximum value to stop iterating | `None` |
| `inclusive` | `tuple[bool, bool]` | Whether the minimum and maximum ought to be included in the range, respectively. The default is `(True, True)` such that the range is inclusive of both minimum and maximum. | `(True, True)` |

Returns:

| Type | Description |
| --- | --- |
| `DoubleEndedIterator[T]` | an `Iterator` of values between `minimum` and `maximum` |

Examples:

```
from pyochain.collections import SortedList, SortedKeyList
from operator import neg

sl = SortedList("abcdefghij")
it = sl.irange("c", "f")
assert list(it) == ["c", "d", "e", "f"]

skl = SortedKeyList(neg, [11, 12, 13, 14, 15])
it = skl.irange(14.5, 11.5)
assert list(it) == [14, 13, 12]
```

### `islice(start: int | None = None, stop: int | None = None) -> DoubleEndedIterator[T]`

Return a [`DoubleEndedIterator`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.DoubleEndedIterator> "            DoubleEndedIterator") that slices the `SortedCollection` from `start` to `stop`.

The `start` and `stop` index are treated inclusive and exclusive, respectively.

Both `start` and `stop` default to `None` which is automatically inclusive of the beginning and end of the sorted list.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `start` | `int \| None` | start index (inclusive) | `None` |
| `stop` | `int \| None` | stop index (exclusive) | `None` |

Returns:

| Type | Description |
| --- | --- |
| `DoubleEndedIterator[T]` | an `Iterator` over a slice from `start` to `stop` |

Examples:

```
from pyochain.collections import SortedList

sl = SortedList("abcdefghij")
it = sl.islice(2, 6)
assert list(it) == ["c", "d", "e", "f"]
```

### `reset(load: int) -> None`

Reset the load factor of the `SortedCollection`.

The `load` specifies the load-factor of the list.

The default load factor of 1000 works well for collections from tens to tens-of-millions of values.

Good practice is to use a value that is the cube root of the list size.

With billions of elements, the best load factor depends on your usage.

It's best to leave the load factor at the default until you start benchmarking.

Runtime complexity: `O(n)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `load` | `int` | load-factor for the sub-vectors of the `SortedCollection` | *required* |

### `clear() -> None`

Remove all values from the `SortedCollection`.

Runtime complexity: `O(n)`

## `BaseSortedListSet`

Bases: `SortedCollection[T]`, `ABC`

```

              flowchart TD
              pyochain.collections._sorted._core.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections._sorted._core.SortedCollection[SortedCollection]

                              pyochain.collections._sorted._core.SortedCollection --> pyochain.collections._sorted._core.BaseSortedListSet
                


              click pyochain.collections._sorted._core.BaseSortedListSet href "" "pyochain.collections._sorted._core.BaseSortedListSet"
              click pyochain.collections._sorted._core.SortedCollection href "" "pyochain.collections._sorted._core.SortedCollection"
            
```

Methods:

| Name | Description |
| --- | --- |
| `discard` | Remove `value` from the `SortedCollection` if it is a member. |
| `remove` | Remove `value` from the `SortedCollection`. |
| `copy` | Return a shallow copy of the `SortedCollection`. |

### `discard(value: T) -> None`

Remove `value` from the `SortedCollection` if it is a member.

If `value` is not a member, do nothing.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | `value` to discard from sorted-key list | *required* |

Examples:

```
from pyochain.collections import SortedList, SortedKeyList
from operator import neg

sl = SortedList([1, 2, 3, 4, 5])
sl.discard(5)
sl.discard(0)
assert sl == [1, 2, 3, 4]

skl = SortedKeyList(neg, [5, 4, 3, 2, 1])
skl.discard(1)
skl.discard(0)
assert skl == [5, 4, 3, 2]
```

### `remove(value: T) -> None`

Remove `value` from the `SortedCollection`.

`value` must be a member.

If `value` is not a member, raise ValueError.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | `value` to remove from the `SortedCollection` | *required* |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | if `value` is not in the `SortedCollection` |

Examples:

```
from pyochain.collections import SortedList, SortedKeyList
from operator import neg

sl = SortedList([1, 2, 3, 4, 5])
sl.remove(5)
assert sl == [1, 2, 3, 4]
try:
    sl.remove(0)
except ValueError as e:
    assert str(e) == "0 not in list"
skl = SortedKeyList(neg, [1, 2, 3, 4, 5])
skl.remove(5)
assert skl == [4, 3, 2, 1]

try:
    skl.remove(0)
except ValueError as e:
    assert str(e) == "0 not in list"
```

### `copy() -> Self`

Return a shallow copy of the `SortedCollection`.

Runtime complexity: `O(n)`

Returns:

| Type | Description |
| --- | --- |
| `Self` | new sorted-key list |

## `KeyedCollection`

Bases: `SortedCollection[T]`, `ABC`

```

              flowchart TD
              pyochain.collections._sorted._core.KeyedCollection[KeyedCollection]
              pyochain.collections._sorted._core.SortedCollection[SortedCollection]

                              pyochain.collections._sorted._core.SortedCollection --> pyochain.collections._sorted._core.KeyedCollection
                


              click pyochain.collections._sorted._core.KeyedCollection href "" "pyochain.collections._sorted._core.KeyedCollection"
              click pyochain.collections._sorted._core.SortedCollection href "" "pyochain.collections._sorted._core.SortedCollection"
            
```

Common interface for sorted collections whose values are sorted based on a key function.

Methods:

| Name | Description |
| --- | --- |
| `irange_key` | Create a [`DoubleEndedIterator`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.DoubleEndedIterator> "            DoubleEndedIterator") of values between `min_key` and `max_key`. |
| `bisect_key_left` | Return an index to insert `key` in the `SortedCollection`. |
| `bisect_key_right` | Return an index to insert `key` in the `SortedCollection`. |

### `irange_key(min_key: OT | None = None, max_key: OT | None = None, inclusive: tuple[bool, bool] = (True, True)) -> DoubleEndedIterator[T]`

Create a [`DoubleEndedIterator`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.DoubleEndedIterator> "            DoubleEndedIterator") of values between `min_key` and `max_key`.

Both `min_key` and `max_key` default to `None` which is automatically inclusive of the beginning and end of `Self`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `min_key` | `OT \| None` | minimum key to start iterating | `None` |
| `max_key` | `OT \| None` | maximum key to stop iterating | `None` |
| `inclusive` | `tuple[bool, bool]` | Whether the minimum and maximum ought to be included in the range, respectively. The default is `(True, True)` such that the range is inclusive of both minimum and maximum. | `(True, True)` |

Returns:

| Type | Description |
| --- | --- |
| `DoubleEndedIterator[T]` | `Iterator` of values between `min_key` and `max_key` |

Examples:

```
from pyochain.collections import SortedKeyList
from operator import neg

skl = SortedKeyList(neg, [11, 12, 13, 14, 15])
it = skl.irange_key(-14, -12)
assert list(it) == [14, 13, 12]
```

### `bisect_key_left(key: OT) -> int`

Return an index to insert `key` in the `SortedCollection`.

If the `key` is already present, the insertion point will be before (to the left of) any existing keys.

Similar to the `bisect` module in the standard library.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `OT` | insertion index of key in sorted-key list | *required* |

Returns:

| Type | Description |
| --- | --- |
| `int` | index |

Examples:

```
from pyochain.collections import SortedKeyList
from operator import neg

skl = SortedKeyList(neg, [5, 4, 3, 2, 1])
assert skl.bisect_key_left(-1) == 4
```

### `bisect_key_right(key: OT) -> int`

Return an index to insert `key` in the `SortedCollection`.

Similar to `bisect_key_left`, but if `key` is already present, the insertion point will be after (to the right of) any existing keys.

Similar to the `bisect` module in the standard library.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `OT` | insertion index of key in sorted-key list | *required* |

Returns:

| Type | Description |
| --- | --- |
| `int` | index |

Examples:

```
from pyochain.collections import SortedKeyList
from operator import neg

skl = SortedKeyList(neg, [5, 4, 3, 2, 1])
assert skl.bisect_key_right(-1) == 5
```
