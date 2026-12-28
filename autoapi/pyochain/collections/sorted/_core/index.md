# `pyochain.collections.sorted._core`

Classes:

| Name | Description |
| --- | --- |
| `SortedCollection` | Base class for [`SortedList`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_list/index.md#pyochain.collections.sorted._list.SortedList> "            SortedList[T: SupportsRichComparison]"), [`SortedKeyList`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_keylist/index.md#pyochain.collections.sorted._keylist.SortedKeyList> "            SortedKeyList[T, OT: SupportsRichComparison]"), [`SortedSet`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_set/index.md#pyochain.collections.sorted._set.SortedSet> "            SortedSet[T: SupportsHashableAndRichComparison]"), [`SortedKeySet`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_keyset/index.md#pyochain.collections.sorted._keyset.SortedKeySet> "            SortedKeySet[T, OT: SupportsHashableAndRichComparison]"), [`SortedDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_dict/index.md#pyochain.collections.sorted._dict.SortedDict> "            SortedDict[K: SupportsHashableAndRichComparison, V]") and [`SortedKeyDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_dict/index.md#pyochain.collections.sorted._dict.SortedKeyDict> "            SortedKeyDict[K: SupportsHashableAndRichComparison, V, OT: SupportsHashableAndRichComparison]"). |
| `BaseSortedListSet` |  |
| `KeyedCollection` | Common interface for [`SortedKeyList`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_keylist/index.md#pyochain.collections.sorted._keylist.SortedKeyList> "            SortedKeyList[T, OT: SupportsRichComparison]"), [`SortedKeySet`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_keyset/index.md#pyochain.collections.sorted._keyset.SortedKeySet> "            SortedKeySet[T, OT: SupportsHashableAndRichComparison]") and [`SortedKeyDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_dict/index.md#pyochain.collections.sorted._dict.SortedKeyDict> "            SortedKeyDict[K: SupportsHashableAndRichComparison, V, OT: SupportsHashableAndRichComparison]"), whose values are sorted based on a key function. |

## `SortedCollection[T]`

Bases: `ABC`

```

              flowchart TD
              pyochain.collections.sorted._core.SortedCollection[SortedCollection]

              

              click pyochain.collections.sorted._core.SortedCollection href "" "pyochain.collections.sorted._core.SortedCollection"
            
```

Base class for [`SortedList`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_list/index.md#pyochain.collections.sorted._list.SortedList> "            SortedList[T: SupportsRichComparison]"), [`SortedKeyList`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_keylist/index.md#pyochain.collections.sorted._keylist.SortedKeyList> "            SortedKeyList[T, OT: SupportsRichComparison]"), [`SortedSet`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_set/index.md#pyochain.collections.sorted._set.SortedSet> "            SortedSet[T: SupportsHashableAndRichComparison]"), [`SortedKeySet`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_keyset/index.md#pyochain.collections.sorted._keyset.SortedKeySet> "            SortedKeySet[T, OT: SupportsHashableAndRichComparison]"), [`SortedDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_dict/index.md#pyochain.collections.sorted._dict.SortedDict> "            SortedDict[K: SupportsHashableAndRichComparison, V]") and [`SortedKeyDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_dict/index.md#pyochain.collections.sorted._dict.SortedKeyDict> "            SortedKeyDict[K: SupportsHashableAndRichComparison, V, OT: SupportsHashableAndRichComparison]").

Methods:

| Name | Description |
| --- | --- |
| `bisect_left` | Return an index to insert `value` in the `SortedCollection`. |
| `bisect_right` | Return an index to insert `value` in the `SortedCollection`. |
| `index` | Return the first index of `value` in the `SortedCollection`. |
| `irange` | Create a [`DoubleEndedIterator`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.DoubleEndedIterator> "            DoubleEndedIterator[T]") of values between `minimum` and `maximum`. |
| `islice` | Return a [`DoubleEndedIterator`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.DoubleEndedIterator> "            DoubleEndedIterator[T]") that slices the `SortedCollection` from `start` to `stop`. |
| `reset` | Reset the load factor of the `SortedCollection`. |
| `clear` | Remove all values from the `SortedCollection`. |

### `bisect_left(value: T) -> int`

Return an index to insert `value` in the `SortedCollection`.

If `value` is already present, the insertion point will be before (to the left of) any existing values.

Similar to `bisect.bisect_left` in the standard library.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | Value to insert in the `SortedCollection`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `int` | Insertion index of `value` in the `SortedCollection`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList, SortedKeyList
> from operator import neg
>
> sl = SortedList([10, 11, 12, 13, 14])
> assert sl.bisect_left(12) == 2
>
> skl = SortedKeyList(neg, [5, 4, 3, 2, 1])
> assert skl.bisect_left(1) == 4
> ```

### `bisect_right(value: T) -> int`

Return an index to insert `value` in the `SortedCollection`.

Similar to [`bisect_left`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_core/index.md#pyochain.collections.sorted._core.SortedCollection.bisect_left> "            bisect_left(value: T) -> int"), but if `value` is already present, the insertion point will be after (to the right of) any existing values.

Similar to `bisect.bisect_right` in the standard library.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | Value to insert in the `SortedCollection`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `int` | Insertion index of `value` in the `SortedCollection`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList, SortedKeyList
> from operator import neg
>
> sl = SortedList([10, 11, 12, 13, 14])
> assert sl.bisect_right(12) == 3
>
> skl = SortedKeyList(neg, [5, 4, 3, 2, 1])
> assert skl.bisect_right(1) == 5
> ```

### `index(value: T, start: int | None = None, stop: int | None = None) -> int`

Return the first index of `value` in the `SortedCollection`.

The index must be between `start` and `stop` for `value` to be considered present.

Negative indices are supported.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | Value to look for. | *required* |
| `start` | `int \| None` | Start index. `None` means the beginning of the `SortedCollection`. | `None` |
| `stop` | `int \| None` | Stop index. `None` means the end of the `SortedCollection`. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `int` | Index of `value`. |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If `value` is not present between `start` and `stop`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList, SortedKeyList
> from operator import neg
> import pytest
>
> sl = SortedList("abcde")
> assert sl.index("d") == 3
> with pytest.raises(ValueError):
>     sl.index("z")
> skl = SortedKeyList(neg, [5, 4, 3, 2, 1])
> assert skl.index(2) == 3
> with pytest.raises(ValueError):
>     skl.index(0)
> ```

### `irange(minimum: T | None = None, maximum: T | None = None, inclusive: tuple[bool, bool] = (True, True)) -> DoubleEndedIterator[T]`

Create a [`DoubleEndedIterator`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.DoubleEndedIterator> "            DoubleEndedIterator[T]") of values between `minimum` and `maximum`.

Both `minimum` and `maximum` default to `None`, which means the beginning and end of the `SortedCollection`.

On a [`KeyedCollection`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_core/index.md#pyochain.collections.sorted._core.KeyedCollection> "            KeyedCollection[T, OT: SupportsRichComparison]"), `minimum` and `maximum` are values: the key function is applied to them before comparison.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `minimum` | `T \| None` | Minimum value to start iterating. | `None` |
| `maximum` | `T \| None` | Maximum value to stop iterating. | `None` |
| `inclusive` | `tuple[bool, bool]` | Whether `minimum` and `maximum` are included in the range, respectively. | `(True, True)` |

Returns:

| Type | Description |
| --- | --- |
| `DoubleEndedIterator[T]` | An `Iterator` of values between `minimum` and `maximum`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList, SortedKeyList
> from operator import neg
>
> sl = SortedList("abcdefghij")
> it = sl.irange("c", "f")
> assert list(it) == ["c", "d", "e", "f"]
>
> skl = SortedKeyList(neg, [11, 12, 13, 14, 15])
> it = skl.irange(14.5, 11.5)
> assert list(it) == [14, 13, 12]
> ```

### `islice(start: int | None = None, stop: int | None = None) -> DoubleEndedIterator[T]`

Return a [`DoubleEndedIterator`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.DoubleEndedIterator> "            DoubleEndedIterator[T]") that slices the `SortedCollection` from `start` to `stop`.

The `start` and `stop` indices are inclusive and exclusive, respectively.

Both `start` and `stop` default to `None`, which means the beginning and end of the `SortedCollection`.

Negative indices are supported.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `start` | `int \| None` | Start index (inclusive). | `None` |
| `stop` | `int \| None` | Stop index (exclusive). | `None` |

Returns:

| Type | Description |
| --- | --- |
| `DoubleEndedIterator[T]` | An `Iterator` over the values from `start` to `stop`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList("abcdefghij")
> it = sl.islice(2, 6)
> assert list(it) == ["c", "d", "e", "f"]
> ```

### `reset(load: int) -> None`

Reset the load factor of the `SortedCollection`.

The default load factor of 1000 works well for collections from tens to tens-of-millions of values.

Good practice is to use a value that is the cube root of the collection size.

With billions of elements, the best load factor depends on your usage.

It's best to leave the load factor at the default until you start benchmarking.

Runtime complexity: `O(n)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `load` | `int` | Load factor for the sub-vectors of the `SortedCollection`. | *required* |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If `load` is lower than 1 or greater than 2147483647. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
> import pytest
>
> sl = SortedList(range(10))
> sl.reset(2)
> assert sl == list(range(10))
> with pytest.raises(ValueError):
>     sl.reset(0)
> ```

### `clear() -> None`

Remove all values from the `SortedCollection`.

Runtime complexity: `O(n)`

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList([1, 2, 3])
> sl.clear()
> assert sl.is_empty()
> ```

## `BaseSortedListSet[T]`

Bases: `SortedCollection[T]`, `ABC`

```

              flowchart TD
              pyochain.collections.sorted._core.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections.sorted._core.SortedCollection[SortedCollection]

                              pyochain.collections.sorted._core.SortedCollection --> pyochain.collections.sorted._core.BaseSortedListSet
                


              click pyochain.collections.sorted._core.BaseSortedListSet href "" "pyochain.collections.sorted._core.BaseSortedListSet"
              click pyochain.collections.sorted._core.SortedCollection href "" "pyochain.collections.sorted._core.SortedCollection"
            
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
| `value` | `T` | Value to discard from the `SortedCollection`. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList, SortedKeyList
> from operator import neg
>
> data = Range(1, 6)
>
> sl = SortedList(data)
> sl.discard(5)
> sl.discard(0)
> assert sl == [1, 2, 3, 4]
>
> skl = SortedKeyList(neg, data.rev())
> skl.discard(1)
> skl.discard(0)
> assert skl == [5, 4, 3, 2]
> ```

### `remove(value: T) -> None`

Remove `value` from the `SortedCollection`.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | Value to remove from the `SortedCollection`. | *required* |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If `value` is not a member of a [`BaseSortedList`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_list/index.md#pyochain.collections.sorted._list.BaseSortedList> "            BaseSortedList[T]"). |
| `KeyError` | If `value` is not a member of a [`BaseSortedSet`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_set/index.md#pyochain.collections.sorted._set.BaseSortedSet> "            BaseSortedSet[T]"). |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList, SortedKeyList
> from operator import neg
> import pytest
>
> data = range(1, 6)
>
> sl = SortedList(data)
> sl.remove(5)
> assert sl == [1, 2, 3, 4]
> with pytest.raises(ValueError, match="0 not in list"):
>     sl.remove(0)
>
> skl = SortedKeyList(neg, data)
> skl.remove(5)
> assert skl == [4, 3, 2, 1]
> with pytest.raises(ValueError, match="0 not in list"):
>     skl.remove(0)
> ```

### `copy() -> Self`

Return a shallow copy of the `SortedCollection`.

Runtime complexity: `O(n)`

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `SortedCollection` with the same values. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList([3, 1, 2])
> copied = sl.copy()
> copied.append(4)
> assert sl == [1, 2, 3]
> assert copied == [1, 2, 3, 4]
> ```

## `KeyedCollection[T, OT: SupportsRichComparison]`

Bases: `SortedCollection[T]`, `ABC`

```

              flowchart TD
              pyochain.collections.sorted._core.KeyedCollection[KeyedCollection]
              pyochain.collections.sorted._core.SortedCollection[SortedCollection]

                              pyochain.collections.sorted._core.SortedCollection --> pyochain.collections.sorted._core.KeyedCollection
                


              click pyochain.collections.sorted._core.KeyedCollection href "" "pyochain.collections.sorted._core.KeyedCollection"
              click pyochain.collections.sorted._core.SortedCollection href "" "pyochain.collections.sorted._core.SortedCollection"
            
```

Common interface for [`SortedKeyList`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_keylist/index.md#pyochain.collections.sorted._keylist.SortedKeyList> "            SortedKeyList[T, OT: SupportsRichComparison]"), [`SortedKeySet`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_keyset/index.md#pyochain.collections.sorted._keyset.SortedKeySet> "            SortedKeySet[T, OT: SupportsHashableAndRichComparison]") and [`SortedKeyDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_dict/index.md#pyochain.collections.sorted._dict.SortedKeyDict> "            SortedKeyDict[K: SupportsHashableAndRichComparison, V, OT: SupportsHashableAndRichComparison]"), whose values are sorted based on a key function.

Methods:

| Name | Description |
| --- | --- |
| `irange_key` | Create a [`DoubleEndedIterator`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.DoubleEndedIterator> "            DoubleEndedIterator[T]") of values between `min_key` and `max_key`. |
| `bisect_key_left` | Return an index to insert a value with key `key` in the `SortedCollection`. |
| `bisect_key_right` | Return an index to insert a value with key `key` in the `SortedCollection`. |

### `irange_key(min_key: OT | None = None, max_key: OT | None = None, inclusive: tuple[bool, bool] = (True, True)) -> DoubleEndedIterator[T]`

Create a [`DoubleEndedIterator`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.DoubleEndedIterator> "            DoubleEndedIterator[T]") of values between `min_key` and `max_key`.

Both `min_key` and `max_key` default to `None`, which means the beginning and end of the `SortedCollection`.

Unlike [`irange`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_core/index.md#pyochain.collections.sorted._core.SortedCollection.irange> "            irange(minimum: T | None = None, maximum: T | None = None, inclusive: tuple[bool, bool] = (True, True)) -> DoubleEndedIterator[T]"), `min_key` and `max_key` are **already** keys: the key function is not applied to them.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `min_key` | `OT \| None` | Minimum key to start iterating. | `None` |
| `max_key` | `OT \| None` | Maximum key to stop iterating. | `None` |
| `inclusive` | `tuple[bool, bool]` | Whether `min_key` and `max_key` are included in the range, respectively. | `(True, True)` |

Returns:

| Type | Description |
| --- | --- |
| `DoubleEndedIterator[T]` | An `Iterator` of values whose keys are between `min_key` and `max_key`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedKeyList
> from operator import neg
>
> skl = SortedKeyList(neg, [11, 12, 13, 14, 15])
> it = skl.irange_key(-14, -12)
> assert list(it) == [14, 13, 12]
> ```

### `bisect_key_left(key: OT) -> int`

Return an index to insert a value with key `key` in the `SortedCollection`.

If `key` is already present, the insertion point will be before (to the left of) any existing keys.

Similar to `bisect.bisect_left` in the standard library.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `OT` | Key to look for. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `int` | Insertion index of `key`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedKeyList
> from operator import neg
>
> skl = SortedKeyList(neg, [5, 4, 3, 2, 1])
> assert skl.bisect_key_left(-1) == 4
> ```

### `bisect_key_right(key: OT) -> int`

Return an index to insert a value with key `key` in the `SortedCollection`.

Similar to [`bisect_key_left`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_core/index.md#pyochain.collections.sorted._core.KeyedCollection.bisect_key_left> "            bisect_key_left(key: OT) -> int"), but if `key` is already present, the insertion point will be after (to the right of) any existing keys.

Similar to `bisect.bisect_right` in the standard library.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `OT` | Key to look for. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `int` | Insertion index of `key`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedKeyList
> from operator import neg
>
> skl = SortedKeyList(neg, [5, 4, 3, 2, 1])
> assert skl.bisect_key_right(-1) == 5
> ```
