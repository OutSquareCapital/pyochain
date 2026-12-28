# `pyochain.collections._counter`

Classes:

| Name | Description |
| --- | --- |
| `PyoCounter` | Dict subclass for counting hashable items. |

## `PyoCounter[T]`

Bases: `PyoMutableMapping[T, int]`, `PyoReversible[T]`

```

              flowchart TD
              pyochain.collections._counter.PyoCounter[PyoCounter]
              pyochain.abc._mappings.PyoMutableMapping[PyoMutableMapping]
              pyochain.abc._mappings.PyoMapping[PyoMapping]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._sequences.PyoReversible[PyoReversible]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.abc._mappings.PyoMutableMapping --> pyochain.collections._counter.PyoCounter
                                pyochain.abc._mappings.PyoMapping --> pyochain.abc._mappings.PyoMutableMapping
                                pyochain.abc._collection.PyoCollection --> pyochain.abc._mappings.PyoMapping
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                




                pyochain.abc._sequences.PyoReversible --> pyochain.collections._counter.PyoCounter
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                





              click pyochain.collections._counter.PyoCounter href "" "pyochain.collections._counter.PyoCounter"
              click pyochain.abc._mappings.PyoMutableMapping href "" "pyochain.abc._mappings.PyoMutableMapping"
              click pyochain.abc._mappings.PyoMapping href "" "pyochain.abc._mappings.PyoMapping"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._sequences.PyoReversible href "" "pyochain.abc._sequences.PyoReversible"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

Dict subclass for counting hashable items.

Sometimes called a bag or multiset. Elements are stored as dictionary keys and their counts are stored as dictionary values.

```
from pyochain.collections import PyoCounter

c = PyoCounter("abcdeabcdabcaba")  # count elements from a string

# three most common elements
assert c.most_common(3) == [("a", 5), ("b", 4), ("c", 3)]

# list all unique elements
assert c.iter().sort() == ["a", "b", "c", "d", "e"]

# list elements with repetitions
joined = c.elements().iter().sort().iter().join("")
assert joined == "aaaaabbbbcccdde"

# total of all counts
assert c.values().iter().sum() == 15
# count of letter 'a'
assert c["a"] == 5
# update counts from an iterable
for elem in "shazam":
    # by adding 1 to each element's count
    c[elem] += 1
# now there are seven 'a'
assert c["a"] == 7

# remove all 'b'
del c["b"]
# now there are zero 'b'
assert c["b"] == 0

# make another counter
d = PyoCounter("simsalabim")
# add in the second counter
c.update(d)
# now there are nine 'a'
assert c["a"] == 9

c.clear()  # empty the counter
assert c == PyoCounter()
```

Note: If a count is set to zero or reduced to zero, it will remain in the counter until the entry is deleted or the counter is cleared:

```
c = PyoCounter("aaabbc")
c["b"] -= 2  # reduce the count of 'b' by two
# 'b' is still in, but its count is zero
assert c.most_common() == [("a", 3), ("c", 1), ("b", 0)]
```

If given, count elements from an input iterable.

Or, initialize the count from another mapping of elements to their counts.

```
c = PyoCounter()  # a new, empty counter
assert c.is_empty()
c = PyoCounter("gallahad")  # a new counter from an iterable
assert c["a"] == 3
c = PyoCounter({"a": 4, "b": 2})  # a new counter from a mapping
assert c["b"] == 2
```

Methods:

| Name | Description |
| --- | --- |
| `__missing__` | The count of elements not in the PyoCounter is zero. |
| `__delitem__` | Like dict.**delitem**() but does not raise KeyError for missing values. |
| `__add__` | Add counts from two counters. |
| `__sub__` | Subtract count, but keep only results with positive counts. |
| `__or__` | Union is the maximum of value in either of the input counters. |
| `__and__` | Intersection is the minimum of corresponding counts. |
| `__pos__` | Adds an empty counter, effectively stripping negative and zero counts. |
| `__neg__` | Subtracts from an empty counter. |
| `__iadd__` | Inplace add from another counter, keeping only positive counts. |
| `__isub__` | Inplace subtract counter, but keep only results with positive counts. |
| `__ior__` | Inplace union is the maximum of value from either counter. |
| `__iand__` | Inplace intersection is the minimum of corresponding counts. |
| `__eq__` | True if all counts agree. Missing counts are treated as zero. |
| `__ne__` | True if any counts disagree. Missing counts are treated as zero. |
| `__le__` | True if all counts in self are a subset of those in other. |
| `__lt__` | True if all counts in self are a proper subset of those in other. |
| `__ge__` | True if all counts in self are a superset of those in other. |
| `__gt__` | True if all counts in self are a proper superset of those in other. |
| `__xor__` | Symmetric difference. Absolute value of count differences. |
| `__ixor__` | Inplace symmetric difference. Absolute value of count differences. |
| `total` | Sum of the counts. |
| `most_common` | List the n most common elements and their counts from the most common to the least. |
| `elements` | `Iterator` over elements repeating each as many times as its count. |
| `update` | Like dict.update() but add counts instead of replacing them. |
| `subtract` | Like dict.update() but subtracts counts instead of replacing them. |
| `copy` | Return a shallow copy. |

### `__missing__(key: T) -> int`

The count of elements not in the PyoCounter is zero.

This is needed so that self\[missing\_item\] does not raise `KeyError`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `T` | The missing element to look up. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `int` | The count of the missing element, which is always zero. |

### `__delitem__(elem: T) -> None`

Like dict.**delitem**() but does not raise KeyError for missing values.

### `__add__[S](other: PyoCounter[S]) -> PyoCounter[T | S]`

Add counts from two counters.

```
from pyochain.collections import PyoCounter

added = PyoCounter("abbb") + PyoCounter("bcc")
assert added == PyoCounter({"b": 4, "c": 2, "a": 1})
```

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `PyoCounter[S]` | Another counter to add counts from. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoCounter[T \| S]` | A new counter with the added counts. |

### `__sub__(other: PyoCounter[T]) -> PyoCounter[T]`

Subtract count, but keep only results with positive counts.

```
from pyochain.collections import PyoCounter

subtracted = PyoCounter("abbbc") - PyoCounter("bccd")
assert subtracted == PyoCounter({"b": 2, "a": 1})
```

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `PyoCounter[T]` | Another counter to subtract counts from. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoCounter[T]` | A new counter with the subtracted counts, keeping only positive counts. |

### `__or__[S](other: PyoCounter[S]) -> PyoCounter[T | S]`

Union is the maximum of value in either of the input counters.

```
from pyochain.collections import PyoCounter

union = PyoCounter("abbb") | PyoCounter("bcc")
assert union == PyoCounter({"b": 3, "c": 2, "a": 1})
```

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `PyoCounter[S]` | Another counter to take the union with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoCounter[T \| S]` | A new counter with the union of counts. |

### `__and__(other: PyoCounter[T]) -> PyoCounter[T]`

Intersection is the minimum of corresponding counts.

```
from pyochain.collections import PyoCounter

union = PyoCounter("abbb") & PyoCounter("bcc")
assert union == PyoCounter({"b": 1})
```

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `PyoCounter[T]` | Another counter to take the intersection with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoCounter[T]` | A new counter with the intersection of counts. |

### `__pos__() -> PyoCounter[T]`

Adds an empty counter, effectively stripping negative and zero counts.

Returns:

| Type | Description |
| --- | --- |
| `PyoCounter[T]` | A new counter with only positive counts. |

### `__neg__() -> PyoCounter[T]`

Subtracts from an empty counter.

Strips positive and zero counts, and flips the sign on negative counts.

Returns:

| Type | Description |
| --- | --- |
| `PyoCounter[T]` | A new counter. |

### `__iadd__(other: SupportsItems[T, int]) -> Self`

Inplace add from another counter, keeping only positive counts.

```
from pyochain.collections import PyoCounter

c = PyoCounter("abbb")
c += PyoCounter("bcc")
assert c == PyoCounter({"b": 4, "c": 2, "a": 1})
```

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `SupportsItems[T, int]` | Another counter or mapping to add counts from. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | The updated counter with the added counts. |

### `__isub__(other: SupportsItems[T, int]) -> Self`

Inplace subtract counter, but keep only results with positive counts.

```
from pyochain.collections import PyoCounter

c = PyoCounter("abbbc")
c -= PyoCounter("bccd")
assert c == PyoCounter({"b": 2, "a": 1})
```

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `SupportsItems[T, int]` | Another counter or mapping to subtract counts from. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | The updated counter with the subtracted counts. |

### `__ior__(other: SupportsItems[T, int]) -> Self`

Inplace union is the maximum of value from either counter.

```
from pyochain.collections import PyoCounter

c = PyoCounter("abbb")
c |= PyoCounter("bcc")
assert c == PyoCounter({"b": 3, "c": 2, "a": 1})
```

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `SupportsItems[T, int]` | Another counter or mapping to take the union with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | The updated counter with the union of counts. |

### `__iand__(other: Mapping[T, int]) -> Self`

Inplace intersection is the minimum of corresponding counts.

```
from pyochain.collections import PyoCounter

c = PyoCounter("abbb")
c &= PyoCounter("bcc")
assert c == PyoCounter({"b": 1})
```

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Mapping[T, int]` | Another counter or mapping to take the intersection with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | The updated counter with the intersection of counts. |

### `__eq__(other: object) -> bool`

True if all counts agree. Missing counts are treated as zero.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | The object to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | True if all counts agree, False otherwise. If `other` is not a `PyoCounter`, a `Dict` or a `dict`, returns NotImplemented. |

### `__ne__(other: object) -> bool`

True if any counts disagree. Missing counts are treated as zero.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | The object to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | True if any counts disagree, False otherwise. If `other` is not a `PyoCounter`, a `Dict` or a `dict`, returns NotImplemented. |

### `__le__(other: PyoCounter[Any]) -> bool`

True if all counts in self are a subset of those in other.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `PyoCounter[Any]` | The counter to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | True if all counts in self are a subset of those in other, False otherwise. |

### `__lt__(other: PyoCounter[Any]) -> bool`

True if all counts in self are a proper subset of those in other.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `PyoCounter[Any]` | The counter to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | True if all counts in self are a proper subset of those in other, False otherwise. |

### `__ge__(other: PyoCounter[Any]) -> bool`

True if all counts in self are a superset of those in other.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `PyoCounter[Any]` | The counter to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | True if all counts in self are a superset of those in other, False otherwise. |

### `__gt__(other: PyoCounter[Any]) -> bool`

True if all counts in self are a proper superset of those in other.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `PyoCounter[Any]` | The counter to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | True if all counts in self are a proper superset of those in other, False otherwise. |

### `__xor__[S](other: PyoCounter[S]) -> PyoCounter[T | S]`

Symmetric difference. Absolute value of count differences.

The symmetric difference p ^ q is equivalent to:

```
(p - q) | (q - p).
```

For each element, symmetric difference gives the same result as:

```
max(p[elem], q[elem]) - min(p[elem], q[elem])
```

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `PyoCounter[S]` | The counter to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoCounter[T \| S]` | A new counter with the symmetric difference of counts. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections import PyoCounter
>
> symmetric_diff = PyoCounter(a=5, b=3, c=2, d=2) ^ PyoCounter(
>     a=1, b=3, c=5, e=1
> )
> assert symmetric_diff == PyoCounter({"a": 4, "c": 3, "d": 2, "e": 1})
> ```

### `__ixor__(other: PyoCounter[T]) -> Self`

Inplace symmetric difference. Absolute value of count differences.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `PyoCounter[T]` | The counter to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | The updated counter with the symmetric difference of counts. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections import PyoCounter
>
> c = PyoCounter(a=5, b=3, c=2, d=2)
> c ^= PyoCounter(a=1, b=3, c=5, e=1)
> assert c == PyoCounter({"a": 4, "c": 3, "d": 2, "e": 1})
> ```

### `total() -> int`

Sum of the counts.

Returns:

| Type | Description |
| --- | --- |
| `int` | The sum of all counts in the PyoCounter. |

### `most_common(n: int | None = None) -> Vec[tuple[T, int]]`

List the n most common elements and their counts from the most common to the least.

```
from pyochain.collections import PyoCounter

most_commons = PyoCounter("abracadabra").most_common(3)
assert most_commons == [("a", 5), ("b", 2), ("r", 2)]
```

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `n` | `int \| None` | The number of most common elements to return. If `None`, return all elements. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Vec[tuple[T, int]]` | A list of tuples containing the n most common elements and their counts. |

### `elements() -> PyoIterator[T]`

`Iterator` over elements repeating each as many times as its count.

```
from pyochain.collections import PyoCounter

c = PyoCounter("ABCABC")
assert c.elements().sort() == ["A", "A", "B", "B", "C", "C"]
```

Knuth's example for prime factors of 1836: 2**2 \* 3**3 \* 17\*\*1

```
import math

prime_factors = PyoCounter({2: 2, 3: 3, 17: 1})
assert math.prod(prime_factors.elements()) == 1836
```

Note, if an element's count has been set to zero or is a negative number, elements() will ignore it.

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[T]` | An iterator over elements repeating each as many times as its count. |

### `update(iterable: Mapping[T, int] | Iterable[T] | None = None, /, **kwargs: int) -> None`

```
update(iterable: None = None, /, **kwargs: int) -> None
```

```
update(iterable: Mapping[T, int], /, **kwargs: int) -> None
```

```
update(iterable: Iterable[T], /, **kwargs: int) -> None
```

Like dict.update() but add counts instead of replacing them.

Source can be an iterable, a dictionary, or another PyoCounter instance.

> [!NOTE]
>
> The regular dict.update() operation makes no sense here because the replace behavior results in some of the original untouched counts being mixed-in with all of the other counts for a mismash that doesn't have a straight-forward interpretation in most counting contexts. Instead, we implement straight-addition. Both the inputs and outputs are allowed to contain zero and negative counts.

```
from pyochain.collections import PyoCounter

c = PyoCounter("which")
c.update("witch")  # add elements from another iterable
d = PyoCounter("watch")
c.update(d)  # add elements from another counter
# four 'h' in which, witch, and watch
assert c["h"] == 4
```

### `subtract(iterable: Mapping[T, int] | Iterable[T] | None = None, /, **kwargs: int) -> None`

```
subtract(iterable: None = None, /, **kwargs: int) -> None
```

```
subtract(
    mapping: Mapping[T, int], /, **kwargs: int
) -> None
```

```
subtract(iterable: Iterable[T], /, **kwargs: int) -> None
```

Like dict.update() but subtracts counts instead of replacing them.

Counts can be reduced below zero. Both the inputs and outputs are allowed to contain zero and negative counts.

Source can be an iterable, a dictionary, or another PyoCounter instance.

```
from pyochain.collections import PyoCounter

c = PyoCounter("which")
c.subtract("witch")  # subtract elements from another iterable
c.subtract(PyoCounter("watch"))  # subtract elements from another counter
# 2 in which, minus 1 in witch, minus 1 in watch
assert c["h"] == 0
# 1 in which, minus 1 in witch, minus 1 in watch
assert c["w"] == -1
```

### `copy() -> Self`

Return a shallow copy.
