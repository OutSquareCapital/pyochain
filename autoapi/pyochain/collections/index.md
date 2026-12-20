# `pyochain.collections`

Additional collection types.

Classes:

| Name | Description |
| --- | --- |
| `PyoCounter` | Dict subclass for counting hashable items. |
| `Deque` | Deques are a generalization of stacks and queues (the name is pronounced “deck” and is short for “double-ended queue”). |
| `Heap` | Abstract base class for heaps. |
| `HeapMax` | Heap implementation that maintains the largest element at the top. |
| `HeapMin` | Heap implementation that maintains the smallest element at the top. |
| `SortedDict` | A `MutableMapping` whose keys are maintained in sorted order. |
| `SortedItemsView` | A dynamic view of a [`SortedDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/_sorted/_dict/index.md#pyochain.collections._sorted._dict.SortedDict> "            SortedDict")'s items. |
| `SortedKeyDict` | A `MutableMapping` whose keys are maintained in sorted order based on a key function. |
| `SortedKeyList` | A `MutableSequence` that maintains its values in sorted order based on a key function. |
| `SortedKeySet` | A `MutableSet` whose values are maintained in sorted order based on a key function. |
| `SortedKeysView` | A dynamic view of a [`SortedDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/_sorted/_dict/index.md#pyochain.collections._sorted._dict.SortedDict> "            SortedDict")'s keys. |
| `SortedList` | A `MutableSequence` that maintains its values in sorted order. |
| `SortedSet` | A `MutableSet` whose values are maintained in sorted order. |
| `SortedValuesView` | A dynamic view of a [`SortedDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/_sorted/_dict/index.md#pyochain.collections._sorted._dict.SortedDict> "            SortedDict")'s values, ordered by their keys. |
| `StableSet` | A mutable collection of unique elements which remember their insertion order. |

## `PyoCounter`

Bases: `PyoMutableMapping[T, int]`, `PyoReversible[T]`

```

              flowchart TD
              pyochain.collections.PyoCounter[PyoCounter]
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

                              pyochain.abc._mappings.PyoMutableMapping --> pyochain.collections.PyoCounter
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
                




                pyochain.abc._sequences.PyoReversible --> pyochain.collections.PyoCounter
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                





              click pyochain.collections.PyoCounter href "" "pyochain.collections.PyoCounter"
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

### `__or__[S](other: PyoCounter[T]) -> PyoCounter[T]`

Union is the maximum of value in either of the input counters.

```
from pyochain.collections import PyoCounter

union = PyoCounter("abbb") | PyoCounter("bcc")
assert union == PyoCounter({"b": 3, "c": 2, "a": 1})
```

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `PyoCounter[T]` | Another counter to take the union with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoCounter[T]` | A new counter with the union of counts. |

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
| `bool` | True if all counts agree, False otherwise. If `other` is not a PyoCounter or dict, returns NotImplemented. |

### `__ne__(other: object) -> bool`

True if any counts disagree. Missing counts are treated as zero.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | The object to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | True if any counts disagree, False otherwise. If `other` is not a PyoCounter or dict, returns NotImplemented. |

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

## `Deque`

Bases: `PyoMutableSequence[T]`, `ArgsWrapper[T]`

```

              flowchart TD
              pyochain.collections.Deque[Deque]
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
              pyochain.constructors.ArgsWrapper[ArgsWrapper]
              pyochain.constructors.FromArgs[FromArgs]
              pyochain.constructors.FromIter[FromIter]
              pyochain.constructors.Wrapper[Wrapper]

                              pyochain.abc._sequences.PyoMutableSequence --> pyochain.collections.Deque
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
                




                pyochain.constructors.ArgsWrapper --> pyochain.collections.Deque
                                pyochain.constructors.FromArgs --> pyochain.constructors.ArgsWrapper
                                pyochain.constructors.FromIter --> pyochain.constructors.FromArgs
                

                pyochain.constructors.Wrapper --> pyochain.constructors.ArgsWrapper
                



              click pyochain.collections.Deque href "" "pyochain.collections.Deque"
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
              click pyochain.constructors.ArgsWrapper href "" "pyochain.constructors.ArgsWrapper"
              click pyochain.constructors.FromArgs href "" "pyochain.constructors.FromArgs"
              click pyochain.constructors.FromIter href "" "pyochain.constructors.FromIter"
              click pyochain.constructors.Wrapper href "" "pyochain.constructors.Wrapper"
            
```

Deques are a generalization of stacks and queues (the name is pronounced “deck” and is short for “double-ended queue”).

Deques support thread-safe, memory efficient appends and pops from either side of the deque with approximately the same O(1) performance in either direction.

Though list objects support similar operations, they are optimized for fast fixed-length operations and incur O(n) memory movement costs for pop(0) and insert(0, v) operations which change both the size and position of the underlying data representation.

If `max_length` is not specified or is `None`, `Deque`s may grow to an arbitrary length.

Otherwise, the `Deque` is bounded to the specified maximum length.

Once a bounded length `Deque` is full, when new items are added, a corresponding number of items are discarded from the opposite end.

Bounded length `Deque`s provide functionality similar to the tail filter in Unix.

They are also useful for tracking transactions and other pools of data where only the most recent activity is of interest.

> [!NOTE]
>
> Adapted from Python Software Foundation documentation for `collections.deque`.
>
> Copyright (c) 2001-2024 PSF. Used under PSF License.
>
> See https://docs.python.org/3/library/collections.html\#collections.deque for more details.

Methods:

| Name | Description |
| --- | --- |
| `__new__` | Returns a new `Deque` object initialized left-to-right (using append()) from `data`. |
| `__iter__` | Return an iterator over the elements in the deque. |
| `__copy__` | Return a shallow copy of a deque. |
| `__len__` | Return len(self). |
| `__getitem__` | Return self\[key\]. |
| `__setitem__` | Set self\[key\] to value. |
| `__delitem__` | Delete self\[key\]. |
| `__contains__` | Return bool(key in self). |
| `__iadd__` | Implement self+=value. |
| `__add__` | Return self+value. |
| `__mul__` | Return self\*value. |
| `__imul__` | Implement self\*=value. |
| `__lt__` | Return self\<value. |
| `__le__` | Return self\<=value. |
| `__gt__` | Return self\>value. |
| `__ge__` | Return self\>=value. |
| `__eq__` | Return self==value. |
| `append_left` | Add an element to the left side of the deque. |
| `copy` | Return a shallow copy of a deque. |
| `extend_left` | Extend the left side of the deque with elements from the iterable. |
| `pop_left` | Remove and return the leftmost element. |
| `rotate` | Rotate the deque n steps. |
| `insert` | Insert value before index. |

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `max_length` | `Final[int \| None]` | Final\[int \| None\]: the maximum length of the `Deque`. |

### `max_length: Final[int | None]`

Final\[int | None\]: the maximum length of the `Deque`.

If not specified or None, the `Deque` is unbounded.

### `__new__(data: Iterable[T] | T = (), /, *elements: T, max_length: int | None = None) -> Self`

```
__new__(*, max_length: int | None = ...) -> Self
```

```
__new__(
    data: Iterable[T], /, *, max_length: int | None = ...
) -> Self
```

```
__new__(
    data: T, /, *elements: T, max_length: int | None = ...
) -> Self
```

Returns a new `Deque` object initialized left-to-right (using append()) from `data`.

If no positional arguments are provided, an empty `Deque` is created.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `data` | `Iterable[T] \| T` | The initial data to populate the `Deque`. Defaults to `()`. | `()` |
| `*elements` | `T` | Additional elements to append to the `Deque` after `data`. | `()` |
| `max_length` | `int \| None` | The maximum length of the `Deque`. If not specified or `None`, the `Deque` is unbounded. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `Deque` instance. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections import Deque
>
> # Create an empty Deque
> assert Deque() == Deque(()) == Deque([])
> assert Deque().is_empty()
>
> # Create a Deque from an iterable
> assert Deque(1, 2, 3) == Deque(1, 2, 3) == Deque(range(1, 4))
> # Create a Deque from individual elements
> assert Deque(4, 5, 6) == Deque(4, 5, 6)
> # Create a bounded Deque with a maximum length of 3
> assert Deque(range(10), max_length=3) == Deque(7, 8, 9)
> ```

### `__iter__() -> Iterator[T]`

Return an iterator over the elements in the deque.

### `__copy__() -> Deque[T]`

Return a shallow copy of a deque.

### `__len__() -> int`

Return len(self).

### `__getitem__(key: SupportsIndex) -> T`

Return self\[key\].

### `__setitem__(key: SupportsIndex, value: T) -> None`

Set self\[key\] to value.

### `__delitem__(key: SupportsIndex) -> None`

Delete self\[key\].

### `__contains__(key: object) -> bool`

Return bool(key in self).

### `__iadd__(value: Iterable[T]) -> Deque[T]`

Implement self+=value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Iterable[T]` | The values to add to the right end of the `Deque`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Deque[T]` | The modified `Deque` instance after in-place addition. |

### `__add__(value: IntoDeque[T]) -> Deque[T]`

Return self+value.

### `__mul__(value: int) -> Deque[T]`

Return self\*value.

### `__imul__(value: int) -> Deque[T]`

Implement self\*=value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `int` | The number of times to repeat the `Deque`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Deque[T]` | The modified `Deque` instance after in-place multiplication. |

### `__lt__(value: IntoDeque[T]) -> bool`

Return self\<value.

### `__le__(value: IntoDeque[T]) -> bool`

Return self\<=value.

### `__gt__(value: IntoDeque[T]) -> bool`

Return self\>value.

### `__ge__(value: IntoDeque[T]) -> bool`

Return self\>=value.

### `__eq__(value: object) -> bool`

Return self==value.

### `append_left(x: T) -> None`

Add an element to the left side of the deque.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `x` | `T` | The element to add to the left side of the `Deque`. | *required* |

Examples:

```
from pyochain.collections import Deque

d = Deque(1, 2, 3)
d.append_left(0)

assert d == Deque(0, 1, 2, 3)
```

### `copy() -> Deque[T]`

Return a shallow copy of a deque.

Returns:

| Type | Description |
| --- | --- |
| `Deque[T]` | A new `Deque` instance that is a shallow copy of the original. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections import Deque
>
> d = Deque(1, 2, 3)
> d_copy = d.copy()
>
> assert d_copy == Deque(1, 2, 3)
> d.append(4)
> assert d == Deque(1, 2, 3, 4)
> assert d_copy == Deque(1, 2, 3)
> ```

### `extend_left(iterable: Iterable[T]) -> None`

Extend the left side of the deque with elements from the iterable.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `iterable` | `Iterable[T]` | The elements to add to the left side of the `Deque`. | *required* |

Examples:

```
from pyochain.collections import Deque

d = Deque(1, 2, 3)
d.extend_left([0, -1])

assert d == Deque(-1, 0, 1, 2, 3)
```

### `pop_left() -> T`

Remove and return the leftmost element.

Returns:

| Type | Description |
| --- | --- |
| `T` | The leftmost element of the deque. |

Examples:

```
from pyochain.collections import Deque

d = Deque(1, 2, 3)

assert d.pop_left() == 1
assert d == Deque(2, 3)
```

### `rotate(n: int = 1) -> Self`

Rotate the deque n steps.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `n` | `int` | The number of steps to rotate the deque. If n is positive, rotates right. if negative, rotates left. | `1` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | The modified `Deque` instance after rotation. |

Examples:

```
from pyochain.collections import Deque

d = Deque(1, 2, 3, 4, 5)

assert d.rotate(2) == Deque(4, 5, 1, 2, 3)
assert d.rotate(-3) == Deque(2, 3, 4, 5, 1)
```

### `insert(index: int, value: T) -> None`

Insert value before index.

## `Heap`

Bases: `PyoMutableSequence[T]`, `ABC`

```

              flowchart TD
              pyochain.collections.Heap[Heap]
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

                              pyochain.abc._sequences.PyoMutableSequence --> pyochain.collections.Heap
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
                






              click pyochain.collections.Heap href "" "pyochain.collections.Heap"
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

## `HeapMax`

Bases: `Heap[T]`

```

              flowchart TD
              pyochain.collections.HeapMax[HeapMax]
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

                              pyochain.collections._heap.Heap --> pyochain.collections.HeapMax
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
                







              click pyochain.collections.HeapMax href "" "pyochain.collections.HeapMax"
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

## `HeapMin`

Bases: `Heap[T]`

```

              flowchart TD
              pyochain.collections.HeapMin[HeapMin]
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

                              pyochain.collections._heap.Heap --> pyochain.collections.HeapMin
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
                







              click pyochain.collections.HeapMin href "" "pyochain.collections.HeapMin"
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

## `SortedDict`

Bases: `BaseSortedDict[K, V]`

```

              flowchart TD
              pyochain.collections.SortedDict[SortedDict]
              pyochain.collections._sorted._dict.BaseSortedDict[BaseSortedDict]
              pyochain.abc._mappings.PyoMutableMapping[PyoMutableMapping]
              pyochain.abc._mappings.PyoMapping[PyoMapping]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.collections._sorted._core.SortedCollection[SortedCollection]
              pyochain.abc._sequences.PyoReversible[PyoReversible]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.collections._sorted._dict.BaseSortedDict --> pyochain.collections.SortedDict
                                pyochain.abc._mappings.PyoMutableMapping --> pyochain.collections._sorted._dict.BaseSortedDict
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
                




                pyochain.collections._sorted._core.SortedCollection --> pyochain.collections._sorted._dict.BaseSortedDict
                
                pyochain.abc._sequences.PyoReversible --> pyochain.collections._sorted._dict.BaseSortedDict
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                






              click pyochain.collections.SortedDict href "" "pyochain.collections.SortedDict"
              click pyochain.collections._sorted._dict.BaseSortedDict href "" "pyochain.collections._sorted._dict.BaseSortedDict"
              click pyochain.abc._mappings.PyoMutableMapping href "" "pyochain.abc._mappings.PyoMutableMapping"
              click pyochain.abc._mappings.PyoMapping href "" "pyochain.abc._mappings.PyoMapping"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.collections._sorted._core.SortedCollection href "" "pyochain.collections._sorted._core.SortedCollection"
              click pyochain.abc._sequences.PyoReversible href "" "pyochain.abc._sequences.PyoReversible"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

A `MutableMapping` whose keys are maintained in sorted order.

A `SortedDict` uses an internal `dict` to store items and maintains a [`SortedList`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/_sorted/_list/index.md#pyochain.collections._sorted._list.SortedList> "            SortedList") of keys.

Keys must be hashable and comparable.

The hash and total ordering of keys must not change while they are stored in the `SortedDict`.

A `SortedDict` may only be compared for equality and inequality, with any other `Mapping`.

Optional `iterable` argument provides an initial `Mapping`, or `Iterable` of `(key, value)` pairs, to initialize the `SortedDict`.

If a key is seen more than once, the last value associated with it is stored.

Keyword arguments are added as items with `str` keys.

If a key is given both in `iterable` and as a keyword argument, the keyword argument's value is stored.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections import SortedDict
> import pytest
>
> d = {"a": 1, "b": 2}
>
> assert SortedDict([("a", 1), ("b", 2)]) == d
> assert SortedDict({"a": 1, "b": 2}) == d
> assert SortedDict(a=1, b=2) == d
> assert SortedDict([("a", 0), ("a", 1)], b=2) == d
> assert SortedDict(a=1) != d
> with pytest.raises(TypeError):
>     SortedDict(a=1) < SortedDict(a=1, b=2)
> ```

## `SortedItemsView`

Bases: `BaseSortedView[_K_co, _V_co]`, `PyoItemsView[_K_co, _V_co]`, `PyoSequence[tuple[_K_co, _V_co]]`, `Generic[_K_co, _V_co]`

```

              flowchart TD
              pyochain.collections.SortedItemsView[SortedItemsView]
              pyochain.collections._sorted._views.BaseSortedView[BaseSortedView]
              pyochain.abc._views.PyoItemsView[PyoItemsView]
              pyochain.abc._views.PyoMappingView[PyoMappingView]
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

                              pyochain.collections._sorted._views.BaseSortedView --> pyochain.collections.SortedItemsView
                
                pyochain.abc._views.PyoItemsView --> pyochain.collections.SortedItemsView
                                pyochain.abc._views.PyoMappingView --> pyochain.abc._views.PyoItemsView
                                pyochain.abc._collection.PyoSized --> pyochain.abc._views.PyoMappingView
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                


                pyochain.abc._set.PyoSet --> pyochain.abc._views.PyoItemsView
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
                




                pyochain.abc._sequences.PyoSequence --> pyochain.collections.SortedItemsView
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
                





              click pyochain.collections.SortedItemsView href "" "pyochain.collections.SortedItemsView"
              click pyochain.collections._sorted._views.BaseSortedView href "" "pyochain.collections._sorted._views.BaseSortedView"
              click pyochain.abc._views.PyoItemsView href "" "pyochain.abc._views.PyoItemsView"
              click pyochain.abc._views.PyoMappingView href "" "pyochain.abc._views.PyoMappingView"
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
            
```

A dynamic view of a [`SortedDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/_sorted/_dict/index.md#pyochain.collections._sorted._dict.SortedDict> "            SortedDict")'s items.

When the `SortedDict`'s items change, the `SortedItemsView` reflects those changes.

The `SortedItemsView` implements the `Set` and `Sequence` abstract base classes.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec
> from pyochain.collections import SortedDict
>
> siv = SortedDict(a=1, b=2, c=3).items()
> assert siv[0] == ("a", 1)
> assert siv[-1] == ("c", 3)
> assert siv[:] == Vec(("a", 1), ("b", 2), ("c", 3))
> ```

Methods:

| Name | Description |
| --- | --- |
| `__getitem__` | Return the item at `index` in the `SortedItemsView`. |

### `__getitem__(index: int | slice) -> tuple[_K_co, _V_co] | Vec[tuple[_K_co, _V_co]]`

```
__getitem__(index: int) -> tuple[_K_co, _V_co]
```

```
__getitem__(index: slice) -> Vec[tuple[_K_co, _V_co]]
```

Return the item at `index` in the `SortedItemsView`.

Supports `slice`.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | `int` or `slice` for indexing. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `tuple[_K_co, _V_co] \| Vec[tuple[_K_co, _V_co]]` | The item, or a [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Vec> "            Vec") of items for a `slice`. |

Raises:

| Type | Description |
| --- | --- |
| `IndexError` | If `index` is out of range. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec
> from pyochain.collections import SortedDict
> import pytest
>
> sd = SortedDict(a=1, b=2, c=3)
> siv = sd.items()
> assert siv[0] == ("a", 1)
> assert siv[-1] == ("c", 3)
> assert siv[:] == Vec(("a", 1), ("b", 2), ("c", 3))
> with pytest.raises(IndexError):
>     siv[100]
> ```

## `SortedKeyDict`

Bases: `BaseSortedDict[K, V]`, `KeyedCollection[K, OT]`

```

              flowchart TD
              pyochain.collections.SortedKeyDict[SortedKeyDict]
              pyochain.collections._sorted._dict.BaseSortedDict[BaseSortedDict]
              pyochain.abc._mappings.PyoMutableMapping[PyoMutableMapping]
              pyochain.abc._mappings.PyoMapping[PyoMapping]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.collections._sorted._core.KeyedCollection[KeyedCollection]
              pyochain.collections._sorted._core.SortedCollection[SortedCollection]
              pyochain.abc._sequences.PyoReversible[PyoReversible]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.collections._sorted._dict.BaseSortedDict --> pyochain.collections.SortedKeyDict
                                pyochain.abc._mappings.PyoMutableMapping --> pyochain.collections._sorted._dict.BaseSortedDict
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
                




                pyochain.collections._sorted._core.SortedCollection --> pyochain.collections._sorted._dict.BaseSortedDict
                
                pyochain.abc._sequences.PyoReversible --> pyochain.collections._sorted._dict.BaseSortedDict
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                




                pyochain.collections._sorted._core.KeyedCollection --> pyochain.collections.SortedKeyDict
                                pyochain.collections._sorted._core.SortedCollection --> pyochain.collections._sorted._core.KeyedCollection
                



              click pyochain.collections.SortedKeyDict href "" "pyochain.collections.SortedKeyDict"
              click pyochain.collections._sorted._dict.BaseSortedDict href "" "pyochain.collections._sorted._dict.BaseSortedDict"
              click pyochain.abc._mappings.PyoMutableMapping href "" "pyochain.abc._mappings.PyoMutableMapping"
              click pyochain.abc._mappings.PyoMapping href "" "pyochain.abc._mappings.PyoMapping"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.collections._sorted._core.KeyedCollection href "" "pyochain.collections._sorted._core.KeyedCollection"
              click pyochain.collections._sorted._core.SortedCollection href "" "pyochain.collections._sorted._core.SortedCollection"
              click pyochain.abc._sequences.PyoReversible href "" "pyochain.abc._sequences.PyoReversible"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

A `MutableMapping` whose keys are maintained in sorted order based on a key function.

The `key` argument defines a `Callable` that, like the `key` argument to Python's `sorted` function, extracts a comparison key from each dictionary key.

It must be passed positionally, before all other arguments.

Keys must be hashable, and the results of the key function must be comparable.

Optional `iterable` argument provides an initial `Mapping`, or `Iterable` of `(key, value)` pairs, to initialize the `SortedKeyDict`.

If a key is seen more than once, the last value associated with it is stored.

Keyword arguments are added as items with `str` keys. If a key is given both in `iterable` and as a keyword argument, the keyword argument's value is stored.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections import SortedKeyDict
> from operator import neg
>
> skd = SortedKeyDict(neg, [(1, "a"), (2, "b")])
> assert skd == {1: "a", 2: "b"}
> assert repr(skd) == "SortedKeyDict(<built-in function neg>, {2: 'b', 1: 'a'})"
> assert skd.peekitem(0) == (2, "b")
> ```

## `SortedKeyList`

Bases: `BaseSortedList[T]`, `KeyedCollection[T, OT]`

```

              flowchart TD
              pyochain.collections.SortedKeyList[SortedKeyList]
              pyochain.collections._sorted._list.BaseSortedList[BaseSortedList]
              pyochain.collections._sorted._core.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections._sorted._core.KeyedCollection[KeyedCollection]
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

                              pyochain.collections._sorted._list.BaseSortedList --> pyochain.collections.SortedKeyList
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
                





                pyochain.collections._sorted._core.KeyedCollection --> pyochain.collections.SortedKeyList
                                pyochain.collections._sorted._core.SortedCollection --> pyochain.collections._sorted._core.KeyedCollection
                



              click pyochain.collections.SortedKeyList href "" "pyochain.collections.SortedKeyList"
              click pyochain.collections._sorted._list.BaseSortedList href "" "pyochain.collections._sorted._list.BaseSortedList"
              click pyochain.collections._sorted._core.BaseSortedListSet href "" "pyochain.collections._sorted._core.BaseSortedListSet"
              click pyochain.collections._sorted._core.KeyedCollection href "" "pyochain.collections._sorted._core.KeyedCollection"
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

A `MutableSequence` that maintains its values in sorted order based on a key function.

Values are ordered by the result of the key function applied to each of them.

The `key` argument defines a `Callable` that, like the `key` argument to Python's `sorted` function, extracts a comparison key from each value.

Optional `iterable` argument provides an initial `Iterable` of values to initialize the `SortedKeyList`.

Runtime complexity: `O(n*log(n))`

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections import SortedKeyList
> from operator import neg
>
> skl = SortedKeyList(neg)
> assert repr(skl) == "SortedKeyList(<built-in function neg>, [])"
> skl = SortedKeyList(neg, [3, 1, 2])
> assert repr(skl) == "SortedKeyList(<built-in function neg>, [3, 2, 1])"
> ```

Methods:

| Name | Description |
| --- | --- |
| `__new__` | Create a new `SortedKeyList`. |

### `__new__(key: KeyFunc[T, OT], iterable: Iterable[T] | None = None) -> Self`

Create a new `SortedKeyList`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `KeyFunc[T, OT]` | Function used to extract the comparison key. | *required* |
| `iterable` | `Iterable[T] \| None` | Initial values. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `SortedKeyList`. |

## `SortedKeySet`

Bases: `BaseSortedSet[T]`, `KeyedCollection[T, OT]`

```

              flowchart TD
              pyochain.collections.SortedKeySet[SortedKeySet]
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
              pyochain.collections._sorted._core.KeyedCollection[KeyedCollection]
              pyochain.collections._sorted._core.SortedCollection[SortedCollection]

                              pyochain.collections._sorted._set.BaseSortedSet --> pyochain.collections.SortedKeySet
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
                


                pyochain.collections._sorted._core.KeyedCollection --> pyochain.collections.SortedKeySet
                                pyochain.collections._sorted._core.SortedCollection --> pyochain.collections._sorted._core.KeyedCollection
                



              click pyochain.collections.SortedKeySet href "" "pyochain.collections.SortedKeySet"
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
              click pyochain.collections._sorted._core.KeyedCollection href "" "pyochain.collections._sorted._core.KeyedCollection"
              click pyochain.collections._sorted._core.SortedCollection href "" "pyochain.collections._sorted._core.SortedCollection"
            
```

A `MutableSet` whose values are maintained in sorted order based on a key function.

Methods:

| Name | Description |
| --- | --- |
| `__new__` | Create a new `SortedKeySet`, whose values are ordered by a key function. |

### `__new__(key: SetKeyFunc[T, OT], iterable: Iterable[T] | None = None) -> Self`

Create a new `SortedKeySet`, whose values are ordered by a key function.

The `key` argument defines a `Callable` that, like the `key` argument to Python's `sorted` function, extracts a comparison key from each value.

Optional `iterable` argument provides an initial `Iterable` of values to initialize the `SortedKeySet`.

Runtime complexity: `O(n*log(n))`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `SetKeyFunc[T, OT]` | Function used to extract the comparison key. | *required* |
| `iterable` | `Iterable[T] \| None` | Initial values. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `SortedKeySet`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections import SortedKeySet
> from operator import neg
>
> ss = SortedKeySet(neg, [3, 1, 2, 5, 4])
> assert repr(ss) == "SortedKeySet(<built-in function neg>, [5, 4, 3, 2, 1])"
> ```

## `SortedKeysView`

Bases: `BaseSortedView[_K_co, Any]`, `PyoKeysView[_K_co]`, `PyoSequence[_K_co]`, `Generic[_K_co]`

```

              flowchart TD
              pyochain.collections.SortedKeysView[SortedKeysView]
              pyochain.collections._sorted._views.BaseSortedView[BaseSortedView]
              pyochain.abc._views.PyoKeysView[PyoKeysView]
              pyochain.abc._views.PyoMappingView[PyoMappingView]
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

                              pyochain.collections._sorted._views.BaseSortedView --> pyochain.collections.SortedKeysView
                
                pyochain.abc._views.PyoKeysView --> pyochain.collections.SortedKeysView
                                pyochain.abc._views.PyoMappingView --> pyochain.abc._views.PyoKeysView
                                pyochain.abc._collection.PyoSized --> pyochain.abc._views.PyoMappingView
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                


                pyochain.abc._set.PyoSet --> pyochain.abc._views.PyoKeysView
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
                




                pyochain.abc._sequences.PyoSequence --> pyochain.collections.SortedKeysView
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
                





              click pyochain.collections.SortedKeysView href "" "pyochain.collections.SortedKeysView"
              click pyochain.collections._sorted._views.BaseSortedView href "" "pyochain.collections._sorted._views.BaseSortedView"
              click pyochain.abc._views.PyoKeysView href "" "pyochain.abc._views.PyoKeysView"
              click pyochain.abc._views.PyoMappingView href "" "pyochain.abc._views.PyoMappingView"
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
            
```

A dynamic view of a [`SortedDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/_sorted/_dict/index.md#pyochain.collections._sorted._dict.SortedDict> "            SortedDict")'s keys.

When the `SortedDict`'s keys change, the `SortedKeysView` reflects those changes.

The `SortedKeysView` implements the `Set` and `Sequence` abstract base classes.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec, Set, Seq
> from pyochain.collections import SortedDict
>
> data = Seq("a", "b", "c")
>
> skv = (
>     data
>     .iter()
>     .enumerate()
>     .map_star(lambda i, x: (x, i))
>     .collect(SortedDict)
>     .keys()
> )
> assert skv == Set(data)
> assert skv[0] == "a"
> assert skv[-1] == "c"
> assert skv[:] == Vec(data)
> assert repr(skv) == "SortedKeysView(SortedDict({'a': 0, 'b': 1, 'c': 2}))"
> ```

Methods:

| Name | Description |
| --- | --- |
| `__getitem__` | Return the key at `index` in the `SortedKeysView`. |

### `__getitem__(index: int | slice) -> _K_co | Vec[_K_co]`

```
__getitem__(index: int) -> _K_co
```

```
__getitem__(index: slice) -> Vec[_K_co]
```

Return the key at `index` in the `SortedKeysView`.

Supports `slice`.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | `int` or `slice` for indexing. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `_K_co \| Vec[_K_co]` | The key, or a [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Vec> "            Vec") of keys for a `slice`. |

Raises:

| Type | Description |
| --- | --- |
| `IndexError` | If `index` is out of range. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec
> from pyochain.collections import SortedDict
> import pytest
>
> skv = SortedDict(a=1, b=2, c=3).keys()
> assert skv[0] == "a"
> assert skv[-1] == "c"
> assert skv[:] == Vec("a", "b", "c")
> with pytest.raises(IndexError):
>     skv[100]
> ```

## `SortedList`

Bases: `BaseSortedList[T]`

```

              flowchart TD
              pyochain.collections.SortedList[SortedList]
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

                              pyochain.collections._sorted._list.BaseSortedList --> pyochain.collections.SortedList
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
                







              click pyochain.collections.SortedList href "" "pyochain.collections.SortedList"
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
> from pyochain.collections import SortedList
>
> sl = SortedList()
> assert repr(sl) == "SortedList([])"
> sl = SortedList([3, 1, 2, 5, 4])
> assert repr(sl) == "SortedList([1, 2, 3, 4, 5])"
> ```

## `SortedSet`

Bases: `BaseSortedSet[T]`

```

              flowchart TD
              pyochain.collections.SortedSet[SortedSet]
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

                              pyochain.collections._sorted._set.BaseSortedSet --> pyochain.collections.SortedSet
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
                




              click pyochain.collections.SortedSet href "" "pyochain.collections.SortedSet"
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

A `MutableSet` whose values are maintained in sorted order.

A `SortedSet` uses a `set` for membership tests and set operations, and maintains an internal [`SortedList`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/_sorted/_list/index.md#pyochain.collections._sorted._list.SortedList> "            SortedList") of values.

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
> from pyochain.collections import SortedSet
>
> ss = SortedSet([3, 1, 2, 5, 4])
> assert repr(ss) == "SortedSet([1, 2, 3, 4, 5])"
> assert SortedSet([1, 2]) < SortedSet([1, 2, 3])
> assert SortedSet([1, 2]) == {1, 2}
> assert SortedSet([1, 2]) >= frozenset({1})
> assert SortedSet([1, 2]) != [1, 2]
> ```

## `SortedValuesView`

Bases: `BaseSortedView[Any, _V_co]`, `PyoValuesView[_V_co]`, `PyoSequence[_V_co]`, `Generic[_V_co]`

```

              flowchart TD
              pyochain.collections.SortedValuesView[SortedValuesView]
              pyochain.collections._sorted._views.BaseSortedView[BaseSortedView]
              pyochain.abc._views.PyoValuesView[PyoValuesView]
              pyochain.abc._views.PyoMappingView[PyoMappingView]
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

                              pyochain.collections._sorted._views.BaseSortedView --> pyochain.collections.SortedValuesView
                
                pyochain.abc._views.PyoValuesView --> pyochain.collections.SortedValuesView
                                pyochain.abc._views.PyoMappingView --> pyochain.abc._views.PyoValuesView
                                pyochain.abc._collection.PyoSized --> pyochain.abc._views.PyoMappingView
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                


                pyochain.abc._collection.PyoCollection --> pyochain.abc._views.PyoValuesView
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                



                pyochain.abc._sequences.PyoSequence --> pyochain.collections.SortedValuesView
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
                





              click pyochain.collections.SortedValuesView href "" "pyochain.collections.SortedValuesView"
              click pyochain.collections._sorted._views.BaseSortedView href "" "pyochain.collections._sorted._views.BaseSortedView"
              click pyochain.abc._views.PyoValuesView href "" "pyochain.abc._views.PyoValuesView"
              click pyochain.abc._views.PyoMappingView href "" "pyochain.abc._views.PyoMappingView"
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

A dynamic view of a [`SortedDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/_sorted/_dict/index.md#pyochain.collections._sorted._dict.SortedDict> "            SortedDict")'s values, ordered by their keys.

When the `SortedDict`'s values change, the `SortedValuesView` reflects those changes.

The `SortedValuesView` implements the `Sequence` abstract base class.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec
> from pyochain.collections import SortedDict
>
> svv = SortedDict(a=2, b=1, c=3).values()
> assert svv[0] == 2
> assert svv[-1] == 3
> assert svv[:] == Vec(2, 1, 3)
> ```

Methods:

| Name | Description |
| --- | --- |
| `__getitem__` | Return the value at `index` in the `SortedValuesView`. |

### `__getitem__(index: int | slice) -> _V_co | Vec[_V_co]`

```
__getitem__(index: int) -> _V_co
```

```
__getitem__(index: slice) -> Vec[_V_co]
```

Return the value at `index` in the `SortedValuesView`.

Supports `slice`.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | `int` or `slice` for indexing. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `_V_co \| Vec[_V_co]` | The value, or a [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Vec> "            Vec") of values for a `slice`. |

Raises:

| Type | Description |
| --- | --- |
| `IndexError` | If `index` is out of range. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec
> from pyochain.collections import SortedDict
> import pytest
>
> sd = SortedDict(a=2, b=1, c=3)
> svv = sd.values()
> assert svv[0] == 2
> assert svv[-1] == 3
> assert svv[:] == Vec(2, 1, 3)
> with pytest.raises(IndexError):
>     svv[100]
> ```

## `StableSet`

Bases: `PyoMutableSet[T]`, `ArgsWrapper[T]`

```

              flowchart TD
              pyochain.collections.StableSet[StableSet]
              pyochain.abc._mutable_set.PyoMutableSet[PyoMutableSet]
              pyochain.abc._set.PyoSet[PyoSet]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]
              pyochain.constructors.ArgsWrapper[ArgsWrapper]
              pyochain.constructors.FromArgs[FromArgs]
              pyochain.constructors.FromIter[FromIter]
              pyochain.constructors.Wrapper[Wrapper]

                              pyochain.abc._mutable_set.PyoMutableSet --> pyochain.collections.StableSet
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
                




                pyochain.constructors.ArgsWrapper --> pyochain.collections.StableSet
                                pyochain.constructors.FromArgs --> pyochain.constructors.ArgsWrapper
                                pyochain.constructors.FromIter --> pyochain.constructors.FromArgs
                

                pyochain.constructors.Wrapper --> pyochain.constructors.ArgsWrapper
                



              click pyochain.collections.StableSet href "" "pyochain.collections.StableSet"
              click pyochain.abc._mutable_set.PyoMutableSet href "" "pyochain.abc._mutable_set.PyoMutableSet"
              click pyochain.abc._set.PyoSet href "" "pyochain.abc._set.PyoSet"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
              click pyochain.constructors.ArgsWrapper href "" "pyochain.constructors.ArgsWrapper"
              click pyochain.constructors.FromArgs href "" "pyochain.constructors.FromArgs"
              click pyochain.constructors.FromIter href "" "pyochain.constructors.FromIter"
              click pyochain.constructors.Wrapper href "" "pyochain.constructors.Wrapper"
            
```

A mutable collection of unique elements which remember their insertion order.

Uses a `dict` as the underlying data structure to maintain insertion order while ensuring uniqueness of elements.

Thus, it has the same characteristics of "standard" sets, with lookup and iteration speed the same as a `dict`.

This is very similar to using `Dict::from_keys` with `None` values, but with a specialized interface for set operations.

> [!NOTE]
>
> This is not the same as `sortedcontainers`, i.e it does not maintain the elements in sorted order, but rather in the order they were inserted.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some
> from pyochain.collections import StableSet
>
> s = StableSet("a", "b", "c")
> assert repr(s) == "StableSet('a', 'b', 'c')"
>
> # Mutation preserves insertion order
>
> s.add("d")
> assert s.iter().next() == Some("a")
> assert s.iter().last() == "d"
> assert repr(s) == "StableSet('a', 'b', 'c', 'd')"
>
> s.discard("b")
> assert s.iter().next() == Some("a")
> assert s.iter().skip(1).next() == Some("c")
> assert s.iter().last() == "d"
> assert repr(s) == "StableSet('a', 'c', 'd')"
> ```

Methods:

| Name | Description |
| --- | --- |
| `__new__` | Create a new `StableSet` instance. |
| `copy` | Return a shallow copy of the `StableSet`. |

### `__new__(data: Iterable[T] | T = (), /, *elements: T) -> Self`

Create a new `StableSet` instance.

If data is - not provided, or an empty `Iterable`, an empty `StableSet` is created. - a non-empty `Iterable`, the elements of the iterable are added to the set. - a single non-iterable element, it creates a `StableSet` with that element.

Additional elements can be provided as positional arguments.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `data` | `Iterable[T] \| T` | initial data to populate the `StableSet`. Defaults to `()`. | `()` |
| `*elements` | `T` | Additional elements to add to the set. | `()` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `StableSet` instance. |

Examples:

```
from pyochain.collections import StableSet

data = ("a", "b", "c")
# Creates an empty `StableSet`
assert StableSet() == StableSet(()) == StableSet([]) == frozenset()
# Create a `StableSet` from an iterable
assert StableSet(data) == StableSet(list(data)) == frozenset(data)
# Create a `StableSet` from a single non-iterable element
assert StableSet(1) == StableSet([1]) == frozenset([1])
# Create a `StableSet` from multiple elements
assert StableSet("a", "b", "c") == StableSet(*data) == frozenset(data)
```

### `copy() -> StableSet[T]`

Return a shallow copy of the `StableSet`.

Returns:

| Type | Description |
| --- | --- |
| `StableSet[T]` | A new `StableSet` instance that is a shallow copy of the original. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections import StableSet
>
> s = StableSet("a", "b", "c")
> s_copy = s.copy()
> assert s_copy == StableSet("a", "b", "c")
> ```
