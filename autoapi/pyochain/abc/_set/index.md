# `pyochain.abc._set`

Classes:

| Name | Description |
| --- | --- |
| `PyoSet` | Extends [`PyoCollection[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoCollection> "            PyoCollection") and `collections.abc.Set[T]`. |

## `PyoSet`

Bases: `PyoCollection[T]`, `Set[T]`, `ABC`

```

              flowchart TD
              pyochain.abc._set.PyoSet[PyoSet]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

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
                




              click pyochain.abc._set.PyoSet href "" "pyochain.abc._set.PyoSet"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

Extends [`PyoCollection[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoCollection> "            PyoCollection") and `collections.abc.Set[T]`.

Is the shared ABC for concrete set-like collections: [`Set`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Set> "            Set") and [`SetMut`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.SetMut> "            SetMut").

Any concrete subclass must implement the required `Set` dunder methods:

- `__contains__`
- `__iter__`
- `__len__`

The following informations comes directly from the official Python documentation regarding Set ABCs, and also applies for `PyoSet` and its subclasses:

> Since some set operations create new sets, the default mixin methods need a way to create new instances from an iterable.
>
> The class constructor is assumed to have a signature in the form ClassName(iterable).
>
> That assumption is factored-out to an internal classmethod called \_from\_iterable() which calls cls(iterable) to produce a new set.
>
> If the Set mixin is being used in a class with a different constructor signature,
>
> you will need to override \_from\_iterable() with a classmethod or regular method that can construct new instances from an iterable argument.

**See Also**

The official Python documentation for more details:

https://docs.python.org/3/library/collections.abc.html\#examples-and-recipes

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.abc import PyoSet
> from collections.abc import Iterator
> from pyochain import Vec
>
> class MySet(PyoSet[int]):
>     def __init__(self, data: set[int]):
>         self._data = data
>
>     def __contains__(self, item: int) -> bool:
>         return item in self._data
>
>     def __iter__(self) -> Iterator[int]:
>         return iter(self._data)
>
>     def __len__(self) -> int:
>         return len(self._data)
>
> my_set = MySet({10, 20, 30})
> assert my_set.is_subset({10, 20, 30, 40})
> assert my_set.is_superset({10})
> x = my_set.iter().sort()
> assert x == Vec(10, 20, 30)
> ```

Methods:

| Name | Description |
| --- | --- |
| `__le__` | Return self\<=value. |
| `__lt__` | Return self\<value. |
| `__gt__` | Return self\>value. |
| `__ge__` | Return self\>=value. |
| `__eq__` | Return self==value. |
| `is_subset` | Test whether all elements of this set are in `other` (including equality). |
| `is_subset_strict` | Test whether all elements of this set are in `other`, excluding equality. |
| `eq` | Test whether this set contains exactly the same elements as `other`. |
| `is_superset` | Test whether all elements of `other` are in this set (including equality). |
| `is_superset_strict` | Test whether all elements of `other` are in this set, excluding equality. |
| `is_disjoint` | Test whether this set and `other` have no elements in common. |
| `intersection` | Create a new set containing only elements present in both sets. |
| `union` | Create a new set containing all unique elements from both sets. |
| `difference` | Create a new set with elements in this set but not in `other`. |
| `symmetric_difference` | Create a new set with elements in either set but not in both. |

### `__le__(other: AbstractSet[Any]) -> bool`

Return self\<=value.

### `__lt__(other: AbstractSet[Any]) -> bool`

Return self\<value.

### `__gt__(other: AbstractSet[Any]) -> bool`

Return self\>value.

### `__ge__(other: AbstractSet[Any]) -> bool`

Return self\>=value.

### `__eq__(other: object) -> bool`

Return self==value.

### `is_subset(other: AbstractSet[Any]) -> bool`

Test whether all elements of this set are in `other` (including equality).

Returns `True` if every element in this set is also present in `other`.

This includes the case where both sets are identical.

Use [`is_subset_strict()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_set/index.md#pyochain.abc._set.PyoSet.is_subset_strict> "            is_subset_strict(other: AbstractSet[Any]) -> bool") to exclude the equality case.

This is equivalent to the `self <= other` operator.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Set[Any]` | The set to check containment against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if all elements are contained, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set
>
> assert Set(1, 2).is_subset({1, 2, 3})  # All elements present
>
> assert Set(1, 2).is_subset({1, 2})  # Also True: they're equal
> assert not Set(1, 4).is_subset({1, 2, 3})  # 4 is not in the other set
> ```

### `is_subset_strict(other: AbstractSet[Any]) -> bool`

Test whether all elements of this set are in `other`, excluding equality.

Returns `True` if every element in this set is also present in `other`, AND `other` contains at least one element not in this set.

This is a proper (or strict) subset relation.

Use [`is_subset()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_set/index.md#pyochain.abc._set.PyoSet.is_subset> "            is_subset(other: AbstractSet[Any]) -> bool") if you want to accept equal sets as well.

This is equivalent to the `self < other` operator.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Set[Any]` | The set to check strict containment against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if this is a strict subset, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set
>
> assert Set(1, 2).is_subset_strict({1, 2, 3})  # Proper subset
> assert not Set(1, 2).is_subset_strict({1, 2})  # Equal, not proper
> assert not Set(1, 4).is_subset_strict({1, 2, 3})  # 4 not contained
> ```

### `eq(other: object) -> bool`

Test whether this set contains exactly the same elements as `other`.

Sets are equal if they have the same number of elements and every element in one is present in the other.

This is equivalent to the `self == other` operator.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | The set to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if both sets contain identical elements, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set
>
> assert Set(1, 2).eq({2, 1})  # Same elements, different order
> assert not Set(1, 2).eq({1, 2, 3})  # Different number of elements
> assert Set(1, 2).eq({1, 2})  # Identical
> ```

### `is_superset(other: AbstractSet[Any]) -> bool`

Test whether all elements of `other` are in this set (including equality).

Returns `True` if this set contains every element from `other`.

This is the inverse of [`PyoSet::is_subset`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_set/index.md#pyochain.abc._set.PyoSet.is_subset> "            is_subset(other: AbstractSet[Any]) -> bool") -\>

```
- if A is a subset of B, then B is a superset of A.
```

Use [`PyoSet::is_superset_strict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_set/index.md#pyochain.abc._set.PyoSet.is_superset_strict> "            is_superset_strict(other: AbstractSet[Any]) -> bool") to exclude equality.

This is equivalent to the `self >= other` operator.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Set[Any]` | The set to check containment for. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if all elements from `other` are present, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set
>
> assert Set(1, 2, 3).is_superset({1, 2})  # Contains all
> assert Set(1, 2).is_superset({1, 2})  # Also True: they're equal
> assert not Set(1, 2).is_superset({1, 2, 3})  # Missing element 3
> ```

### `is_superset_strict(other: AbstractSet[Any]) -> bool`

Test whether all elements of `other` are in this set, excluding equality.

Returns `True` if this set contains every element from `other`, AND this set has at least one element not in `other`.

This is a proper (or strict) superset relation.

Use [`PyoSet::is_superset`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_set/index.md#pyochain.abc._set.PyoSet.is_superset> "            is_superset(other: AbstractSet[Any]) -> bool") if you want to accept equal sets as well.

This is equivalent to the `self > other` operator.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Set[Any]` | The set to check strict containment for. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if this is a strict superset, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set
>
> assert Set(1, 2, 3).is_superset_strict({1, 2})  # Proper superset
> assert not Set(1, 2).is_superset_strict({1, 2})  # Equal, not proper
> assert not Set(1, 2).is_superset_strict({1, 2, 3})  # Missing element 3
> ```

### `is_disjoint(other: Iterable[Any]) -> bool`

Test whether this set and `other` have no elements in common.

Returns `True` if the intersection of the two sets is empty.

This is the opposite of having any overlap.

This operation is commutative: `A.is_disjoint(B) == B.is_disjoint(A)`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[Any]` | The set to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if no common elements exist, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set
>
> assert Set(1, 2).is_disjoint((3, 4))  # No overlap
> assert not Set(1, 2).is_disjoint((2, 3))  # Share element 2
> assert not Set(1, 2).is_disjoint((1, 2))  # Identical sets
> ```

### `intersection(other: Iterable[Any]) -> PyoSet[T]`

Create a new set containing only elements present in both sets.

If the sets have no common elements, the result is empty.

This operation is commutative: `A.intersection(B) == B.intersection(A)`.

This is equivalent to the `self & other` operator.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[Any]` | The iterable to intersect with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoSet[T]` | A new set containing shared elements only. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set, Dict, Vec
>
> from_set = Set(1, 2)
> assert from_set.intersection({2, 3}) == Set(2)
> assert from_set.intersection({3, 4}) == Set()
> dct = Dict(a=1, b=2, c=3)
> from_keys = dct.keys().intersection({"b", "c", "d"}).iter().sort()
> assert from_keys == Vec("b", "c")
> from_items = (
>     dct.items().intersection({("b", 2), ("c", 3), ("d", 4)}).iter().sort()
> )
> assert from_items == Vec(("b", 2), ("c", 3))
> ```

### `union[S](other: Iterable[S]) -> PyoSet[T | S]`

Create a new set containing all unique elements from both sets.

This operation is commutative: `A.union(B) == B.union(A)`.

This is equivalent to the `self | other` operator.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[S]` | The iterable to combine with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoSet[T \| S]` | A new set containing all elements from **self** and **other**. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set, Dict, Vec
>
> x = Set(1, 2).union({2, 3}).union({4}).iter().sort()
> assert x == Vec(1, 2, 3, 4)
> dct = Dict(a=1, b=2, c=3)
> from_keys = dct.keys().union({"b", "c", "d"}).iter().sort()
> assert from_keys == Vec("a", "b", "c", "d")
> from_items = dct.items().union({("b", 2), ("c", 3), ("d", 4)}).iter().sort()
> assert from_items == Vec(("a", 1), ("b", 2), ("c", 3), ("d", 4))
> ```

### `difference(other: Iterable[Any]) -> PyoSet[T]`

Create a new set with elements in this set but not in `other`.

The result contains every element that is in this set EXCEPT those that are also present in `other`.

This is equivalent to the `self - other` operator.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[Any]` | The iterable whose elements should be excluded. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoSet[T]` | A new set containing elements unique to this set. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set, Dict, Vec
>
> x = Set(1, 2).difference({2, 3})
> assert x == Set(1)
> y = Set(1, 2).difference({3, 4}).iter().sort()
> assert y == Vec(1, 2)
> dct = Dict(a=1, b=2, c=3)
> from_keys = dct.keys().difference({"b", "c", "d"}).iter().sort()
> assert from_keys == Vec(["a"])
> from_items = (
>     dct.items().difference({("b", 2), ("c", 3), ("d", 4)}).iter().sort()
> )
> assert from_items == Vec([("a", 1)])
> ```

### `symmetric_difference[S](other: Iterable[S]) -> PyoSet[T | S]`

Create a new set with elements in either set but not in both.

The result contains elements that are in this set XOR `other`—i.e., elements present in one set but not in both.

This is the opposite of [`PyoSet::intersection`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_set/index.md#pyochain.abc._set.PyoSet.intersection> "            intersection(other: Iterable[Any]) -> PyoSet[T]").

This operation is commutative: `A.symmetric_difference(B) == B.symmetric_difference(A)`.

This is equivalent to the `self ^ other` operator.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[S]` | The iterable to compute symmetric difference with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoSet[T \| S]` | A new set containing elements unique to each set. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set, Dict, Vec
>
> x = Set(1, 2).symmetric_difference({2, 3}).iter().sort()
> assert x == Vec(1, 3)
> y = Set(1, 2, 3).symmetric_difference({3, 4, 5}).iter().sort()
> assert y == Vec(1, 2, 4, 5)
> dct = Dict(a=1, b=2, c=3)
> from_keys = dct.keys().symmetric_difference({"b", "c", "d"}).iter().sort()
> assert from_keys == Vec("a", "d")
> from_items = (
>     dct
>     .items()
>     .symmetric_difference({("b", 2), ("c", 3), ("d", 4)})
>     .iter()
>     .sort()
> )
> assert from_items == Vec(("a", 1), ("d", 4))
> ```
