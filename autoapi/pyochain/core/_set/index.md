# `pyochain.core._set`

Classes:

| Name | Description |
| --- | --- |
| `Set` | `Set` represents an in-memory **unordered** collection of **unique** elements. |
| `SetMut` | A mutable, unordered collection of unique elements. |

## `Set`

Bases: `PyoSet[T]`, `ArgsWrapper[T]`

```

              flowchart TD
              pyochain.core._set.Set[Set]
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

                              pyochain.abc._set.PyoSet --> pyochain.core._set.Set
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
                



                pyochain.constructors.ArgsWrapper --> pyochain.core._set.Set
                                pyochain.constructors.FromArgs --> pyochain.constructors.ArgsWrapper
                                pyochain.constructors.FromIter --> pyochain.constructors.FromArgs
                

                pyochain.constructors.Wrapper --> pyochain.constructors.ArgsWrapper
                



              click pyochain.core._set.Set href "" "pyochain.core._set.Set"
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

`Set` represents an in-memory **unordered** collection of **unique** elements.

Implements the `collections::abc::Collection` Protocol, so it can be used as a standard immutable collection.

The underlying data structure is a `frozenset`.

> [!TIP]
>
> `Set(frozenset)` is a no-copy operation since Python optimizes this under the hood.

Methods:

| Name | Description |
| --- | --- |
| `__new__` | Create a new `Set` instance. |
| `__and__` | Return self&value. |
| `__or__` | Return self\|value. |
| `__sub__` | Return self-value. |
| `__xor__` | Return self^value. |
| `__le__` | Return self\<=value. |
| `__lt__` | Return self\<value. |
| `__ge__` | Return self\>=value. |
| `__gt__` | Return self\>value. |
| `isdisjoint` | Return True if two sets have a null intersection. |

### `__new__(data: Iterable[T] | T = (), /, *more: T) -> Self`

```
__new__(data: Iterable[T]) -> Self
```

```
__new__(data: T, /, *more: T) -> Self
```

```
__new__() -> Self
```

Create a new `Set` instance.

If not arguments are provided, an empty `Set` is created.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `data` | `Iterable[T] \| T` | Initial elements to populate the set with. Defaults to `()`. | `()` |
| `*more` | `T` | Additional elements to add to the set. | `()` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `Set` instance. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set, Iter, Range
>
> data = (0, 1, 2, 3)
>
> # Create a `Set` from an iterable
> assert Set(data) == Set(Range(0, 4)) == frozenset(data)
>
> # Create a `Set` from a single, non-iterable element
> assert Set(1) == Set((1,)) == Set([1]) == frozenset([1])
>
> # Create a `Set` from multiple elements
> assert Set(0, 1, 2, 3) == Set(data)
>
> # Create an empty `Set`
> assert Set() == Set([]) == Set(()) == frozenset()
> assert repr(Set()) == "Set()"
>
> # If you already have a `frozenset`, you can use it directly without copying:
> fs = frozenset(data)
> s2 = Set(fs)
> assert s2 == Set(data)
> find_one: Callable[[object], bool] = lambda x: x == 0
> a = s2.iter().find(find_one).unwrap()
> b = Iter(fs).find(find_one).unwrap()
> assert a is b
> ```

### `__and__(value: Iterable[object]) -> Self`

Return self&value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Iterable[object]` | The iterable to perform the intersection with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new instance of the same class containing the intersection of the two sets. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set
>
> s1 = Set(1, 2, 3)
> s2 = Set(2, 3, 4)
> s3 = s1 & s2
> assert s3 == Set(2, 3)
> ```

### `__or__[S](value: Iterable[S]) -> Set[T | S]`

Return self|value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Iterable[S]` | The iterable to perform the union with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Set[T \| S]` | A new `Set` instance containing the union of the two sets. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set
>
> s1 = Set(1, 2, 3)
> s2 = Set(3, 4, 5)
> s3 = s1 | s2
> assert s3 == Set(1, 2, 3, 4, 5)
> ```

### `__sub__(value: Iterable[object]) -> Self`

Return self-value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Iterable[object]` | The iterable to perform the difference with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new instance of the same class containing the difference of the two sets. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set
>
> s1 = Set(1, 2, 3)
> s2 = Set(2, 3, 4)
> s3 = s1 - s2
> assert s3 == Set(1)
> ```

### `__xor__[S](value: Iterable[S]) -> Set[T | S]`

Return self^value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Iterable[S]` | The iterable to perform the symmetric difference with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Set[T \| S]` | A new `Set` instance containing the symmetric difference of the two sets. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set
>
> s1 = Set(1, 2, 3)
> s2 = Set(2, 3, 4)
> s3 = s1 ^ s2
> assert s3 == Set(1, 4)
> ```

### `__le__(value: AbstractSet[object]) -> bool`

Return self\<=value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Set[object]` | The set to compare against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if self is a subset of value, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set
>
> s1 = Set(1, 2)
> s2 = Set(1, 2, 3)
> assert s1 <= s2
> assert not s2 <= s1
> ```

### `__lt__(value: AbstractSet[object]) -> bool`

Return self\<value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Set[object]` | The set to compare against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if self is a proper subset of value, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set
>
> s1 = Set(1, 2)
> s2 = Set(1, 2, 3)
> assert s1 < s2
> assert not s2 < s1
> ```

### `__ge__(value: AbstractSet[object]) -> bool`

Return self\>=value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Set[object]` | The set to compare against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if self is a superset of value, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set
>
> s1 = Set(1, 2, 3)
> s2 = Set(1, 2)
> assert s1 >= s2
> assert not s2 >= s1
> ```

### `__gt__(value: AbstractSet[object]) -> bool`

Return self\>value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Set[object]` | The set to compare against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if self is a proper superset of value, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set
>
> s1 = Set(1, 2, 3)
> s2 = Set(1, 2)
> assert s1 > s2
> assert not s2 > s1
> ```

### `isdisjoint(s: Iterable[object]) -> bool`

Return True if two sets have a null intersection.

## `SetMut`

Bases: `PyoMutableSet[T]`, `ArgsWrapper[T]`

```

              flowchart TD
              pyochain.core._set.SetMut[SetMut]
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

                              pyochain.abc._mutable_set.PyoMutableSet --> pyochain.core._set.SetMut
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
                




                pyochain.constructors.ArgsWrapper --> pyochain.core._set.SetMut
                                pyochain.constructors.FromArgs --> pyochain.constructors.ArgsWrapper
                                pyochain.constructors.FromIter --> pyochain.constructors.FromArgs
                

                pyochain.constructors.Wrapper --> pyochain.constructors.ArgsWrapper
                



              click pyochain.core._set.SetMut href "" "pyochain.core._set.SetMut"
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

A mutable, unordered collection of unique elements.

Unlike [`Set`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_set/index.md#pyochain.core._set.Set> "            Set") which is immutable, `SetMut` allows in-place modification of elements.

Implement the `collections::abc::MutableSet` interface, so elements can be modified in place, and passed to any function/object expecting a standard mutable `set`.

Underlying data structure is a `set`.

Methods:

| Name | Description |
| --- | --- |
| `__new__` | Create a new `SetMut` instance. |
| `__and__` | Return self&value. |
| `__iand__` | Return self&=value. |
| `__or__` | Return self\|value. |
| `__ior__` | Return self\|=value. |
| `__sub__` | Return self-value. |
| `__isub__` | Return self-=value. |
| `__xor__` | Return self^value. |
| `__ixor__` | Return self^=value. |
| `__le__` | Return self\<=value. |
| `__lt__` | Return self\<value. |
| `__ge__` | Return self\>=value. |
| `__gt__` | Return self\>value. |
| `add` | Add an element to **self**. |
| `copy` | Create a shallow copy of the underlying `set`. |
| `discard` | Remove an element from **self** if it is a member. |
| `intersection_update` | Update the set, keeping only elements found in it and `s`. |
| `isdisjoint` | Return True if two sets have a null intersection. |
| `remove` | Remove an element from a set; it must be a member. |
| `symmetric_difference_update` | Update the set, keeping only elements found in either set, but not in both. |
| `update` | Update the set, adding elements from `s`. |
| `difference_update` | Update the set, removing elements found in `s`. |

### `__new__(data: Iterable[T] | T = (), /, *more: T) -> Self`

```
__new__(data: Iterable[T]) -> Self
```

```
__new__(data: T, /, *more: T) -> Self
```

```
__new__() -> Self
```

Create a new `SetMut` instance.

If no arguments are provided, an empty `SetMut` is created.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `data` | `Iterable[T] \| T` | Initial elements to populate the set with. Defaults to `()`. | `()` |
| `*more` | `T` | Additional elements to add to the set. | `()` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `SetMut` instance. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import SetMut
>
> data = (0, 1, 2, 3)
>
> # Create a `SetMut` from an iterable
> assert SetMut(data) == SetMut(range(0, 4)) == set(data)
>
> # Create a `SetMut` from a single, non-iterable element
> assert SetMut(1) == SetMut((1,)) == SetMut([1]) == set([1])
>
> # Create a `SetMut` from multiple elements
> assert SetMut(0, 1, 2, 3) == SetMut(data)
>
> # Create an empty `SetMut`
> assert SetMut() == SetMut([]) == SetMut(()) == set()
> assert repr(SetMut()) == "SetMut()"
> ```

### `__and__(value: Iterable[object]) -> SetMut[T]`

Return self&value.

### `__iand__(value: Iterable[object]) -> SetMut[T]`

Return self&=value.

### `__or__[S](value: Iterable[S]) -> SetMut[T | S]`

Return self|value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Iterable[S]` | The iterable to perform the union with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `SetMut[T \| S]` | A new `SetMut` instance containing the union of the two sets. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import SetMut
>
> s1 = SetMut(1, 2, 3)
> s2 = SetMut(3, 4, 5)
> s3 = s1 | s2
> assert s3 == SetMut(1, 2, 3, 4, 5)
> ```

### `__ior__(value: Iterable[T]) -> SetMut[T]`

Return self|=value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Iterable[T]` | The iterable to perform the union with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `SetMut[T]` | The current instance after performing the union operation. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import SetMut
>
> s1 = SetMut(1, 2, 3)
> s2 = SetMut(3, 4, 5)
> s1 |= s2
> assert s1 == SetMut(1, 2, 3, 4, 5)
> ```

### `__sub__(value: Iterable[object]) -> SetMut[T]`

Return self-value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Iterable[object]` | The iterable to subtract. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `SetMut[T]` | A new `SetMut` instance containing the result of the subtraction. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import SetMut
>
> s1 = SetMut(1, 2, 3)
> s2 = SetMut(2, 3, 4)
> s3 = s1 - s2
> assert s3 == SetMut(1)
> ```

### `__isub__(value: Iterable[object]) -> SetMut[T]`

Return self-=value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Iterable[object]` | The iterable to subtract. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `SetMut[T]` | The current instance after performing the subtraction operation. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import SetMut
>
> s1 = SetMut(1, 2, 3)
> s2 = SetMut(2, 3, 4)
> s1 -= s2
> assert s1 == SetMut(1)
> ```

### `__xor__[S](value: Iterable[S]) -> SetMut[T | S]`

Return self^value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Iterable[S]` | The iterable to perform the symmetric difference with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `SetMut[T \| S]` | A new `SetMut` instance containing the result of the symmetric difference. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import SetMut
>
> s1 = SetMut(1, 2, 3)
> s2 = SetMut(3, 4, 5)
> s3 = s1 ^ s2
> assert s3 == SetMut(1, 2, 4, 5)
> ```

### `__ixor__(value: Iterable[T]) -> SetMut[T]`

Return self^=value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Iterable[T]` | The iterable to perform the symmetric difference with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `SetMut[T]` | The current instance after performing the symmetric difference operation. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import SetMut
>
> s1 = SetMut(1, 2, 3)
> s2 = SetMut(3, 4, 5)
> s1 ^= s2
> assert s1 == SetMut(1, 2, 4, 5)
> ```

### `__le__(value: AbstractSet[object]) -> bool`

Return self\<=value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Set[object]` | The set to compare against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if self is a subset of value, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import SetMut
>
> s1 = SetMut(1, 2)
> s2 = SetMut(1, 2, 3)
> assert s1 <= s2
> assert not s2 <= s1
> ```

### `__lt__(value: AbstractSet[object]) -> bool`

Return self\<value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Set[object]` | The set to compare against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if self is a proper subset of value, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import SetMut
>
> s1 = SetMut(1, 2)
> s2 = SetMut(1, 2, 3)
> assert s1 < s2
> assert not s2 < s1
> ```

### `__ge__(value: AbstractSet[object]) -> bool`

Return self\>=value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Set[object]` | The set to compare against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if self is a superset of value, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import SetMut
>
> s1 = SetMut(1, 2, 3)
> s2 = SetMut(1, 2)
> assert s1 >= s2
> assert not s2 >= s1
> ```

### `__gt__(value: AbstractSet[object]) -> bool`

Return self\>value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Set[object]` | The set to compare against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if self is a proper superset of value, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import SetMut
>
> s1 = SetMut(1, 2, 3)
> s2 = SetMut(1, 2)
> assert s1 > s2
> assert not s2 > s1
> ```

### `add(value: T) -> None`

Add an element to **self**.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | The element to add. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import SetMut, Vec
>
> s = SetMut("a", "b")
> s.add("c")
> assert s.iter().sort() == Vec("a", "b", "c")
> ```

### `copy() -> Self`

Create a shallow copy of the underlying `set`.

Returns:

| Type | Description |
| --- | --- |
| `Self` | A shallow copy of the underlying `set`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import SetMut
>
> s = SetMut("a", "b")
> s_copy = s.copy()
> s_copy.add("c")
> assert not "c" in s
> assert "c" in s_copy
> ```

### `discard(value: T) -> None`

Remove an element from **self** if it is a member.

Unlike [`SetMut::remove`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_set/index.md#pyochain.core._set.SetMut.remove> "            remove(element: T) -> None"), this method does not raise an exception when an element is missing from the set.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | The element to remove. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import SetMut, Vec
>
> s = SetMut("a", "b", "c")
> s.discard("b")
> assert s.iter().sort() == Vec("a", "c")
> ```

### `intersection_update(s: Iterable[object]) -> None`

Update the set, keeping only elements found in it and `s`.

### `isdisjoint(s: Iterable[object]) -> bool`

Return True if two sets have a null intersection.

### `remove(element: T) -> None`

Remove an element from a set; it must be a member.

If the element is not a member, raise a KeyError.

### `symmetric_difference_update(s: Iterable[T]) -> None`

Update the set, keeping only elements found in either set, but not in both.

### `update(s: Iterable[T]) -> None`

Update the set, adding elements from `s`.

### `difference_update(s: Iterable[object]) -> None`

Update the set, removing elements found in `s`.
