# `pyochain.collections._stableset`

Classes:

| Name | Description |
| --- | --- |
| `StableSet` | A mutable collection of unique elements which remember their insertion order. |

## `StableSet[T]`

Bases: `PyoMutableSet[T]`, `ArgsWrapper[object, dict[object, object], StableSet[object]]`

```

              flowchart TD
              pyochain.collections._stableset.StableSet[StableSet]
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

                              pyochain.abc._mutable_set.PyoMutableSet --> pyochain.collections._stableset.StableSet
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
                




                pyochain.constructors.ArgsWrapper --> pyochain.collections._stableset.StableSet
                                pyochain.constructors.FromArgs --> pyochain.constructors.ArgsWrapper
                                pyochain.constructors.FromIter --> pyochain.constructors.FromArgs
                

                pyochain.constructors.Wrapper --> pyochain.constructors.ArgsWrapper
                



              click pyochain.collections._stableset.StableSet href "" "pyochain.collections._stableset.StableSet"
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
