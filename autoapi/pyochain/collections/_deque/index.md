# `pyochain.collections._deque`

Classes:

| Name | Description |
| --- | --- |
| `Deque` | Deques are a generalization of stacks and queues (the name is pronounced “deck” and is short for “double-ended queue”). |

## `Deque[T]`

Bases: `PyoMutableSequence[T]`, `ArgsWrapper[object, deque[object], Deque[object]]`

```

              flowchart TD
              pyochain.collections._deque.Deque[Deque]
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

                              pyochain.abc._sequences.PyoMutableSequence --> pyochain.collections._deque.Deque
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
                




                pyochain.constructors.ArgsWrapper --> pyochain.collections._deque.Deque
                                pyochain.constructors.FromArgs --> pyochain.constructors.ArgsWrapper
                                pyochain.constructors.FromIter --> pyochain.constructors.FromArgs
                

                pyochain.constructors.Wrapper --> pyochain.constructors.ArgsWrapper
                



              click pyochain.collections._deque.Deque href "" "pyochain.collections._deque.Deque"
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
