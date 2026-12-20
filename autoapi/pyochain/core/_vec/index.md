# `pyochain.core._vec`

Classes:

| Name | Description |
| --- | --- |
| `Vec` | Represent a mutable sequence of elements. |

## `Vec`

Bases: `PyoMutableSequence[T]`, `ArgsWrapper[T]`

```

              flowchart TD
              pyochain.core._vec.Vec[Vec]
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

                              pyochain.abc._sequences.PyoMutableSequence --> pyochain.core._vec.Vec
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
                




                pyochain.constructors.ArgsWrapper --> pyochain.core._vec.Vec
                                pyochain.constructors.FromArgs --> pyochain.constructors.ArgsWrapper
                                pyochain.constructors.FromIter --> pyochain.constructors.FromArgs
                

                pyochain.constructors.Wrapper --> pyochain.constructors.ArgsWrapper
                



              click pyochain.core._vec.Vec href "" "pyochain.core._vec.Vec"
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

Represent a mutable sequence of elements.

Implement `collections::abc::MutableSequence`, and pyochain's [`PyoMutableSequence`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoMutableSequence> "            PyoMutableSequence") ABC.

Unlike [`Seq`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_seq/index.md#pyochain.core._seq.Seq> "            Seq") which is immutable, `Vec` allows in-place modification of elements.

As such, `Vec` is more suitable when you need to build up a collection incrementally, or when you need to perform many modifications on the collection.

On the other hand, [`Seq`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_seq/index.md#pyochain.core._seq.Seq> "            Seq") is more memory efficient when you have a fixed collection that doesn't require modification.

This is due to the fact that CPython don't have to allocate extra space to account for potential future modifications.

It uses a `list` as the underlying data structure, so it has the same performance characteristics regarding indexing, slicing, and iteration.

Methods:

| Name | Description |
| --- | --- |
| `__new__` | Create a new `Vec` instance. |
| `copy` | Return a shallow copy of the `Vec`. |
| `repeat` | Repeat the elements of the `Vec` **n** times and return a new `Vec`. |
| `repeat_mut` | Repeat the elements of the `Vec` in place. |
| `insert` | Inserts an element at position index within the vector, shifting all elements after it to the right. |
| `sort` | Sort the elements of the `Vec` in place. |
| `sort_by` | Sort the elements of the `Vec` in place with a key function. |
| `concat` | Concatenate another `Vec` or `list` to **self** and return a new `Vec`. |
| `concat_mut` | Concatenate another `Vec` or `list` to **self** in place. |

### `__new__(data: Iterable[T] | T = (), /, *more: T) -> Self`

```
__new__() -> Self
```

```
__new__(data: Iterable[T]) -> Self
```

```
__new__(data: T, /, *more: T) -> Self
```

Create a new `Vec` instance.

If not arguments are provided, an empty `Vec` is created.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `data` | `Iterable[T] \| T` | The data to initialize the `Vec` with. Defaults to `()`. | `()` |
| `*more` | `T` | Additional elements to include in the `Vec`. | `()` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `Vec` instance. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec
>
> py_list = [1, 2, 3]
>
> # Create a Vec from an iterable
> assert Vec(iter(py_list)) == Vec(py_list)
> # Create a Vec from individual elements
> assert Vec(1, 2, 3) == py_list
> # Create an empty Vec
> assert Vec() == Vec([]) == Vec(()) == []
> # Creating a Vec from a list will copy the underlying data
> vec = Vec(py_list)
> vec[0] = 10
> assert py_list == [1, 2, 3]
> ```

### `copy() -> Self`

Return a shallow copy of the `Vec`.

This is equivalent to `list_1.copy()` for standard lists.

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `Vec` instance with the same elements. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec
>
> v1 = Vec(1, 2, 3)
> v2 = v1.copy()
> assert v2 == Vec(1, 2, 3)
> assert v1 is not v2
> ```

### `repeat(n: int) -> Vec[T]`

Repeat the elements of the `Vec` **n** times and return a new `Vec`.

This is equivalent to `list_1 * n` for standard lists.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `n` | `int` | The number of times to repeat the elements. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Vec[T]` | The new `Vec` after repetition. |

**See Also**

[`Vec::repeat_mut`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_vec/index.md#pyochain.core._vec.Vec.repeat_mut> "            repeat_mut(n: int) -> Self") which modifies the `Vec` in place.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec
>
> v = Vec(1, 2, 3).repeat(2)
> assert v == Vec(1, 2, 3, 1, 2, 3)
> ```

### `repeat_mut(n: int) -> Self`

Repeat the elements of the `Vec` in place.

This is equivalent to `list_1 *= n` for standard lists.

> [!WARNING]
>
> This method modifies the `Vec` in place and returns the same instance for chaining.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `n` | `int` | The number of times to repeat the elements. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | The modified `Vec` after repetition (self). |

**See Also**

[`Vec::repeat`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_vec/index.md#pyochain.core._vec.Vec.repeat> "            repeat(n: int) -> Vec[T]") which returns a new `Vec` (copy).

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec
>
> vec = Vec(1, 2, 3).repeat_mut(2)
> assert vec == Vec(1, 2, 3, 1, 2, 3)
> ```

### `insert(index: int, value: T) -> None`

Inserts an element at position index within the vector, shifting all elements after it to the right.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int` | Position where to insert the element. | *required* |
| `value` | `T` | The element to insert. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec
>
> vec = Vec("a", "b", "c")
> vec.insert(1, "d")
> assert vec == Vec("a", "d", "b", "c")
> vec.insert(4, "e")
> assert vec == Vec("a", "d", "b", "c", "e")
> ```

### `sort[U: SupportsRichComparison](*, reverse: bool = False) -> Vec[U]`

Sort the elements of the `Vec` in place.

> [!WARNING]
>
> This method modifies the `Vec` in place and returns the same instance for chaining.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `reverse` | `bool` | If `True`, sort in descending order. | `False` |

Returns:

| Type | Description |
| --- | --- |
| `Vec[U]` | The sorted `Vec` instance (self). |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec, Iter
>
> x = Vec(3, 1, 2).sort()
> assert x == Vec(1, 2, 3)
> ```

### `sort_by(key: Callable[[T], SupportsRichComparison], *, reverse: bool = False) -> Self`

Sort the elements of the `Vec` in place with a key function.

The `key` function is applied to each element before sorting, and the results are used for comparison.

> [!WARNING]
>
> This method modifies the `Vec` in place and returns the same instance for chaining.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `Callable[[T], SupportsRichComparison]` | function to extract a comparison key from each element. | *required* |
| `reverse` | `bool` | If True, sort in descending order. | `False` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | The sorted `Vec` instance (self). |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec, Iter
>
> x = Vec("3", "1", "2").sort_by(int)
> y = Vec("1", "2", "3")
> assert x == y
> ```

### `concat(other: IntoVec[T]) -> Vec[T]`

Concatenate another `Vec` or `list` to **self** and return a new `Vec`.

> [!NOTE]
>
> This is equivalent to `list_1 + list_2` for standard lists.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `IntoVec[T]` | The other `Vec` to concatenate. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Vec[T]` | The new `Vec` after concatenation. |

**See Also**

[`Vec::concat_mut`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_vec/index.md#pyochain.core._vec.Vec.concat_mut> "            concat_mut(other: IntoVec[T]) -> Self") which modifies **self** in place.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec
>
> v1 = Vec(1, 2, 3)
> v2 = [4, 5, 6]  # Can also concatenate a standard list
> expected = Vec(1, 2, 3, 4, 5, 6)
> v3 = v1.concat(v2)
> assert v3 == expected
> v1.clear()  # Clean up the original vec
> assert v1 == Vec()
> # New vec remains unaffected
> assert v3 == expected
> ```

### `concat_mut(other: IntoVec[T]) -> Self`

Concatenate another `Vec` or `list` to **self** in place.

This is equivalent to `list_1 += list_2` for standard lists.

> [!WARNING]
>
> This method modifies the `Vec` in place and returns the same instance for chaining.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `IntoVec[T]` | The other `Vec` to concatenate. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | The modified `Vec` after concatenation (self). |

**See Also**

- [`concat`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_vec/index.md#pyochain.core._vec.Vec.concat> "            concat(other: IntoVec[T]) -> Vec[T]") which returns a new `Vec` (copy).
- [`extend`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_sequences/index.md#pyochain.abc._sequences.PyoMutableSequence.extend> "            extend(values: Iterable[T]) -> None") which can take any `Iterable`.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec
>
> v1 = Vec(1, 2, 3)
> v2 = [4, 5, 6]  # Can also concatenate a standard list
> expected = Vec(1, 2, 3, 4, 5, 6)
> assert v1.concat_mut(v2) == expected
> assert v1 == expected
> ```
