# `pyochain.builtins._seq`

Classes:

| Name | Description |
| --- | --- |
| `Seq` | Represent an in memory `Sequence`. |

## `Seq[T]`

Bases: `PyoSequence[T]`, `ArgsWrapper[object, tuple[object, ...], Seq[object]]`

```

              flowchart TD
              pyochain.builtins._seq.Seq[Seq]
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

                              pyochain.abc._sequences.PyoSequence --> pyochain.builtins._seq.Seq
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
                



                pyochain.constructors.ArgsWrapper --> pyochain.builtins._seq.Seq
                                pyochain.constructors.FromArgs --> pyochain.constructors.ArgsWrapper
                                pyochain.constructors.FromIter --> pyochain.constructors.FromArgs
                

                pyochain.constructors.Wrapper --> pyochain.constructors.ArgsWrapper
                



              click pyochain.builtins._seq.Seq href "" "pyochain.builtins._seq.Seq"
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

Represent an in memory `Sequence`.

Implements the `Sequence` Protocol from `collections.abc`, as well as [`PyoSequence`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoSequence> "            PyoSequence[T]").

The underlying data structure is an immutable `tuple`, hence the memory efficiency is better than a [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/_vec/index.md#pyochain.builtins._vec.Vec> "            Vec[T]").

Class Type Parameters:

<table>       <thead>         <tr>           <th>Name</th>           <th>Bound or Constraints</th>           <th>Description</th>           <th>Default</th>         </tr>       </thead>       <tbody>           <tr class="doc-section-item">             <td> <h3 class="doc doc-heading doc-heading-type_parameter" id="pyochain.builtins._seq.Seq[T]">                  <code>T</code> </h3>            </td>             <td>             </td>             <td>               <div class="doc-md-description">                 <p>The type of the individual elements in the <code>Seq</code>.</p>               </div>             </td>             <td>                 <em>required</em>             </td>           </tr>       </tbody>     </table>

> [!TIP]
>
> `Seq(tuple)` is preferred over `Seq(list)` as this is a no-copy operation (Python optimizes `tuple` creation from another `tuple`).
>
> If you have an existing `list`, consider using [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/_vec/index.md#pyochain.builtins._vec.Vec> "            Vec[T]") instead to avoid unnecessary copying.
>
> If you need immediate iteration anyway, you can directly use [`iterator.from_iter`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/iterator/index.md#pyochain.iterator.from_iter> "            from_iter[T](iterable: Iterable[T]) -> Iter[T]") instead.

Methods:

| Name | Description |
| --- | --- |
| `__new__` | Create a new `Seq` instance. |
| `__lt__` | Return True if *self* is less than value, False otherwise. |
| `repeat` | Repeat the `Seq` **n** times and return a new `Seq`. |
| `concat` | Concatenate another `Seq` or `tuple` to **self** and return a new `Seq`. |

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

Create a new `Seq` instance.

If no arguments are provided, an empty `Seq` is created.

Passing a `tuple` or another `Seq` will not copy the underlying data.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `data` | `Iterable[T] \| T` | Initial data to populate the `Seq` with. Defaults to `()`. | `()` |
| `*more` | `T` | Additional elements to include in the `Seq`. | `()` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `Seq` instance. |

> [!NOTE]
>
> **Example**
>
> ```
> py_tuple = (1, 2, 3)
> # Create a Seq from an iterable
> assert Seq(iter(py_tuple)) == py_tuple
>
> # Create a Seq from individual elements
> assert Seq(1, 2, 3) == py_tuple
>
> # Create a Seq from a tuple without copying
> seq3 = Seq(py_tuple)
> assert id(seq3[0]) == id(py_tuple[0])
>
> # Create an empty Seq
> assert Seq() == Seq([]) == Seq(()) == ()
> ```

### `__lt__[S](value: IntoSeq[S]) -> bool`

Return True if *self* is less than value, False otherwise.

Raises `TypeError` if value is not a `Seq` or a `tuple`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `IntoSeq[S]` | The value to compare against. Can be a `Seq` or a `tuple`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | True if *self* is less than value, False otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> s1 = Seq(1, 2, 3)
> s2 = Seq(1, 2, 4)
> assert s1 < s2
> assert not s1 < (1, 2, 3)
> try:
>     res = Ok(s1 < [1, 2, 3])
> except TypeError as e:
>     res = Err(e)
> assert res.is_err()
> assert res.map_err(lambda e: isinstance(e, TypeError)).unwrap_err()
> ```

### `repeat(n: int) -> Self`

Repeat the `Seq` **n** times and return a new `Seq`.

This is equivalent to `tuple_1 * n` for standard tuples.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `n` | `int` | The number of times to repeat the elements. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | The new `Seq` after repetition. |

> [!NOTE]
>
> **Example**
>
> ```
> s = Seq(1, 2, 3)
> assert s.repeat(2) == Seq(1, 2, 3, 1, 2, 3)
> ```

### `concat[O](other: IntoSeq[O]) -> Seq[T | O]`

Concatenate another `Seq` or `tuple` to **self** and return a new `Seq`.

This is equivalent to `tuple_1 + tuple_2` for standard tuples.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `IntoSeq[O]` | The other `Seq` to concatenate. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Seq[T \| O]` | The new `Seq` after concatenation. |

> [!NOTE]
>
> **Example**
>
> ```
> s1 = Seq(1, 2, 3)
> s2 = (4, 5, 6)  # Can also concatenate a standard tuple
> s3 = s1.concat(s2)
> assert s3 == Seq(1, 2, 3, 4, 5, 6)
> ```
