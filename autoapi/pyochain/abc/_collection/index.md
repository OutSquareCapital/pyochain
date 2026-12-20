# `pyochain.abc._collection`

Classes:

| Name | Description |
| --- | --- |
| `PyoContainer` | ABC for `collections.abc.Container` Protocol. |
| `PyoSized` | ABC for `collections.abc.Sized` Protocol. |
| `PyoCollection` | Extends [`PyoIterable[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterable> "            PyoIterable") and `collections.abc.Collection[T]`. |

## `PyoContainer`

Bases: `Checkable`, `Protocol`

```

              flowchart TD
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.mixins.Checkable[Checkable]

                              pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                


              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
            
```

ABC for `collections.abc.Container` Protocol.

Methods:

| Name | Description |
| --- | --- |
| `contains` | Check if the `Container` contains the specified *value*. |

### `contains(value: T) -> bool`

Check if the `Container` contains the specified *value*.

This is equivalent to `value in self`, but as a method.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | The value to check for existence. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if the value exists in the Collection, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Dict
>
> data = Dict(a=1, b=2)
>
> assert data.contains("a")
> assert not data.contains("c")
> ```

## `PyoSized`

Bases: `Checkable`, `Protocol`

```

              flowchart TD
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]

                              pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                


              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
            
```

ABC for `collections.abc.Sized` Protocol.

Methods:

| Name | Description |
| --- | --- |
| `len` | Return the length of `Self`. |
| `is_empty` | Returns `True` if `Self` contains no elements. |

### `len() -> int`

Return the length of `Self`.

Equivalent to `len(self)`, but as a method.

Returns:

| Type | Description |
| --- | --- |
| `int` | The number of elements in `Self`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Dict
>
> assert Dict(a=1, b=2).len() == 2
> ```

### `is_empty() -> bool`

Returns `True` if `Self` contains no elements.

Equivalent to `len(self) == 0`, but as a method.

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if `Self` is empty, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Dict
>
> d = Dict(())
> assert d.is_empty()
> d.insert(1, "a")
> assert not d.is_empty()
> ```

## `PyoCollection`

Bases: `PyoIterable[T]`, `PyoContainer[Any]`, `PyoSized`, `Protocol`

```

              flowchart TD
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                



              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

Extends [`PyoIterable[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterable> "            PyoIterable") and `collections.abc.Collection[T]`.

This includes [`Seq`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Seq> "            Seq"), [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Vec> "            Vec"), [`Set`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Set> "            Set"), [`SetMut`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.SetMut> "            SetMut"), [`Dict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Dict> "            Dict"), etc...

Any concrete subclass must implement the required `Collection` dunder methods:

- `__iter__`
- `__len__`
- `__contains__`
