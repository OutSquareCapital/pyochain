# `pyochain.collections.sorted._views`

Classes:

| Name | Description |
| --- | --- |
| `BaseSortedView` |  |
| `SortedKeysView` | A dynamic view of a [`SortedDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_dict/index.md#pyochain.collections.sorted._dict.SortedDict> "            SortedDict[K: SupportsHashableAndRichComparison, V]")'s keys. |
| `SortedItemsView` | A dynamic view of a [`SortedDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_dict/index.md#pyochain.collections.sorted._dict.SortedDict> "            SortedDict[K: SupportsHashableAndRichComparison, V]")'s items. |
| `SortedValuesView` | A dynamic view of a [`SortedDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_dict/index.md#pyochain.collections.sorted._dict.SortedDict> "            SortedDict[K: SupportsHashableAndRichComparison, V]")'s values, ordered by their keys. |

## `BaseSortedView`

Bases: `Generic[_K_co, _V_co]`

```

              flowchart TD
              pyochain.collections.sorted._views.BaseSortedView[BaseSortedView]

              

              click pyochain.collections.sorted._views.BaseSortedView href "" "pyochain.collections.sorted._views.BaseSortedView"
            
```

Methods:

| Name | Description |
| --- | --- |
| `__delitem__` | Remove the item at `index` from the underlying [`SortedDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_dict/index.md#pyochain.collections.sorted._dict.SortedDict> "            SortedDict[K: SupportsHashableAndRichComparison, V]"). |

### `__delitem__[K: SupportsHashableAndRichComparison, V](index: int | slice) -> None`

Remove the item at `index` from the underlying [`SortedDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_dict/index.md#pyochain.collections.sorted._dict.SortedDict> "            SortedDict[K: SupportsHashableAndRichComparison, V]").

Supports `slice`.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | `int` or `slice` for indexing. | *required* |

Raises:

| Type | Description |
| --- | --- |
| `IndexError` | If `index` is out of range. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedDict
> import pytest
>
> sd = SortedDict(a=1, b=2, c=3)
> view = sd.keys()
> del view[0]
> assert sd == SortedDict(b=2, c=3)
> del view[-1]
> assert sd == SortedDict(b=2)
> del view[:]
> assert sd == SortedDict()
> with pytest.raises(IndexError):
>     del view[10]
> ```

## `SortedKeysView`

Bases: `BaseSortedView[_K_co, Any]`, `PyoKeysView[_K_co]`, `PyoSequence[_K_co]`, `Generic[_K_co]`

```

              flowchart TD
              pyochain.collections.sorted._views.SortedKeysView[SortedKeysView]
              pyochain.collections.sorted._views.BaseSortedView[BaseSortedView]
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

                              pyochain.collections.sorted._views.BaseSortedView --> pyochain.collections.sorted._views.SortedKeysView
                
                pyochain.abc._views.PyoKeysView --> pyochain.collections.sorted._views.SortedKeysView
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
                




                pyochain.abc._sequences.PyoSequence --> pyochain.collections.sorted._views.SortedKeysView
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
                





              click pyochain.collections.sorted._views.SortedKeysView href "" "pyochain.collections.sorted._views.SortedKeysView"
              click pyochain.collections.sorted._views.BaseSortedView href "" "pyochain.collections.sorted._views.BaseSortedView"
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

A dynamic view of a [`SortedDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_dict/index.md#pyochain.collections.sorted._dict.SortedDict> "            SortedDict[K: SupportsHashableAndRichComparison, V]")'s keys.

When the `SortedDict`'s keys change, the `SortedKeysView` reflects those changes.

The `SortedKeysView` implements the `Set` and `Sequence` abstract base classes.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedDict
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
| `_K_co \| Vec[_K_co]` | The key, or a [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/index.md#pyochain.builtins.Vec> "            Vec[T]") of keys for a `slice`. |

Raises:

| Type | Description |
| --- | --- |
| `IndexError` | If `index` is out of range. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedDict
> import pytest
>
> skv = SortedDict(a=1, b=2, c=3).keys()
> assert skv[0] == "a"
> assert skv[-1] == "c"
> assert skv[:] == Vec("a", "b", "c")
> with pytest.raises(IndexError):
>     skv[100]
> ```

## `SortedItemsView`

Bases: `BaseSortedView[_K_co, _V_co]`, `PyoItemsView[_K_co, _V_co]`, `PyoSequence[tuple[_K_co, _V_co]]`, `Generic[_K_co, _V_co]`

```

              flowchart TD
              pyochain.collections.sorted._views.SortedItemsView[SortedItemsView]
              pyochain.collections.sorted._views.BaseSortedView[BaseSortedView]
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

                              pyochain.collections.sorted._views.BaseSortedView --> pyochain.collections.sorted._views.SortedItemsView
                
                pyochain.abc._views.PyoItemsView --> pyochain.collections.sorted._views.SortedItemsView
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
                




                pyochain.abc._sequences.PyoSequence --> pyochain.collections.sorted._views.SortedItemsView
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
                





              click pyochain.collections.sorted._views.SortedItemsView href "" "pyochain.collections.sorted._views.SortedItemsView"
              click pyochain.collections.sorted._views.BaseSortedView href "" "pyochain.collections.sorted._views.BaseSortedView"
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

A dynamic view of a [`SortedDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_dict/index.md#pyochain.collections.sorted._dict.SortedDict> "            SortedDict[K: SupportsHashableAndRichComparison, V]")'s items.

When the `SortedDict`'s items change, the `SortedItemsView` reflects those changes.

The `SortedItemsView` implements the `Set` and `Sequence` abstract base classes.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedDict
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
| `tuple[_K_co, _V_co] \| Vec[tuple[_K_co, _V_co]]` | The item, or a [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/index.md#pyochain.builtins.Vec> "            Vec[T]") of items for a `slice`. |

Raises:

| Type | Description |
| --- | --- |
| `IndexError` | If `index` is out of range. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedDict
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

## `SortedValuesView`

Bases: `BaseSortedView[Any, _V_co]`, `PyoValuesView[_V_co]`, `PyoSequence[_V_co]`, `Generic[_V_co]`

```

              flowchart TD
              pyochain.collections.sorted._views.SortedValuesView[SortedValuesView]
              pyochain.collections.sorted._views.BaseSortedView[BaseSortedView]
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

                              pyochain.collections.sorted._views.BaseSortedView --> pyochain.collections.sorted._views.SortedValuesView
                
                pyochain.abc._views.PyoValuesView --> pyochain.collections.sorted._views.SortedValuesView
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
                



                pyochain.abc._sequences.PyoSequence --> pyochain.collections.sorted._views.SortedValuesView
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
                





              click pyochain.collections.sorted._views.SortedValuesView href "" "pyochain.collections.sorted._views.SortedValuesView"
              click pyochain.collections.sorted._views.BaseSortedView href "" "pyochain.collections.sorted._views.BaseSortedView"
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

A dynamic view of a [`SortedDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_dict/index.md#pyochain.collections.sorted._dict.SortedDict> "            SortedDict[K: SupportsHashableAndRichComparison, V]")'s values, ordered by their keys.

When the `SortedDict`'s values change, the `SortedValuesView` reflects those changes.

The `SortedValuesView` implements the `Sequence` abstract base class.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedDict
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
| `_V_co \| Vec[_V_co]` | The value, or a [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/index.md#pyochain.builtins.Vec> "            Vec[T]") of values for a `slice`. |

Raises:

| Type | Description |
| --- | --- |
| `IndexError` | If `index` is out of range. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedDict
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
