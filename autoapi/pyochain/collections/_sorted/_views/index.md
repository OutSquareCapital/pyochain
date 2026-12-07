# `pyochain.collections._sorted._views`

Classes:

| Name | Description |
| --- | --- |
| `BaseSortedView` |  |
| `SortedKeysView` | Sorted keys view is a dynamic view of the sorted dict's keys. |
| `SortedItemsView` | Sorted items view is a dynamic view of the sorted dict's items. |
| `SortedValuesView` | Sorted values view is a dynamic view of the sorted dict's values. |

## `BaseSortedView`

Bases: `Generic[_K_co, _V_co]`

```

              flowchart TD
              pyochain.collections._sorted._views.BaseSortedView[BaseSortedView]

              

              click pyochain.collections._sorted._views.BaseSortedView href "" "pyochain.collections._sorted._views.BaseSortedView"
            
```

Methods:

| Name | Description |
| --- | --- |
| `__delitem__` | Remove item at `index` from sorted dict. |

### `__delitem__[K: SupportsHashableAndRichComparison, V](index: int | slice) -> None`

Remove item at `index` from sorted dict.

`view.__delitem__(index)` \<==\> `del view[index]`

Supports slicing.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | integer or slice for indexing | *required* |

Examples:

```
from pyochain.collections import SortedDict
import pytest

sd = SortedDict(a=1, b=2, c=3)
view = sd.keys()
del view[0]
assert sd == SortedDict(b=2, c=3)
del view[-1]
assert sd == SortedDict(b=2)
del view[:]
assert sd == SortedDict()
with pytest.raises(IndexError):
    del view[10]
```

## `SortedKeysView`

Bases: `BaseSortedView[_K_co, Any]`, `PyoKeysView[_K_co]`, `PyoSequence[_K_co]`, `Generic[_K_co]`

```

              flowchart TD
              pyochain.collections._sorted._views.SortedKeysView[SortedKeysView]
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

                              pyochain.collections._sorted._views.BaseSortedView --> pyochain.collections._sorted._views.SortedKeysView
                
                pyochain.abc._views.PyoKeysView --> pyochain.collections._sorted._views.SortedKeysView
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
                




                pyochain.abc._sequences.PyoSequence --> pyochain.collections._sorted._views.SortedKeysView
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
                





              click pyochain.collections._sorted._views.SortedKeysView href "" "pyochain.collections._sorted._views.SortedKeysView"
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

Sorted keys view is a dynamic view of the sorted dict's keys.

When the sorted dict's keys change, the view reflects those changes.

The keys view implements the set and sequence abstract base classes.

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
| `__getitem__` | Lookup key at `index` in sorted keys views. |

### `__getitem__(index: int | slice) -> _K_co | Vec[_K_co]`

```
__getitem__(index: int) -> _K_co
```

```
__getitem__(index: slice) -> Vec[_K_co]
```

Lookup key at `index` in sorted keys views.

`skv.__getitem__(index)` \<==\> `skv[index]`

Supports slicing.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | integer or slice for indexing | *required* |

Returns:

| Type | Description |
| --- | --- |
| `_K_co \| Vec[_K_co]` | key or list of keys |

Examples:

```
from pyochain import Ok, Err, Vec
from pyochain.collections import SortedDict
import pytest

skv = SortedDict(a=1, b=2, c=3).keys()
assert skv[0] == "a"
assert skv[-1] == "c"
assert skv[:] == Vec("a", "b", "c")
with pytest.raises(IndexError):
    skv[100]
```

## `SortedItemsView`

Bases: `BaseSortedView[_K_co, _V_co]`, `PyoItemsView[_K_co, _V_co]`, `PyoSequence[tuple[_K_co, _V_co]]`, `Generic[_K_co, _V_co]`

```

              flowchart TD
              pyochain.collections._sorted._views.SortedItemsView[SortedItemsView]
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

                              pyochain.collections._sorted._views.BaseSortedView --> pyochain.collections._sorted._views.SortedItemsView
                
                pyochain.abc._views.PyoItemsView --> pyochain.collections._sorted._views.SortedItemsView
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
                




                pyochain.abc._sequences.PyoSequence --> pyochain.collections._sorted._views.SortedItemsView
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
                





              click pyochain.collections._sorted._views.SortedItemsView href "" "pyochain.collections._sorted._views.SortedItemsView"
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

Sorted items view is a dynamic view of the sorted dict's items.

When the sorted dict's items change, the view reflects those changes.

The items view implements the set and sequence abstract base classes.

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
| `__getitem__` | Lookup item at `index` in sorted items view. |

### `__getitem__(index: int | slice) -> tuple[_K_co, _V_co] | Vec[tuple[_K_co, _V_co]]`

```
__getitem__(index: int) -> tuple[_K_co, _V_co]
```

```
__getitem__(index: slice) -> Vec[tuple[_K_co, _V_co]]
```

Lookup item at `index` in sorted items view.

`siv.__getitem__(index)` \<==\> `siv[index]`

Supports slicing.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | integer or slice for indexing | *required* |

Returns:

| Type | Description |
| --- | --- |
| `tuple[_K_co, _V_co] \| Vec[tuple[_K_co, _V_co]]` | item or list of items |

Examples:

```
from pyochain import Vec
from pyochain.collections import SortedDict
import pytest

sd = SortedDict(a=1, b=2, c=3)
siv = sd.items()
assert siv[0] == ("a", 1)
assert siv[-1] == ("c", 3)
assert siv[:] == Vec(("a", 1), ("b", 2), ("c", 3))
with pytest.raises(IndexError):
    siv[100]
```

## `SortedValuesView`

Bases: `BaseSortedView[Any, _V_co]`, `PyoValuesView[_V_co]`, `PyoSequence[_V_co]`, `Generic[_V_co]`

```

              flowchart TD
              pyochain.collections._sorted._views.SortedValuesView[SortedValuesView]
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

                              pyochain.collections._sorted._views.BaseSortedView --> pyochain.collections._sorted._views.SortedValuesView
                
                pyochain.abc._views.PyoValuesView --> pyochain.collections._sorted._views.SortedValuesView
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
                



                pyochain.abc._sequences.PyoSequence --> pyochain.collections._sorted._views.SortedValuesView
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
                





              click pyochain.collections._sorted._views.SortedValuesView href "" "pyochain.collections._sorted._views.SortedValuesView"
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

Sorted values view is a dynamic view of the sorted dict's values.

When the sorted dict's values change, the view reflects those changes.

The values view implements the sequence abstract base class.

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
| `__getitem__` | Lookup value at `index` in sorted values view. |

### `__getitem__(index: int | slice) -> _V_co | Vec[_V_co]`

```
__getitem__(index: int) -> _V_co
```

```
__getitem__(index: slice) -> Vec[_V_co]
```

Lookup value at `index` in sorted values view.

`siv.__getitem__(index)` \<==\> `siv[index]`

Supports slicing.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | integer or slice for indexing | *required* |

Returns:

| Type | Description |
| --- | --- |
| `_V_co \| Vec[_V_co]` | value or list of values |

Examples:

```
from pyochain import Vec
from pyochain.collections import SortedDict
import pytest

sd = SortedDict(a=2, b=1, c=3)
svv = sd.values()
assert svv[0] == 2
assert svv[-1] == 3
assert svv[:] == Vec(2, 1, 3)
with pytest.raises(IndexError):
    svv[100]
```
