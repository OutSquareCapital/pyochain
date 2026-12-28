# `pyochain.collections.sorted._keylist`

Classes:

| Name | Description |
| --- | --- |
| `SortedKeyList` | A `MutableSequence` that maintains its values in sorted order based on a key function. |

## `SortedKeyList[T, OT: SupportsRichComparison]`

Bases: `BaseSortedList[T]`, `KeyedCollection[T, OT]`

```

              flowchart TD
              pyochain.collections.sorted._keylist.SortedKeyList[SortedKeyList]
              pyochain.collections.sorted._list.BaseSortedList[BaseSortedList]
              pyochain.collections.sorted._core.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections.sorted._core.KeyedCollection[KeyedCollection]
              pyochain.collections.sorted._core.SortedCollection[SortedCollection]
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

                              pyochain.collections.sorted._list.BaseSortedList --> pyochain.collections.sorted._keylist.SortedKeyList
                                pyochain.collections.sorted._core.BaseSortedListSet --> pyochain.collections.sorted._list.BaseSortedList
                                pyochain.collections.sorted._core.SortedCollection --> pyochain.collections.sorted._core.BaseSortedListSet
                

                pyochain.abc._sequences.PyoMutableSequence --> pyochain.collections.sorted._list.BaseSortedList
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
                





                pyochain.collections.sorted._core.KeyedCollection --> pyochain.collections.sorted._keylist.SortedKeyList
                                pyochain.collections.sorted._core.SortedCollection --> pyochain.collections.sorted._core.KeyedCollection
                



              click pyochain.collections.sorted._keylist.SortedKeyList href "" "pyochain.collections.sorted._keylist.SortedKeyList"
              click pyochain.collections.sorted._list.BaseSortedList href "" "pyochain.collections.sorted._list.BaseSortedList"
              click pyochain.collections.sorted._core.BaseSortedListSet href "" "pyochain.collections.sorted._core.BaseSortedListSet"
              click pyochain.collections.sorted._core.KeyedCollection href "" "pyochain.collections.sorted._core.KeyedCollection"
              click pyochain.collections.sorted._core.SortedCollection href "" "pyochain.collections.sorted._core.SortedCollection"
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
> from pyochain.collections.sorted import SortedKeyList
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
