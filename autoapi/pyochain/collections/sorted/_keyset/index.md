# `pyochain.collections.sorted._keyset`

Classes:

| Name | Description |
| --- | --- |
| `SortedKeySet` | A `MutableSet` whose values are maintained in sorted order based on a key function. |

## `SortedKeySet[T, OT: SupportsHashableAndRichComparison]`

Bases: `BaseSortedSet[T]`, `KeyedCollection[T, OT]`

```

              flowchart TD
              pyochain.collections.sorted._keyset.SortedKeySet[SortedKeySet]
              pyochain.collections.sorted._set.BaseSortedSet[BaseSortedSet]
              pyochain.abc._mutable_set.PyoMutableSet[PyoMutableSet]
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
              pyochain.collections.sorted._core.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections.sorted._core.KeyedCollection[KeyedCollection]
              pyochain.collections.sorted._core.SortedCollection[SortedCollection]

                              pyochain.collections.sorted._set.BaseSortedSet --> pyochain.collections.sorted._keyset.SortedKeySet
                                pyochain.abc._mutable_set.PyoMutableSet --> pyochain.collections.sorted._set.BaseSortedSet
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
                




                pyochain.abc._sequences.PyoSequence --> pyochain.collections.sorted._set.BaseSortedSet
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
                



                pyochain.collections.sorted._core.BaseSortedListSet --> pyochain.collections.sorted._set.BaseSortedSet
                                pyochain.collections.sorted._core.SortedCollection --> pyochain.collections.sorted._core.BaseSortedListSet
                


                pyochain.collections.sorted._core.KeyedCollection --> pyochain.collections.sorted._keyset.SortedKeySet
                                pyochain.collections.sorted._core.SortedCollection --> pyochain.collections.sorted._core.KeyedCollection
                



              click pyochain.collections.sorted._keyset.SortedKeySet href "" "pyochain.collections.sorted._keyset.SortedKeySet"
              click pyochain.collections.sorted._set.BaseSortedSet href "" "pyochain.collections.sorted._set.BaseSortedSet"
              click pyochain.abc._mutable_set.PyoMutableSet href "" "pyochain.abc._mutable_set.PyoMutableSet"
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
              click pyochain.collections.sorted._core.BaseSortedListSet href "" "pyochain.collections.sorted._core.BaseSortedListSet"
              click pyochain.collections.sorted._core.KeyedCollection href "" "pyochain.collections.sorted._core.KeyedCollection"
              click pyochain.collections.sorted._core.SortedCollection href "" "pyochain.collections.sorted._core.SortedCollection"
            
```

A `MutableSet` whose values are maintained in sorted order based on a key function.

Methods:

| Name | Description |
| --- | --- |
| `__new__` | Create a new `SortedKeySet`, whose values are ordered by a key function. |

### `__new__(key: SetKeyFunc[T, OT], iterable: Iterable[T] | None = None) -> Self`

Create a new `SortedKeySet`, whose values are ordered by a key function.

The `key` argument defines a `Callable` that, like the `key` argument to Python's `sorted` function, extracts a comparison key from each value.

Optional `iterable` argument provides an initial `Iterable` of values to initialize the `SortedKeySet`.

Runtime complexity: `O(n*log(n))`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `SetKeyFunc[T, OT]` | Function used to extract the comparison key. | *required* |
| `iterable` | `Iterable[T] \| None` | Initial values. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `SortedKeySet`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedKeySet
> from operator import neg
>
> ss = SortedKeySet(neg, [3, 1, 2, 5, 4])
> assert repr(ss) == "SortedKeySet(<built-in function neg>, [5, 4, 3, 2, 1])"
> ```
