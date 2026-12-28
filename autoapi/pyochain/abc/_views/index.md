# `pyochain.abc._views`

ABC views types.

### Implementation Notes

We are forced to use legacy `TypeVar` syntax here due to concrete limitations of the typing system.

`typeshed` explicitely ignore some typing warnings.

[https://github.com/python/typing/pull/273](<https://github.com/python/typing/pull/273>)

### Update

Now that basedpyright is in maintainance mode, and after some (painful) investigations when trying to make `pyochain` compatible with `ty`/pyrefly,

it appears that `typeshed` is actually at fault here for the variance issues, and pyright can be silenced by the `TypeVar` legacy syntax.

`ty` and `pyrefly` both correctly infer the variance of the class, without needing legacy syntax.

It remains to be decided if we want to keep supporting `pyright` or not.

Classes:

| Name | Description |
| --- | --- |
| `PyoMappingView` | Extends both `MappingView` from `collections.abc` and [`PyoCollection[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoCollection> "            PyoCollection[T]"). |
| `PyoKeysView` | A view of the keys in a pyochain mapping. |
| `PyoValuesView` | A view of the values in a pyochain mapping. |
| `PyoItemsView` | A view of the items (key-value pairs) in a pyochain mapping. |

## `PyoMappingView`

Bases: `MappingView`, `PyoSized`

```

              flowchart TD
              pyochain.abc._views.PyoMappingView[PyoMappingView]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]

                              pyochain.abc._collection.PyoSized --> pyochain.abc._views.PyoMappingView
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                



              click pyochain.abc._views.PyoMappingView href "" "pyochain.abc._views.PyoMappingView"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
            
```

Extends both `MappingView` from `collections.abc` and [`PyoCollection[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoCollection> "            PyoCollection[T]").

Is the base class shared by the views returned by [`PyoMapping`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_mappings/index.md#pyochain.abc._mappings.PyoMapping> "            PyoMapping") methods.

## `PyoKeysView`

Bases: `PyoMappingView`, `PyoSet[_K_co]`, `KeysView[_K_co]`

```

              flowchart TD
              pyochain.abc._views.PyoKeysView[PyoKeysView]
              pyochain.abc._views.PyoMappingView[PyoMappingView]
              pyochain.abc._set.PyoSet[PyoSet]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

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
                





              click pyochain.abc._views.PyoKeysView href "" "pyochain.abc._views.PyoKeysView"
              click pyochain.abc._views.PyoMappingView href "" "pyochain.abc._views.PyoMappingView"
              click pyochain.abc._set.PyoSet href "" "pyochain.abc._set.PyoSet"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

A view of the keys in a pyochain mapping.

Keys views support set-like operations since dictionary keys are unique.

**See Also**

[`PyoMapping::keys`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_mappings/index.md#pyochain.abc._mappings.PyoMapping.keys> "            keys() -> PyoKeysView[_K]"): Method that returns this view.

## `PyoValuesView[V]`

Bases: `PyoMappingView`, `PyoCollection[V]`, `ValuesView[V]`

```

              flowchart TD
              pyochain.abc._views.PyoValuesView[PyoValuesView]
              pyochain.abc._views.PyoMappingView[PyoMappingView]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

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
                




              click pyochain.abc._views.PyoValuesView href "" "pyochain.abc._views.PyoValuesView"
              click pyochain.abc._views.PyoMappingView href "" "pyochain.abc._views.PyoMappingView"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

A view of the values in a pyochain mapping.

**See Also**

[`PyoMapping::values`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_mappings/index.md#pyochain.abc._mappings.PyoMapping.values> "            values() -> PyoValuesView[_V_co]"): Method that returns this view.

## `PyoItemsView`

Bases: `PyoMappingView`, `PyoSet[tuple[_K_co, _V_co]]`, `ItemsView[_K_co, _V_co]`, `Generic[_K_co, _V_co]`

```

              flowchart TD
              pyochain.abc._views.PyoItemsView[PyoItemsView]
              pyochain.abc._views.PyoMappingView[PyoMappingView]
              pyochain.abc._set.PyoSet[PyoSet]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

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
                





              click pyochain.abc._views.PyoItemsView href "" "pyochain.abc._views.PyoItemsView"
              click pyochain.abc._views.PyoMappingView href "" "pyochain.abc._views.PyoMappingView"
              click pyochain.abc._set.PyoSet href "" "pyochain.abc._set.PyoSet"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

A view of the items (key-value pairs) in a pyochain mapping.

Items are represented as tuples of `(key, value)` pairs, and the view supports set-like operations.

**See Also**

[`PyoMapping::items`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_mappings/index.md#pyochain.abc._mappings.PyoMapping.items> "            items() -> PyoItemsView[_K, _V_co]"): Method that returns this view.
