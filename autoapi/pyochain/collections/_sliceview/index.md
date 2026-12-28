# `pyochain.collections._sliceview`

sliceview — Zero-copy slice views for Python sequences.

Classes:

| Name | Description |
| --- | --- |
| `SliceView` | A zero-copy, composable slice view over any `collections::abc::Sequence`. |

## `SliceView[T]`

Bases: `PyoSequence[T]`

```

              flowchart TD
              pyochain.collections._sliceview.SliceView[SliceView]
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

                              pyochain.abc._sequences.PyoSequence --> pyochain.collections._sliceview.SliceView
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
                





              click pyochain.collections._sliceview.SliceView href "" "pyochain.collections._sliceview.SliceView"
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

A zero-copy, composable slice view over any `collections::abc::Sequence`.

A `SliceView` presents a live window into an existing sequence:

- reads and writes reflect the underlying sequence
- view-to-view slicing composes in O(1)
- no data is copied unless explicitly requested.

Any object that implements `__len__` and `__getitem__` with integer indices is accepted

**Credits**

- Original code and idea by @julianofischer in https://github.com/julianofischer/sliceview
- Generically typed version by @hwelch-fle in https://github.com/hwelch-fle/sliceview which is what was used as the basis for this implementation.

No major changes besides linter/type-checker/docstring related-changes were made, besides the name (titled `SliceView` here instead of `sliceview` in the original repos).

And of course the pyochain integration with [`PyoSequence`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoSequence> "            PyoSequence[T]").

Examples:

```
from pyochain.collections import SliceView

sv = SliceView([0, 1, 2, 3, 4, 5])
assert sv[1:4].iter().collect(Seq) == Seq(1, 2, 3)
assert sv[::2].iter().collect(Seq) == Seq(0, 2, 4)

sv2 = sv[1:][::2]  # composed — O(1), no copy
assert sv2.iter().collect(Seq) == Seq(1, 3, 5)
```

Methods:

| Name | Description |
| --- | --- |
| `__new__` | Create a new `SliceView` over the given sequence. |
| `advance` | Shift the view's window forward by *n* index positions in-place. |

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `inner` | `Final[Sequence[T] \| MutableSequence[T]]` | Final\[Sequence\[T\] \| MutableSequence\[T\]\]: The underlying sequence that this view is based on. |

### `inner: Final[Sequence[T] | MutableSequence[T]]`

Final\[Sequence\[T\] | MutableSequence\[T\]\]: The underlying sequence that this view is based on.

### `__new__(base: Sequence[T], start: slice | int | None = None, stop: int | None = None, step: int | None = None) -> Self`

```
__new__(base: Sequence[T]) -> Self
```

```
__new__(base: Sequence[T], start: slice) -> Self
```

```
__new__(
    base: Sequence[T],
    start: int | None = None,
    stop: int | None = None,
    step: int | None = None,
) -> Self
```

Create a new `SliceView` over the given sequence.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `base` | `Sequence[T]` | The underlying sequence. | *required* |
| `start` | `slice \| int \| None` | Starting index of the view (inclusive). Defaults to 0. | `None` |
| `stop` | `int \| None` | Ending index of the view (exclusive). Has no effect if **start** is a `slice`. | `None` |
| `step` | `int \| None` | Step size for the view. Has no effect if **start** is a `slice`. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `SliceView` instance. |

### `advance(n: int) -> Self`

Shift the view's window forward by *n* index positions in-place.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `n` | `int` | Positions to advance (negative to retreat). | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | the view with its window advanced. |

Examples:

This can be useful for sliding windows:

```
from pyochain.collections import SliceView

data = Range(10).iter().collect(Seq)
sv = SliceView(data, 0, 3)
assert sv.iter().collect(Seq) == Seq(0, 1, 2)

sv.advance(3)
assert sv.iter().collect(Seq) == Seq(3, 4, 5)
```
