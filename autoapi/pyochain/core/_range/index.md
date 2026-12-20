# `pyochain.core._range`

Classes:

| Name | Description |
| --- | --- |
| `Range` | A wrapper around the built-in `range` type that implements the [`PyoSequence`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoSequence> "            PyoSequence") protocol. |

## `Range`

Bases: `PyoSequence[int]`

```

              flowchart TD
              pyochain.core._range.Range[Range]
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

                              pyochain.abc._sequences.PyoSequence --> pyochain.core._range.Range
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
                





              click pyochain.core._range.Range href "" "pyochain.core._range.Range"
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

A wrapper around the built-in `range` type that implements the [`PyoSequence`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoSequence> "            PyoSequence") protocol.

Behaves identically to Python's built-in range type.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Range, Dict, Seq
>
> r = Range(1, 6, 2)
> assert r == Range(1, 6, 2)
> assert r.iter().collect(Seq) == Seq(1, 3, 5)
> assert r.rev().collect(Seq) == Seq(5, 3, 1)
> names = ("alice", "bob", "CHARLIE", "dave")
> indexed_names = (
>     Range(100)
>     .iter()
>     .zip(names)
>     .map_star(lambda i, n: (n.title(), i))
>     .collect(Dict)
> )
> assert indexed_names == Dict(Alice=0, Bob=1, Charlie=2, Dave=3)
> ```

Methods:

| Name | Description |
| --- | --- |
| `__new__` | Creates a new `Range` instance. |

### `__new__(*args: int) -> Self`

```
__new__(stop: int) -> Self
```

```
__new__(start: int, stop: int, step: int = 1) -> Self
```

Creates a new `Range` instance.

The number of arguments passed will determine the behavior of the range:

```
- 1 => `Range` from 0 to *stop* (exclusive).
- 2 =>  `Range` from *start* (inclusive) to *stop* (exclusive).
- 3 => `Range` from *start* to *stop* with *step*
- 4 or more => Raises a `TypeError`.
```

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `*args` | `int` | Start, stop, and step values for the range. | `()` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `Range` instance. |

Examples:

```
from pyochain import Range

assert tuple(Range(5)) == (0, 1, 2, 3, 4)
assert tuple(Range(1, 5)) == (1, 2, 3, 4)
assert tuple(Range(1, 5, 2)) == (1, 3)
```
