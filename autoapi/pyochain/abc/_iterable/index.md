# `pyochain.abc._iterable`

Classes:

| Name | Description |
| --- | --- |
| `PyoIterable` | Base ABC for all pyochain `Iterables`. |

## `PyoIterable[T]`

Bases: `Checkable`, `Fluent`, `Protocol`

```

              flowchart TD
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                



              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

Base ABC for all pyochain `Iterables`.

It's the common API surface shared by:

- eager `Collections`: [`Seq`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/index.md#pyochain.builtins.Seq> "            Seq[T]"), [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/index.md#pyochain.builtins.Vec> "            Vec[T]"), [`Set`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/index.md#pyochain.builtins.Set> "            Set[T]"), [`SetMut`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/index.md#pyochain.builtins.SetMut> "            SetMut[T]"), [`Dict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/index.md#pyochain.builtins.Dict> "            Dict[K, V]")
- lazy `Iterator`: [`Iter`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/iterator/index.md#pyochain.iterator.Iter> "            Iter[T]")

It extends the standard `Iterable[T]` protocol, as well as [`Fluent`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/mixins/index.md#pyochain.mixins.Fluent> "            Fluent") and [`Checkable`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/mixins/index.md#pyochain.mixins.Checkable> "            Checkable").

All concrete subclasses must implement `__iter__()`.

> [!NOTE]
>
> The difference between an `Iterable` and an `Iterator` is often misunderstood, but it's actually quite simple.
>
> An `Iterable` is any object that can **create** an `Iterator`.
>
> It's sole responsbility is to provide an `__iter__` method.
>
> This method must return an object that have a `__next__` method, which is the actual `Iterator`.
>
> An `Iterator` is an object that can produce elements one at a time, and can be exhausted.
>
> When you do a `for x in my_iterable`, Python implicitly calls `my_iterable.__iter__(), and then repeatedly calls`next()`on the resulting`Iterator\` to get the elements.
>
> More concretely, a `list`, for example, is an `Iterable`.
>
> You can't call `next()` on a `list`, because it don't know how to produce elements by itself, it's primary responsibility being to **store** them.
>
> However, as soon as you call `map(my_list)`, `[x for x in my_list]`, (\*my\_list), or any other operation that needs to visit elements, an `Iterator` is created (implicitly or explicitly) from the `list`.
>
> It's also why `abc::Iterator::__iter__` returns `Self` by convention.

> [!NOTE]
>
> **Example**
>
> Since it's very straightforward to implement, it can very easily be integrated into business logic classes to provide them with a rich set of methods for free.
>
> ```
> from pyochain.abc import PyoIterable
> from dataclasses import dataclass
>
> @dataclass(slots=True)
> class ClientRegistry(PyoIterable[str]):
>     clients: list[str]
>
>     def __iter__(self):
>         return iter(self.clients)
>
> registry = ClientRegistry(["Alice", "Bob", "Charlie"])
>
> assert not registry.iter().all(lambda name: name.startswith("A"))
> assert registry.iter().join(", ") == "Alice, Bob, Charlie"
> assert registry.iter().map(str.lower).join(", ") == "alice, bob, charlie"
>
> x = (
>     registry
>     .ok_or("Registry is empty")
>     .map(lambda s: s.iter().join(", "))
>     .unwrap()
> )
> assert x == ("Alice, Bob, Charlie")
> ```

Methods:

| Name | Description |
| --- | --- |
| `iter` | Returns a [`PyoIterator`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterator> "            PyoIterator[T]") object over `Self`. |

### `iter[I]() -> PyoIterator[I]`

Returns a [`PyoIterator`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterator> "            PyoIterator[T]") object over `Self`.

By default, this returns an [`Iter`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/iterator/index.md#pyochain.iterator.Iter> "            Iter[T]"), but can be overriden by concrete subclasses.

This method is the pyochain equivalent of the `__iter__` dunder method.

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[I]` | An `Iterator` over the `Iterable`. |

> [!NOTE]
>
> **Example**
>
> ```
> seq = Seq(1, 2, 3)
> iterator = seq.iter()
>
> assert iterator.collect(Seq) == Seq(1, 2, 3)
>
> # iterator is now empty
> assert iterator.collect(Seq).is_empty()
> assert iterator.next().is_none()
> ```
