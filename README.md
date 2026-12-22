<!-- --8<-- [start:content] -->

# pyochain

**Iterators, collections, a fast alternative to `sortedcontainers`, `Option`, `Result`, and more. Written in Rust, with a fully typed, fluent API.**

```python
from pyochain.builtins import Dict

cart = Dict(apples=3, bread=0, eggs=12)

summary = (
    cart
    .items()
    .iter()
    .filter_star(lambda _, quantity: quantity > 0)
    .map_star(lambda name, quantity: f"{quantity} {name}")
    .join(", ")
)
assert summary == "3 apples, 12 eggs"
assert cart.get_item("milk").unwrap_or(0) == 0
assert cart.values().iter().sum() == 15
```

## Installation

```bash
uv add pyochain # or pip install pyochain
```

## Links

- [📚 Documentation](https://outsquarecapital.github.io/pyochain/)
- [🗂️ API overview](https://outsquarecapital.github.io/pyochain/api/)
- [🔀 Migration guide from `sortedcontainers`](https://outsquarecapital.github.io/pyochain/sortedcontainers-migration/)
- [🤖 Documentation for agents](https://outsquarecapital.github.io/pyochain/llms.txt), or [all in one file](https://outsquarecapital.github.io/pyochain/llms-full.txt)
- [🐍 PyPI package](https://pypi.org/project/pyochain/)
- [🐙 GitHub repository](https://github.com/OutSquareCapital/pyochain)

## What's inside

### Sorted collections

[`SortedList`][pyochain.collections.sorted._list.SortedList], [`SortedSet`][pyochain.collections.sorted._set.SortedSet] and [`SortedDict`][pyochain.collections.sorted._dict.SortedDict] stay sorted whatever you add or remove.

```python
from pyochain.collections.sorted import SortedList

latencies = SortedList((120, 35, 80))
latencies.append(50)
assert latencies == (35, 50, 80, 120)

# How many requests took less than 100 ms?
assert latencies.bisect_left(100) == 3

# Drop the two fastest, then convert the others to seconds
del latencies[:2]
assert latencies.iter().map(lambda ms: ms / 1000).eq((0.08, 0.12))
```

They are a [thread-safe](https://outsquarecapital.github.io/pyochain/sortedcontainers-migration/#thread-safety) port of [`sortedcontainers`](https://github.com/grantjenks/python-sortedcontainers).

### Missing values and errors

A value that may be missing is an [`Option`][pyochain.option.OptionType], and an operation that may fail returns a [`Result`][pyochain.result.ResultType].

Exhaustive pattern matching is fully supported by type checkers.

```python
from pyochain.builtins import Dict
from pyochain.result import Err, Ok, Result

config = Dict(host="localhost", port="80a")


def parse_port(raw: str) -> Result[int, str]:
    return Ok(int(raw)) if raw.isdigit() else Err(f"invalid port: {raw}")


assert config.get_item("user").unwrap_or("guest") == "guest"

match config.get_item("port").ok_or("missing port").and_then(parse_port):
    case Ok(port):
        message = f"listening on {port}"
    case Err(reason):
        message = reason

assert message == "invalid port: 80a"
```

### Iterators

Call [`iter`][pyochain.abc._iterable.PyoIterable.iter] on any `pyochain` collection, or wrap any other iterable with [`iterator.from_iter`][pyochain.iterator.from_iter].

You then get [`itertools`](https://docs.python.org/3/library/itertools.html), many functions of [`more-itertools`](https://github.com/more-itertools/more-itertools) and [`toolz`](https://github.com/pytoolz/toolz), and most of Rust's [`Iterator`](https://doc.rust-lang.org/std/iter/trait.Iterator.html) as [methods][pyochain.abc._iterator.PyoIterator].

They are lazy: no intermediate collection is created between two steps.

```python
from pyochain.builtins import Seq
from pyochain import iterator


def average(steps: Seq[int]) -> float:
    return steps.iter().sum() / steps.len()


week = Seq(4000, 8000, 12000, 10000)

# Average of the days with more than 5000 steps
assert week.iter().filter(lambda day: day > 5000).collect(Seq).pipe(average) == 10000

# Difference between each day and the previous one
assert (
    week
    .iter()
    .pairwise()
    .map_star(lambda before, after: after - before)
    .eq((4000, 4000, -2000))
)

# The first 3 odd squares, from an infinite iterator
assert (
    iterator
    .from_count(1)
    .map(lambda x: x**2)
    .filter(lambda x: x % 2 == 1)
    .take(3)
    .eq((1, 9, 25))
)
```

### Built-in Collections

Each built-in collection has an [equivalent](https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/) with more methods, which works with the rest of the library.

```python
from pyochain.builtins import Dict, Vec

stock = Dict(apples=3, bread=0)

# `try_insert` returns an `Err` if the key already exists
assert stock.try_insert("milk", 2).is_ok()
assert stock.try_insert("bread", 5).is_err()

quantities = stock.values().iter().collect(Vec)
quantities.retain(lambda quantity: quantity > 0)
assert quantities == Vec(3, 2)

# `then` returns `NONE` if the collection is empty
assert quantities.then(lambda data: data.iter().max()).unwrap_or(0) == 3
assert Vec[int]().then(lambda data: data.iter().max()).unwrap_or(0) == 0
```

### ABCs

[`pyochain.abc`](https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/) has an equivalent for each [collection ABC](https://docs.python.org/3/library/collections.abc.html#collections-abstract-base-classes) of the standard library: [`PyoSequence`][pyochain.abc._sequences.PyoSequence] for `Sequence`, [`PyoMutableMapping`][pyochain.abc._mappings.PyoMutableMapping] for `MutableMapping`, etc.

They require the same methods, and provide more of them: [`first`][pyochain.abc._sequences.PyoSequence.first], [`last`][pyochain.abc._sequences.PyoSequence.last] and [`get`][pyochain.abc._sequences.PyoSequence.get] on sequences, [`try_insert`][pyochain.abc._mappings.PyoMutableMapping.try_insert] on mutable mappings, and all the [iterator methods][pyochain.abc._iterator.PyoIterator] with [`iter`][pyochain.abc._iterable.PyoIterable.iter].

All `pyochain` collections implement them.

A function that takes a `PyoSequence` accepts a `Vec`, a `Seq`, a `SortedList`, or your own class:

```python
from collections.abc import Sequence
from dataclasses import dataclass

from pyochain.builtins import Seq
from pyochain.option import Some
from pyochain.abc import PyoSequence


@dataclass(slots=True)
class Zoo(PyoSequence[str]):
    animals: Seq[str]

    def __len__(self) -> int:
        return self.animals.len()

    def __getitem__(self, index: int) -> str:
        return self.animals[index]


zoo = Zoo(Seq("lion", "panda", "penguin"))
assert zoo.first() == "lion"
assert zoo.get(10).is_none()
assert zoo.iter().find(lambda animal: animal.startswith("p")) == Some("panda")

# It works wherever a standard `Sequence` is expected
assert isinstance(zoo, Sequence)
```

### And much more

[Heaps][pyochain.collections._heap.Heap], a [deque][pyochain.collections._deque.Deque], a [counter][pyochain.collections._counter.PyoCounter], a [set that remembers its insertion order][pyochain.collections._stableset.StableSet], [slices without copy][pyochain.collections._sliceview.SliceView]...

See the [API overview](https://outsquarecapital.github.io/pyochain/api/) for the full list.

## Why pyochain?

### 🔥 Fast

Being fully implemented in Rust, `pyochain` is by construction much faster than equivalent pure Python libraries.

A few examples:

#### SortedList operations

[`SortedList`][pyochain.collections.sorted._list.SortedList] is [**5x to 18x** faster](https://outsquarecapital.github.io/pyochain/sortedcontainers-migration/#performance) than [`sortedcontainers`](https://github.com/grantjenks/python-sortedcontainers) for indexing, and up to **336x** faster for deleting small slices.

#### Iterator methods

On 10k items, [`arg_max`][pyochain.abc._iterator.PyoIterator.arg_max] and [`arg_min`][pyochain.abc._iterator.PyoIterator.arg_min] are **4.2x** faster than the algorithm of their [`more-itertools` equivalents](https://more-itertools.readthedocs.io/en/stable/api.html#more_itertools.argmax).

#### Cheap operations

When an operation does very little work, most of its cost is the method call and the creation of the returned object.

Both are cheaper in Rust. Compared to the previous version, written in Python:

- Wrapping an iterable with [`Iter`][pyochain.iterator.Iter] is **1.9x** faster.
- Going from a `Result` to an iterator with [`iter`][pyochain.result.ResultType.iter] is more than **5x** faster.

---

`pyochain` was also ranked first in [a comparison of fluent iterator libraries](https://www.reddit.com/r/Python/comments/1rj3ct7/a_comparison_of_rustlike_fluent_iterator_libraries/), when its iterators were still mostly written in Python.

### 🛡️ Fully typed

`pyochain` is part of [`mypy_primer`](https://github.com/hauntsaninja/mypy_primer), the set of projects that type checkers test their own changes against.

It also has [its own typing tests](https://github.com/OutSquareCapital/pyochain/tree/master/tests/test_typing).

Some methods are more precisely typed than their standard library equivalent: [`map_star`][pyochain.abc._iterator.PyoIterator.map_star] checks the arguments of the function, unlike [`itertools.starmap`](https://docs.python.org/3/library/itertools.html#itertools.starmap).

### 🧩 Fluent API

The design of the `pyochain` API is inspired by Rust's [`Iterator`](https://doc.rust-lang.org/std/iter/trait.Iterator.html) and [`Option`](https://doc.rust-lang.org/std/option/enum.Option.html) types.

Method chaining lets you read your code from top to bottom, left to right, without the noise of intermediate variables.

Coming back to your code 6 months later is much easier when it reads like English.

### 🧪 Exhaustively tested

`pyochain` maintains a test suite with **more than 2700 unit tests**, either "crafted in-house", or directly ported from [the test suites of CPython and the reference libraries](https://github.com/OutSquareCapital/pyochain/tree/master/tests/test_extern).

Even the examples on this page are part of the tests, thanks to a [dedicated pytest plugin](https://github.com/OutSquareCapital/pytest-docflex).

## Before you adopt it

- **The API is not stable yet.** Until 1.0, expect breaking changes between releases. They are listed in the [changelogs](https://github.com/OutSquareCapital/pyochain/tree/master/docs/changelogs).
- **Python 3.13 or later is required.** Wheels are provided for Linux, Windows and macOS, including free-threaded builds from 3.14.

## Contributing

Contributors are welcome!

The [contributing guide](https://github.com/OutSquareCapital/pyochain/blob/master/CONTRIBUTING.md) explains how to set up the project.

## Credits

- The sorted collections are adapted from [`sortedcontainers`](https://github.com/grantjenks/python-sortedcontainers), by Grant Jenks.
- Many iterator methods come from [`itertools`](https://docs.python.org/3/library/itertools.html), [`more-itertools`](https://github.com/more-itertools/more-itertools), [`cytoolz`](https://github.com/pytoolz/cytoolz) and Rust's [`Iterator`](https://doc.rust-lang.org/std/iter/trait.Iterator.html).
- [PyO3](https://pyo3.rs/) makes the Rust implementation possible.
- [Polars](https://www.pola.rs/) and Rust language design inspired the method chaining (fluent API) design choices.

## Star History

<a href="https://www.star-history.com/?repos=outsquarecapital%2Fpyochain&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=outsquarecapital/pyochain&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=outsquarecapital/pyochain&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=outsquarecapital/pyochain&type=date&legend=top-left" />
 </picture>
</a>
<!-- --8<-- [end:content] -->

[pyochain.abc._iterable.PyoIterable.iter]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterable/#pyochain.abc._iterable.PyoIterable.iter
[pyochain.abc._iterator.PyoIterator]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/#pyochain.abc._iterator.PyoIterator
[pyochain.abc._iterator.PyoIterator.arg_max]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/#pyochain.abc._iterator.PyoIterator.arg_max
[pyochain.abc._iterator.PyoIterator.arg_min]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/#pyochain.abc._iterator.PyoIterator.arg_min
[pyochain.abc._iterator.PyoIterator.map_star]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/#pyochain.abc._iterator.PyoIterator.map_star
[pyochain.abc._mappings.PyoMutableMapping]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_mappings/#pyochain.abc._mappings.PyoMutableMapping
[pyochain.abc._mappings.PyoMutableMapping.try_insert]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_mappings/#pyochain.abc._mappings.PyoMutableMapping.try_insert
[pyochain.abc._sequences.PyoSequence]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_sequences/#pyochain.abc._sequences.PyoSequence
[pyochain.abc._sequences.PyoSequence.first]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_sequences/#pyochain.abc._sequences.PyoSequence.first
[pyochain.abc._sequences.PyoSequence.get]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_sequences/#pyochain.abc._sequences.PyoSequence.get
[pyochain.abc._sequences.PyoSequence.last]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_sequences/#pyochain.abc._sequences.PyoSequence.last
[pyochain.collections._counter.PyoCounter]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/_counter/#pyochain.collections._counter.PyoCounter
[pyochain.collections._deque.Deque]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/_deque/#pyochain.collections._deque.Deque
[pyochain.collections._heap.Heap]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/_heap/#pyochain.collections._heap.Heap
[pyochain.collections.sorted._dict.SortedDict]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_dict/#pyochain.collections.sorted._dict.SortedDict
[pyochain.collections.sorted._list.SortedList]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_list/#pyochain.collections.sorted._list.SortedList
[pyochain.collections.sorted._set.SortedSet]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_set/#pyochain.collections.sorted._set.SortedSet
[pyochain.collections._stableset.StableSet]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/_stableset/#pyochain.collections._stableset.StableSet
[pyochain.iterator.Iter]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/iterator/#pyochain.iterator.Iter
[pyochain.iterator.from_iter]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/iterator/#pyochain.iterator.from_iter
[pyochain.collections._sliceview.SliceView]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/_sliceview/#pyochain.collections._sliceview.SliceView
[pyochain.option.OptionType]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/option/#pyochain.option.OptionType
[pyochain.result.ResultType]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/result/#pyochain.result.ResultType
[pyochain.result.ResultType.iter]: https://outsquarecapital.github.io/pyochain/autoapi/pyochain/result/#pyochain.result.ResultType.iter
