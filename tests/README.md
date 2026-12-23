# Pyochain test suite

The [external tests](tests\external) are direct ports from reference implementations (`sortedcontainers`, `CPython` test suite, etc...)

The [typing tests](tests\test_typing) are designed to test the type hints of the library across different type checkers (ATM `pyrefly`, `ty`, and `basedpyright`), for edge cases. They are prefixed with `check_` instead of `test_` to avoid being picked up by `pytest` and run as unit tests. They are run implicitly by the CI itself when type checking the project.

Note that at the time of writing, only `basedpyright` is able to run the tests successfully.

## Implementation notes

### External tests

Those should stay as close to the original implementation as possible.

I let myself (the author library) discretion to make abstraction changes, but the main goal is to keep it in sync with the original implementation as easily as possible.

### Typing tests

We aim to add the least possible amount of code there, since this is basically "dead code".

As a TODO note, we could aim to actually enforce behavior here, and progressively migrate the "typing checks" in the main test suite.

### Code duplication

We aim to avoid code duplication as much as possible.

Some tests were written a long time ago, and the external tests, by their nature, are often on the opposite side of what we want to do in terms of code duplication.

However, as a rough guideline:

| Question                                                                       | Tool                               |
| ------------------------------------------------------------------------------ | ---------------------------------- |
| Which behavior is tested?                                                      | The name of the test function      |
| Which values always go together (e.g. a method and its expected equivalent)?   | A dataclass                        |
| Which values vary independently (e.g. the tested collection and its argument)? | Separate `pytest.mark.parametrize` |
| Is the same `assert` repeated across tests?                                    | A method of the dataclass          |

Reused parametrization values should be kept in a constant or, if cheap to compute, in a free function, and be reused across tests.
