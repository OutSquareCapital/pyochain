# pyochain-prelude

Makes the most used [`pyochain`](https://github.com/OutSquareCapital/pyochain) names available everywhere, without imports.

Install it with the `prelude` extra of `pyochain`:

```bash
uv add "pyochain[prelude]"
```

If you use `ruff`, disable `F821` (`undefined-name`), which type checkers already cover:

```toml
[tool.ruff.lint]
extend-ignore = ["F821"]
```

This affects the whole environment: only use it for applications, scripts and notebooks, not for libraries.
