# jax-callback

Call Python from inside `jax.jit`-compiled code via XLA FFI.

## What it provides

- **`make_callback`** — wrap a Python callable so it can be invoked from compiled JAX code. Pytree inputs/outputs are flattened automatically and validated against an `abstract_eval`. Supports `jax:cpu`, `jax:cuda`, and `numpy` platforms.

## Example

```python
from jax_callback.callback import make_callback

@make_callback(
    name="my_callback",
    abstract_eval=lambda *args, **kwargs: tuple(args),
    platform="jax:cpu",
)
def my_callback(*arrays, scale=1):
    return tuple(arr * scale for arr in arrays)
```

See [main.py](main.py) for full usage.

## Build

```
uv sync
```

Built with scikit-build-core + nanobind; requires JAX 0.8.2 and CUDA 12.
