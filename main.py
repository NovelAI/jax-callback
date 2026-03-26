import jax
import jax.numpy as jnp
from jax_callback.callback import make_callback


# Simple callback that doubles each input array
@make_callback(
    name="my_callback",
    abstract_eval=lambda *args, **kwargs: tuple(args),
    platform="jax:cpu",
)
def my_callback(*arrays, scale=1):
    print(arrays)
    print(f"my_callback called with {len(arrays)} arrays, scale={scale}")
    for i, arr in enumerate(arrays):
        print(
            f"  Array {i}: shape={arr.shape} dtype={arr.dtype} device={getattr(arr, 'device', 'cpu')}"
        )
    return tuple(arr * scale for arr in arrays)


x = jnp.ones((3, 4), dtype=jnp.bfloat16)
result = my_callback(x, scale=2)
print("Result:", result)


@jax.jit
def func(x):
    return my_callback(x, scale=3)


hlo = func.lower(x).compile()
print(hlo.as_text())
print(hlo(x))


# Test sync mode (numpy arrays)
@make_callback(
    name="my_sync_callback",
    abstract_eval=lambda *args, **kwargs: tuple(args),
    platform="numpy",
)
def my_sync_callback(*arrays, msg="hello"):
    print(f"my_sync_callback called, msg={msg}")
    for i, arr in enumerate(arrays):
        print(
            f"  Array {i}: type={type(arr).__name__} shape={arr.shape} dtype={arr.dtype}"
        )
    return tuple(arr * 2 for arr in arrays)


y = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
sync_result = my_sync_callback(y, msg="This is a sync callback")
print("Sync result:", sync_result)
