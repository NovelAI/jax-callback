import jax
import jax.numpy as jnp
from jax_callback.callback import make_callback, general_callback


# Simple callback that doubles each input array
def my_callback(*arrays, scale=1):
    print(arrays)
    print(f"my_callback called with {len(arrays)} arrays, scale={scale}")
    for i, arr in enumerate(arrays):
        print(f"  Array {i}: shape={arr.shape} dtype={arr.dtype} device={getattr(arr, 'device', 'cpu')}")
    return tuple(arr * scale for arr in arrays)


cb = general_callback(
    name="my_callback",
    cb=my_callback,
    abstract_eval=lambda *args, **kwargs: tuple(args),
    sync=False,
)

x = jnp.ones((3, 4), dtype=jnp.bfloat16)
result = cb(x, scale=2)
print("Result:", result)

@jax.jit
def func(x):
    return cb(x, scale=3)
print(func.lower(x).compile().as_text())

# Test sync mode (numpy arrays)
def my_sync_callback(*arrays, msg="hello"):
    print(f"my_sync_callback called, msg={msg}")
    for i, arr in enumerate(arrays):
        print(f"  Array {i}: type={type(arr).__name__} shape={arr.shape} dtype={arr.dtype}")
    return tuple(arr * 2 for arr in arrays)


sync_cb = general_callback(
    name="my_sync_callback",
    cb=my_sync_callback,
    abstract_eval=lambda *args, **kwargs: tuple(args),
    sync=True,
)

y = jnp.array([1.0, 2.0, 3.0], dtype=jnp.bfloat16)
sync_result = sync_cb(y, msg="This is a sync callback")
print("Sync result:", sync_result)
