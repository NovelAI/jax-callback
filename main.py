import jax
import jax.numpy as jnp
import jax.interpreters.mlir
import jax_callback_lib
print(jax_callback_lib)

def callback(cb_idx, arrays):
    print("Hello from JAX callback!")
    print(f"Callback index: {cb_idx}")
    print(f"Received {len(arrays)} arrays:")
    for i, arr in enumerate(arrays):
        print(f" Array {i}: shape={arr.shape} dtype={arr.dtype} device={arr.device}")
    # raise RuntimeError("Intentional error from callback")
    return arrays

jax_callback_lib.set_callback(callback)
print("Callback has been set.")
# jax_callback_lib.invoke_callback()
# print("Callback has been invoked.")

for name, cb in jax_callback_lib.get_ffi_registrations().items():
    jax.ffi.register_ffi_target(name, cb, platform='CUDA')

func = jax.ffi.ffi_call(
    'jax_cb_callback_fn', jax.ShapeDtypeStruct((3, 4), jnp.float32))
print(func(jnp.zeros((3,4), dtype=jnp.float32), cb_idx=0))