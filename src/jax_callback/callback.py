import dataclasses
from jax import Array
from typing import Callable, Any
import jax
import jax.numpy as jnp
import jax.interpreters.mlir
import jax.export
import jax_callback_lib
import hashlib
import redis
import functools

class Registry:
    callbacks: dict[int, Callable]
    next_idx: int
    def __init__(self):
        self.callbacks = {}
        self.next_idx = 1
    def register(self, cb: Callable) -> int:
        idx = self.next_idx
        self.callbacks[idx] = cb
        self.next_idx += 1
        return idx
    def get(self, idx: int) -> Callable:
        cb_ref = self.callbacks.get(idx)
        if cb_ref is None:
            raise ValueError(f"No callback registered for index {idx}")
        return cb_ref
_registry = Registry()

def make_callback(cb: Callable[[list[Array]], list[Array]], out_shapes: list[jax.ShapeDtypeStruct]) -> Callable[[list[Array]], list[Array]]:
    idx = _registry.register(cb)
    def call(arrays: list[Array]) -> list[Array]:
        return list(jax.ffi.ffi_call(
            'jax_cb_callback_fn', out_shapes)(*arrays, cb_idx=idx))
    return call

def make_cb_flat(cb, in_treedef):
    def _flat(flat_args):
        args, kwargs = jax.tree.unflatten(in_treedef, flat_args)
        out = cb(*args, **kwargs)
        return jax.tree.flatten(out)[0]
    return _flat

class GraphWrapped:
    cb: Callable
    inst: dict[tuple[tuple[jax.ShapeDtypeStruct], jax.tree_util.PyTreeDef], 
                tuple[Callable, jax.tree_util.PyTreeDef]]
    def __init__(self, cb: Callable):
        self.cb = cb
        self.inst = {}
        functools.update_wrapper(self, cb)
    def __call__(self, *args, **kwargs):
        flat_args, in_treedef = jax.tree.flatten((args, kwargs))
        in_shapes = tuple(jax.eval_shape(lambda x: x, flat_args))
        key = (in_shapes, in_treedef)
        if key not in self.inst:
            out_shapes, out_tree_def = jax.tree.flatten(jax.eval_shape(self.cb, *args, **kwargs))
            cb_flat = make_cb_flat(self.cb, in_treedef)
            self.inst[key] = (make_callback(cb_flat, out_shapes), out_tree_def)
        cb, out_tree_def = self.inst[key]
        out_flat = cb(flat_args)
        return jax.tree.unflatten(out_tree_def, out_flat)

cache = redis.Redis(host='localhost', port=6379)

def fingerprint(item: Any):
    hasher = hashlib.sha256()
    hasher.update(repr(item).encode('utf-8'))
    return hasher.hexdigest()

class GraphJitWrapped:
    cb: Callable
    inst: dict[tuple[tuple[jax.ShapeDtypeStruct], jax.tree_util.PyTreeDef], 
                tuple[Callable, jax.tree_util.PyTreeDef]]
    cache_key: str
    export_kwargs: dict[str, Any]
    def __init__(self, cb: Callable, cache_key: str = '', **export_kwargs):
        self.cb = cb
        self.inst = {}
        self.cache_key = cache_key
        self.export_kwargs = export_kwargs
    def __get__(self, instance, owner):
        return functools.partial(self.__call__, instance)
    def __call__(self, *args, **kwargs):
        flat_args, in_treedef = jax.tree.flatten((args, kwargs))
        in_shapes = tuple(jax.eval_shape(lambda x: x, flat_args))
        key = fingerprint((in_shapes, in_treedef))
        if key not in self.inst:
            out_shapes, out_tree_def = jax.tree.flatten(jax.eval_shape(self.cb, *args, **kwargs))
            if self.cache_key:
                lookup = cache.get(f'jax:graphjitwrapped:{self.cache_key}:{key}')
                if lookup:
                    print("Cache hit for key:", key)
                    exported = jax.export.deserialize(lookup)
                else:
                    cb_flat = jax.jit(make_cb_flat(self.cb, in_treedef))
                    exported: jax.export.Exported = jax.export.export(cb_flat, **self.export_kwargs)(flat_args)
                    print("Exported function:", exported)
                    serialized = exported.serialize()
                    cache.set(f'jax:graphjitwrapped:{self.cache_key}:{key}', bytes(serialized))
            else:
                cb_flat = jax.jit(make_cb_flat(self.cb, in_treedef))
                exported: jax.export.Exported = jax.export.export(cb_flat)(flat_args)
                print("Exported function:", exported)
            self.inst[key] = (make_callback(exported.call, out_shapes), out_tree_def)
        cb, out_tree_def = self.inst[key]
        out_flat = cb(flat_args)
        return jax.tree.unflatten(out_tree_def, out_flat)


def _c_callback(cb_idx, arrays):
    print("Hello from JAX callback!")
    print(f"Callback index: {cb_idx}")
    print(f"Received {len(arrays)} arrays:")
    for i, arr in enumerate(arrays):
        print(f" Array {i}: shape={arr.shape} dtype={arr.dtype} device={arr.device}")
    # raise RuntimeError("Intentional error from callback")
    return _registry.get(cb_idx)(arrays)

jax_callback_lib.set_callback(_c_callback)
print("Callback has been set.")
# jax_callback_lib.invoke_callback()
# print("Callback has been invoked.")

for name, cb in jax_callback_lib.get_ffi_registrations().items():
    jax.ffi.register_ffi_target(name, cb, platform='CUDA')

# func = jax.ffi.ffi_call(
#     'jax_cb_callback_fn', jax.ShapeDtypeStruct((3, 4), jnp.float32))
# print(func(jnp.zeros((3,4), dtype=jnp.float32), cb_idx=0))

# def fn(x):
#     for i in range(10):
#         x = x + x
#     return x

@jax.tree_util.register_dataclass
@dataclasses.dataclass
class Foo:
    val: int
    @GraphJitWrapped
    def __call__(self, x):
        return x + self.val

print(Foo(5)(jnp.array([1,2,3])))
# print(GraphJitWrapped(fn, 'x10')(jnp.array([1,2,3])))
