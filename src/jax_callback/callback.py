from functools import wraps
import base64
import pickle
from jax import Array
from typing import Callable, Any, overload, TypeVar, ParamSpec
import jax
import jax.interpreters.mlir
import jax.export
import jax_callback_lib
import hashlib
import redis
import functools


def register_callback(name: str, cb: Callable):
    """Register a callback by name in the C++ registry.

    If the name is already registered with the same callable (object identity), this is a no-op.
    If registered with a different callable, raises RuntimeError.
    """
    jax_callback_lib.register_callback(name, cb)

P = ParamSpec('P')
R = TypeVar('R')

@overload
def general_callback(cb: None = None, *, name: str, abstract_eval: Callable, sync: bool = False) -> Callable[[Callable[P, R]], Callable[P, R]]:
    ...
@overload
def general_callback(cb: Callable[P, R], *, name: str, abstract_eval: Callable, sync: bool = False) -> Callable[P, R]:
    ...


def general_callback(cb: Callable | None = None, *, name: str, abstract_eval: Callable, sync: bool = False):
    if cb is None:
        return lambda cb: general_callback(name=name, cb=cb, abstract_eval=abstract_eval, sync=sync)
    def impl(*arrays, _treedef: str, _out_abstract_b64: str, **kwargs):
        _treedef_bin: bytes = base64.b64decode(_treedef)
        treedef = pickle.loads(_treedef_bin)
        out_abstract = pickle.loads(base64.b64decode(_out_abstract_b64))
        in_args = jax.tree.unflatten(treedef, arrays)
        out = cb(*in_args, **kwargs)
        # check that the abstract eval matches the actual output
        actual_out_abstract = jax.eval_shape(lambda x: x, out)
        if not out_abstract == actual_out_abstract:
            raise RuntimeError(f"{name}: Output shape {actual_out_abstract} does not match declared shape {out_abstract}")
        return jax.tree.flatten(out)[0]
    register_callback(name, impl)

    @wraps(cb)
    def wrapper(*args, **kwargs):
        flat_args, treedef = jax.tree.flatten(args)
        treedef_bin = pickle.dumps(treedef)
        treedef_b64 = base64.b64encode(treedef_bin).decode('ascii')
        out_abstract = abstract_eval(*jax.eval_shape(lambda x:x, args), **kwargs)
        out_flat, out_treedef = jax.tree.flatten(out_abstract)
        out_abstract_b64 = base64.b64encode(pickle.dumps(out_abstract)).decode('ascii')
        attrs = dict(
            _treedef = treedef_b64,
            _out_abstract_b64 = out_abstract_b64,
            **kwargs
        )
        flat_out = list(jax.ffi.ffi_call(
            'jax_cb_callback_fn', out_flat,
            has_side_effect=True,
        )(*flat_args, callback_name=name, sync=sync, attrs=attrs))
        return jax.tree.unflatten(out_treedef, flat_out)
    return wrapper

def make_callback(
    name: str,
    cb: Callable,
    out_shapes: list[jax.ShapeDtypeStruct],
    sync: bool = False,
    **static_kwargs,
) -> Callable[[list[Array]], list[Array]]:
    """Register a callback and return a function that invokes it via JAX FFI.

    Args:
        name: Unique name for this callback in the C++ registry.
        cb: Python callable. Called with (*args, **static_kwargs).
              If sync=False, args are JAX arrays (on GPU).
              If sync=True, args are numpy arrays (on CPU).
        out_shapes: List of ShapeDtypeStruct describing the outputs.
        sync: If True, cudaStreamSynchronize is called and args are copied to CPU
              as numpy arrays. Returns should also be numpy arrays.
        **static_kwargs: Arbitrary keyword arguments passed through FFI as attributes.
    """
    register_callback(name, cb)
    def call(arrays: list[Array]) -> list[Array]:
        return list(jax.ffi.ffi_call(
            'jax_cb_callback_fn', out_shapes
        )(*arrays, callback_name=name, sync=sync, attrs=static_kwargs))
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


# Register FFI targets
for name, cb in jax_callback_lib.get_ffi_registrations().items():
    jax.ffi.register_ffi_target(name, cb, platform='CUDA')
