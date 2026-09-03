import base64
import pickle
from collections.abc import Callable
from functools import wraps
from typing import ParamSpec, TypeVar, overload

import jax
import jax.numpy as jnp
import jax_callback_lib

P = ParamSpec("P")
R = TypeVar("R")

_BF16 = jnp.dtype(jnp.bfloat16)


def _reject_unsupported_dtypes(name: str, platform: str, in_flat, out_flat):
    """Raise a legible error for (platform, dtype) combinations the FFI handler
    cannot service. ``numpy`` wraps host buffers as NumPy arrays, but NumPy has
    no native bfloat16, so the zero-copy wrap fails deep inside the C++ handler
    with an opaque "Unable to avoid copy" message. Catch it here instead."""
    if platform != "numpy":
        return
    for kind, leaves in (("input", in_flat), ("output", out_flat)):
        for leaf in leaves:
            if jnp.dtype(leaf.dtype) == _BF16:
                raise ValueError(
                    f"{name}: platform 'numpy' does not support bfloat16 "
                    f"({kind} array): NumPy has no native bfloat16 dtype. "
                    f"Use platform 'jax:cpu' or 'jax:cuda' instead."
                )


def register_callback(name: str, cb: Callable):
    """Register a callback by name in the C++ registry.

    If the name is already registered with the same callable (object identity), this is a no-op.
    If registered with a different callable, raises RuntimeError.
    """
    jax_callback_lib.register_callback(name, cb)


@overload
def make_callback(
    cb: None = None,
    *,
    name: str,
    abstract_eval: Callable,
    platform: str = "jax:cpu",
    has_side_effect: bool = False,
) -> Callable[[Callable[P, R]], Callable[P, R]]: ...
@overload
def make_callback(
    cb: Callable[P, R],
    *,
    name: str,
    abstract_eval: Callable,
    platform: str = "jax:cpu",
    has_side_effect: bool = False,
) -> Callable[P, R]: ...


def make_callback(
    cb: Callable | None = None,
    *,
    name: str,
    abstract_eval: Callable,
    platform: str = "jax:cpu",
    has_side_effect: bool = False,
):
    """Create a callback that can be used in JAX-compiled code.

    Wraps a Python callable so it can be invoked from within ``jax.jit``-compiled
    functions via the FFI. The callback is registered by *name* in a C++ registry
    and called through ``jax.ffi.ffi_call`` at runtime. Input/output pytrees are
    automatically flattened and unflattened, and the actual output shape is
    validated against the declared ``abstract_eval`` at call time.

    Can be used directly or as a decorator::

        # Direct usage
        my_fn = make_callback(my_fn, name="my_fn", abstract_eval=my_abstract_eval)

        # Decorator usage
        @make_callback(name="my_fn", abstract_eval=my_abstract_eval)
        def my_fn(x):
            ...

    Args:
        cb: The Python callable to wrap. If ``None``, returns a decorator that
            accepts the callable (enabling the ``@make_callback(...)`` syntax).
        name: Unique name used to register the callback in the C++ FFI registry.
            Must not already be registered to a different callable.
        abstract_eval: A function with the same signature as *cb* that returns
            a pytree of ``jax.ShapeDtypeStruct`` describing the expected output
            shapes and dtypes. Used to determine output buffers before the
            callback executes.
        platform: Controls how GPU buffers are presented to the Python callback
            and how results are copied back. Valid values:

            - ``"jax:cuda"`` — pass buffers as JAX arrays on the CUDA device
              (zero-copy). Results are copied device-to-device.
            - ``"jax:cpu"`` (default) — copy buffers to host and pass as JAX
              CPU arrays. Results are copied host-to-device.
            - ``"numpy"`` — copy buffers to host and pass as NumPy arrays.
              Results are copied host-to-device.
        has_side_effect: If ``True``, marks the FFI call as having side effects,
            preventing XLA from eliminating or reordering it.

    Returns:
        A wrapper with the same signature as *cb* that can be called inside
        ``jax.jit``-compiled code. Positional inputs are considered as pytrees,
        keyword arguments are passed as xla attributes.

    Raises:
        RuntimeError: If *name* is already registered to a different callable.
        ValueError: If the actual output shape/dtype does not match
            *abstract_eval* at runtime.
    """
    if cb is None:
        return lambda cb: make_callback(
            name=name,
            cb=cb,
            abstract_eval=abstract_eval,
            platform=platform,
            has_side_effect=has_side_effect,
        )

    def impl(*arrays, _treedef_b64: str, _out_abstract_b64: str, **kwargs):
        treedef = pickle.loads(base64.b64decode(_treedef_b64))
        out_abstract = pickle.loads(base64.b64decode(_out_abstract_b64))
        in_args = jax.tree.unflatten(treedef, arrays)
        out = cb(*in_args, **kwargs)
        # check that the abstract eval matches the actual output
        actual_out_abstract = jax.eval_shape(lambda x: x, out)
        if out_abstract != actual_out_abstract:
            raise ValueError(
                f"{name}: Output shape {actual_out_abstract} does not match declared shape {out_abstract}"
            )
        return jax.tree.flatten(out)[0]

    register_callback(name, impl)

    @wraps(cb)
    def wrapper(*args, **kwargs):
        flat_args, treedef = jax.tree.flatten(args)
        treedef_bin = pickle.dumps(treedef)
        treedef_b64 = base64.b64encode(treedef_bin).decode("ascii")
        out_abstract = abstract_eval(*jax.eval_shape(lambda x: x, args), **kwargs)
        out_flat, out_treedef = jax.tree.flatten(out_abstract)
        _reject_unsupported_dtypes(name, platform, flat_args, out_flat)
        out_abstract_b64 = base64.b64encode(pickle.dumps(out_abstract)).decode("ascii")
        attrs = dict(
            _treedef_b64=treedef_b64, _out_abstract_b64=out_abstract_b64, **kwargs
        )
        flat_out = list(
            jax.ffi.ffi_call(
                "jax_cb_callback_fn",
                out_flat,
                has_side_effect=has_side_effect,
            )(*flat_args, callback_name=name, platform=platform, attrs=attrs)
        )
        return jax.tree.unflatten(out_treedef, flat_out)

    return wrapper


# Register FFI targets
for name, cb in jax_callback_lib.get_ffi_registrations().items():
    jax.ffi.register_ffi_target(name, cb, platform="CUDA")
