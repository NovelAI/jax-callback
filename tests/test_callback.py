"""End-to-end tests for the FFI callback and the pinned-host caching allocator.

These exercise every path through ``csrc/jax_callback_lib.cpp`` and
``csrc/pinned_pool.h``:

* the three platforms — ``jax:cuda`` (zero-copy / D2D), ``jax:cpu`` and
  ``numpy`` (D2H into pinned pool buffers, then H2D for outputs);
* every dtype handled by ``xla_dtype_to_dlpack``;
* pytree flattening and multi-buffer calls;
* attribute (kwarg) marshalling — scalar / string / nested-dict;
* pinned-pool behaviour: reuse across calls, multiple power-of-two buckets,
  and blocks that outlive the callback (delayed return-to-pool);
* the registry's duplicate-name semantics;
* the output-shape validation error path;
* concurrent invocation (the pool mutex).

The pool is an internal C++ detail with no Python introspection, so its
correctness is asserted indirectly: every code path must keep producing the
right bytes across many calls of varying sizes and lifetimes.
"""

import gc
import itertools
import threading
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_callback.callback import make_callback, register_callback


# Platforms that copy device buffers to pinned host memory (the pool path).
HOST_PLATFORMS = ["jax:cpu", "numpy"]
ALL_PLATFORMS = ["jax:cuda", *HOST_PLATFORMS]

_counter = itertools.count()


def unique_name(prefix="cb"):
    """make_callback registers a fresh closure each call, so names must be unique
    across the whole process to avoid the registry's duplicate-name rejection."""
    return f"{prefix}_{next(_counter)}"


def run(platform, cb, abstract_eval, args, kwargs=None, jit=True):
    """Wrap ``cb`` as a callback and invoke it once.

    kwargs are baked into a closure rather than passed across the jit boundary,
    since the callback treats them as static FFI attributes (not traced args).
    """
    kwargs = kwargs or {}
    f = make_callback(
        cb, name=unique_name(), abstract_eval=abstract_eval, platform=platform
    )
    if jit:
        return jax.jit(lambda *a: f(*a, **kwargs))(*args)
    return f(*args, **kwargs)


# --------------------------------------------------------------------------- #
# dtype coverage
# --------------------------------------------------------------------------- #

# Every dtype in xla_dtype_to_dlpack. float64/int64/uint64/complex128 require
# the x64 mode enabled in conftest.
DTYPES = [
    jnp.bool_,
    jnp.int8,
    jnp.int16,
    jnp.int32,
    jnp.int64,
    jnp.uint8,
    jnp.uint16,
    jnp.uint32,
    jnp.uint64,
    jnp.float16,
    jnp.float32,
    jnp.float64,
    jnp.bfloat16,
    jnp.complex64,
    jnp.complex128,
]


def sample(dtype, n=7):
    """A deterministic array of ``dtype`` whose values survive a byte-exact
    round trip (small integers, representable exactly in every float)."""
    dt = jnp.dtype(dtype)
    if dt == jnp.dtype(jnp.bool_):
        return jnp.array([i % 2 == 0 for i in range(n)], dtype=dtype)
    if jnp.issubdtype(dt, jnp.complexfloating):
        base = jnp.arange(n)
        return (base + 1j * (base + 1)).astype(dtype)
    return jnp.arange(n, dtype=dtype)


@pytest.mark.parametrize("platform", ALL_PLATFORMS)
@pytest.mark.parametrize("dtype", DTYPES, ids=[jnp.dtype(d).name for d in DTYPES])
def test_identity_roundtrip(platform, dtype):
    """Identity callback: validates the copy direction and dtype handling for
    every (platform, dtype) pair. A correct round trip means D2H+H2D (or D2D)
    preserved the bytes and xla_dtype_to_dlpack mapped the dtype correctly."""
    if platform == "numpy" and jnp.dtype(dtype) == jnp.dtype(jnp.bfloat16):
        # Unsupported combination; covered explicitly by test_numpy_rejects_bfloat16.
        pytest.skip("numpy has no native bfloat16 (rejected in the Python layer)")
    x = sample(dtype)

    def cb(a):
        # The array handed to the callback must reflect the input exactly.
        return a

    out = run(platform, cb, lambda a: a, (x,))
    np.testing.assert_array_equal(np.asarray(out), np.asarray(x))
    assert jnp.dtype(out.dtype) == jnp.dtype(dtype)


@pytest.mark.parametrize("platform", ALL_PLATFORMS)
def test_compute_in_callback(platform):
    """The callback performs real work and returns a new array."""
    x = jnp.arange(16, dtype=jnp.float32)

    def cb(a):
        return a * 2.0 + 1.0

    out = run(platform, cb, lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), (x,))
    np.testing.assert_allclose(np.asarray(out), np.asarray(x) * 2.0 + 1.0)


@pytest.mark.parametrize("platform", ALL_PLATFORMS)
@pytest.mark.parametrize("jit", [True, False], ids=["jit", "eager"])
def test_jit_and_eager(platform, jit):
    """Both the jitted and eager dispatch paths go through ffi_call."""
    x = jnp.arange(5, dtype=jnp.float32)
    out = run(platform, lambda a: a + 1, lambda a: a, (x,), jit=jit)
    np.testing.assert_allclose(np.asarray(out), np.asarray(x) + 1)


# --------------------------------------------------------------------------- #
# pytrees / multiple buffers
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("platform", ALL_PLATFORMS)
def test_multiple_positional_args(platform):
    """Several positional arrays -> several host buffers in one call."""
    a = jnp.arange(4, dtype=jnp.float32)
    b = jnp.arange(4, dtype=jnp.int32) + 10
    c = jnp.arange(4, dtype=jnp.float64) - 3

    def cb(x, y, z):
        return x, y, z

    out = run(platform, cb, lambda x, y, z: (x, y, z), (a, b, c))
    np.testing.assert_array_equal(np.asarray(out[0]), np.asarray(a))
    np.testing.assert_array_equal(np.asarray(out[1]), np.asarray(b))
    np.testing.assert_array_equal(np.asarray(out[2]), np.asarray(c))


@pytest.mark.parametrize("platform", ALL_PLATFORMS)
def test_pytree_structure_preserved(platform):
    """A nested pytree argument is flattened to buffers and reconstructed."""
    arg = {"u": jnp.arange(3, dtype=jnp.float32), "v": (jnp.arange(2, dtype=jnp.int64),)}

    def cb(d):
        return {"u": d["u"] * 2, "v": (d["v"][0] + 1,)}

    # Output shapes/dtypes match the input structure, so abstract_eval is identity.
    out = run(platform, cb, lambda d: d, (arg,))
    np.testing.assert_allclose(np.asarray(out["u"]), np.asarray(arg["u"]) * 2)
    np.testing.assert_array_equal(np.asarray(out["v"][0]), np.asarray(arg["v"][0]) + 1)


# --------------------------------------------------------------------------- #
# attribute (kwarg) marshalling
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("platform", ALL_PLATFORMS)
def test_scalar_and_string_attrs(platform):
    """Scalar (int/float/bool) and string kwargs reach the callback intact,
    exercising scalar_to_python and the STRING attr branch."""
    x = jnp.arange(8, dtype=jnp.float32)
    seen = {}

    def cb(a, *, scale, ratio, flag, msg):
        seen.update(scale=scale, ratio=ratio, flag=flag, msg=msg)
        return a * scale

    out = run(
        platform,
        cb,
        lambda a, **k: a,
        (x,),
        kwargs=dict(scale=3, ratio=0.5, flag=True, msg="hello"),
    )
    np.testing.assert_allclose(np.asarray(out), np.asarray(x) * 3)
    assert seen["scale"] == 3
    assert seen["ratio"] == pytest.approx(0.5)
    assert seen["flag"] is True
    assert seen["msg"] == "hello"


class FrozenDict(dict):
    """A hashable dict. As of JAX v0.7 FFI attributes must be hashable, so a
    plain dict is rejected; a hashable mapping reaches the handler, which
    reconstructs it (recursively) via the DICTIONARY attr branch."""

    def __hash__(self):
        return hash(tuple(sorted((k, id(v) if isinstance(v, dict) else v)
                                 for k, v in self.items())))


@pytest.mark.parametrize("platform", ALL_PLATFORMS)
def test_nested_dict_attr(platform):
    """A (hashable) dict-valued attribute exercises the recursive DICTIONARY
    branch of dict_from_raw_attrs."""
    x = jnp.arange(4, dtype=jnp.float32)
    seen = {}

    def cb(a, *, cfg):
        seen["cfg"] = cfg
        return a + cfg["bias"]

    out = run(
        platform,
        cb,
        lambda a, **k: a,
        (x,),
        kwargs=dict(cfg=FrozenDict(bias=2, inner=FrozenDict(name="k"))),
    )
    np.testing.assert_allclose(np.asarray(out), np.asarray(x) + 2)
    # Reconstructed by the C++ handler as plain (nested) dicts.
    assert seen["cfg"] == {"bias": 2, "inner": {"name": "k"}}


# --------------------------------------------------------------------------- #
# pinned pool: reuse, bucketing, lifetime
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("platform", HOST_PLATFORMS)
def test_pool_reuse_same_shape(platform):
    """Many calls of the same shape recycle blocks from one bucket. Each result
    must still be correct (no stale data from a recycled buffer)."""
    f = make_callback(
        lambda a: a + 1, name=unique_name(), abstract_eval=lambda a: a, platform=platform
    )
    jf = jax.jit(f)
    for i in range(64):
        x = jnp.full((257,), float(i), dtype=jnp.float32)
        out = jf(x)
        np.testing.assert_allclose(np.asarray(out), np.full((257,), float(i) + 1))


@pytest.mark.parametrize("platform", HOST_PLATFORMS)
def test_pool_varied_sizes(platform):
    """Sizes straddling power-of-two boundaries land in different buckets;
    interleaving them stresses bucket selection and reuse."""
    f = make_callback(
        lambda a: a * 2, name=unique_name(), abstract_eval=lambda a: a, platform=platform
    )
    jf = jax.jit(f)
    sizes = [1, 2, 31, 32, 33, 63, 64, 65, 255, 256, 257, 1000, 4096]
    for n in sizes * 3:
        x = jnp.arange(n, dtype=jnp.float32)
        out = jf(x)
        np.testing.assert_allclose(np.asarray(out), np.arange(n) * 2)


def test_pinned_buffer_outlives_callback():
    """The numpy array handed to the callback is backed by a pinned-pool block;
    its capsule deleter only returns the block when the array is dropped. Retain
    the arrays past the callback, verify their contents stay valid, then drop
    them and run more calls so the freed blocks are recycled."""
    retained = []

    def cb(a):
        assert isinstance(a, np.ndarray)
        retained.append(a)  # keep the pinned-backed input array alive
        return a * 2

    f = make_callback(
        cb, name=unique_name(), abstract_eval=lambda a: a, platform="numpy"
    )
    jf = jax.jit(f)

    expected = []
    for i in range(8):
        x = np.arange(128, dtype=np.float32) + i
        out = jf(jnp.asarray(x))
        np.testing.assert_allclose(np.asarray(out), x * 2)
        expected.append(x)

    # The retained inputs must still hold the correct bytes long after each
    # callback returned (the pinned block was not recycled out from under them).
    assert len(retained) == 8
    for arr, x in zip(retained, expected):
        np.testing.assert_array_equal(arr, x)

    # Drop them -> capsule deleters return the blocks to the pool.
    retained.clear()
    gc.collect()

    # Subsequent calls should reuse the just-freed blocks and stay correct.
    for i in range(8):
        x = np.arange(128, dtype=np.float32) - i
        out = jf(jnp.asarray(x))
        np.testing.assert_allclose(np.asarray(out), x * 2)


# --------------------------------------------------------------------------- #
# registry semantics
# --------------------------------------------------------------------------- #


def test_registry_idempotent_and_conflict():
    name = unique_name("registry")

    def fn(a):
        return a

    register_callback(name, fn)
    register_callback(name, fn)  # same callable -> no-op

    def other(a):
        return a

    with pytest.raises(RuntimeError, match="already registered"):
        register_callback(name, other)


# --------------------------------------------------------------------------- #
# error path
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("platform", ALL_PLATFORMS)
def test_output_shape_mismatch_raises(platform):
    """abstract_eval promises one shape; the callback returns another."""
    x = jnp.arange(4, dtype=jnp.float32)

    def cb(a):
        return jnp.concatenate([a, a])  # wrong: 8 elements, not 4

    with pytest.raises(Exception, match="does not match declared shape"):
        run(platform, cb, lambda a: a, (x,))


def test_numpy_rejects_bfloat16_input():
    """bfloat16 inputs on the numpy platform raise a legible ValueError in the
    Python layer rather than an opaque copy error from the C++ handler."""
    x = sample(jnp.bfloat16)
    with pytest.raises(ValueError, match="does not support bfloat16.*input"):
        run("numpy", lambda a: a, lambda a: a, (x,))


def test_numpy_rejects_bfloat16_output():
    """A bfloat16 output is rejected even when the input is an ordinary dtype."""
    x = jnp.arange(4, dtype=jnp.float32)

    def cb(a):
        return a.astype(jnp.bfloat16)

    abstract = lambda a: jax.ShapeDtypeStruct(a.shape, jnp.bfloat16)
    with pytest.raises(ValueError, match="does not support bfloat16.*output"):
        run("numpy", cb, abstract, (x,))


@pytest.mark.parametrize("platform", ["jax:cpu", "jax:cuda"])
def test_bfloat16_supported_on_non_numpy(platform):
    """bfloat16 must still work on the platforms that present JAX arrays."""
    x = sample(jnp.bfloat16)
    out = run(platform, lambda a: a, lambda a: a, (x,))
    np.testing.assert_array_equal(np.asarray(out), np.asarray(x))


# --------------------------------------------------------------------------- #
# concurrency: the pool mutex under simultaneous callbacks
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("platform", HOST_PLATFORMS)
def test_concurrent_callbacks(platform):
    """Dispatch the same jitted callback from many threads. Phase A (pinned
    alloc + D2H) runs with the GIL released, so allocations genuinely race;
    every thread must still get its own correct result."""
    f = make_callback(
        lambda a: a + 100,
        name=unique_name(),
        abstract_eval=lambda a: a,
        platform=platform,
    )
    jf = jax.jit(f)
    errors = []

    def task(i):
        try:
            x = jnp.full((512,), float(i), dtype=jnp.float32)
            out = np.asarray(jf(x))
            np.testing.assert_allclose(out, np.full((512,), float(i) + 100))
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(task, range(200)))

    assert not errors, errors[:3]
