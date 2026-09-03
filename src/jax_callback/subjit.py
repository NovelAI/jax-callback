import functools
from collections.abc import Callable

import jax

from .callback import make_callback


class SubJit:
    cb_jit: Callable
    cb_fun: Callable
    inst: dict[
        tuple[tuple[jax.ShapeDtypeStruct], jax.tree_util.PyTreeDef],
        Callable,
    ]

    def __init__(self, name: str, cb: Callable):
        def abstract_eval(in_tree):
            args, kwargs = in_tree
            return jax.eval_shape(cb, *args, **kwargs)
        def cb_precompiled(in_tree):
            abstract_in, treedef = jax.tree.flatten(jax.eval_shape(lambda x:x, in_tree))
            key = (tuple(abstract_in), treedef)
            c = self.inst[key]
            args, kwargs = in_tree
            return c(*args, **kwargs)
        self.cb_jit = jax.jit(cb)
        self.cb_fun = make_callback(cb_precompiled, name=name, abstract_eval=abstract_eval, platform='jax:cuda')
        self.inst = {}
        self.__call__ = jax.jit(self.__call__, inline=False)
        functools.update_wrapper(self, cb)

    def __call__(self, *args, **kwargs):
        in_tree = (args, kwargs)
        abstract_in, treedef = jax.tree.flatten(jax.eval_shape(lambda x:x, in_tree))
        key = (tuple(abstract_in), treedef)
        if key not in self.inst:
            self.inst[key] = self.cb_jit.lower(*args, **kwargs).compile()
            print(self.cb_jit.lower(*args, **kwargs).compile().as_text())
        return self.cb_fun(in_tree)

