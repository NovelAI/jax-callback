"""Shared pytest configuration for the jax-callback test suite.

x64 must be enabled before any JAX array is created, so it lives here at import
time rather than inside a fixture.
"""

import jax

jax.config.update("jax_enable_x64", True)
