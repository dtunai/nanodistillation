"""Stand-ins for tests and laptops: `FakeServer` answers in vLLM's and SGLang's formats from a model in this process,
and `fake_tinker` is a module with the parts of the Tinker SDK this library uses."""

from . import fake_tinker
from .fake_server import FakeServer

__all__ = ["FakeServer", "fake_tinker"]
