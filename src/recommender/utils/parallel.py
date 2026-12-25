"""
Parallel processing helpers.

We use concurrent.futures for CPU-bound work and asyncio for I/O-bound
work. The `parallel_map` helper picks a sensible default.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable, List, TypeVar

T = TypeVar("T")
R = TypeVar("R")


def parallel_map(
    func: Callable[[T], R],
    items: Iterable[T],
    max_workers: int = 8,
) -> List[R]:
    """Apply func to items in parallel using a thread pool."""
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(func, items))