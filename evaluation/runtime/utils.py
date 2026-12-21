from typing import Any
from collections.abc import Iterable

def get_in(mapping: Any, path: Iterable[str]) -> Any:
    """Retrieve a value from a nested mapping using a sequence of keys.

    Args:
        mapping: The nested dictionary or object to search.
        path: An iterable of keys/indices to follow.

    Returns:
        The value found at the end of the path.
    """
    cur = mapping
    for key in list(path):
        cur = cur[key]
    return cur
