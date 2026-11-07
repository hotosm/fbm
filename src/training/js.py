"""Parsed JSON, and reading it without trusting its shape: what the hub and RunPod answer."""

type JSON = None | bool | int | float | str | list[JSON] | dict[str, JSON]


def dig(obj: JSON, *path: str) -> JSON:
    """`obj[path[0]][path[1]]...` of parsed JSON; None where a step is missing or not an object."""
    for key in path:
        if not isinstance(obj, dict):
            return None
        obj = obj.get(key)
    return obj


def num(x: JSON) -> float | None:
    return x if isinstance(x, int | float) and not isinstance(x, bool) else None


def string(x: JSON) -> str | None:
    return x if isinstance(x, str) else None
