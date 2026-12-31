"""Tool definition: a Python function plus a JSON schema the model sees."""
from __future__ import annotations
import inspect
from dataclasses import dataclass
from typing import Any, Callable, get_type_hints

_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[..., Any]

    def spec(self) -> dict:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": self.parameters}}

    def call(self, args: dict) -> Any:
        """Validate required args and types, then call. Raises ValueError on bad input."""
        props, required = self.parameters["properties"], self.parameters.get("required", [])
        missing = [r for r in required if r not in args]
        if missing:
            raise ValueError(f"missing arguments: {missing}")
        unknown = [a for a in args if a not in props]
        if unknown:
            raise ValueError(f"unknown arguments: {unknown}")
        for k, v in args.items():
            want = props[k]["type"]
            ok = {"string": str, "integer": int, "number": (int, float), "boolean": bool,
                  "array": list, "object": dict}[want]
            if not isinstance(v, ok) or (want in ("integer", "number") and isinstance(v, bool)):
                raise ValueError(f"argument '{k}' must be {want}")
        return self.fn(**args)


def tool(fn: Callable | None = None, *, name: str | None = None):
    """Decorator: build a Tool from type hints and the docstring."""
    def wrap(f: Callable) -> Tool:
        hints = get_type_hints(f)
        sig = inspect.signature(f)
        props, required = {}, []
        for p in sig.parameters.values():
            props[p.name] = {"type": _JSON_TYPES.get(hints.get(p.name, str), "string")}
            if p.default is inspect.Parameter.empty:
                required.append(p.name)
        desc = inspect.getdoc(f) or f.__name__
        return Tool(name or f.__name__, desc,
                    {"type": "object", "properties": props, "required": required}, f)
    return wrap(fn) if fn else wrap
