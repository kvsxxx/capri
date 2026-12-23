from __future__ import annotations

from abc import ABC
from inspect import getmembers_static
from typing import Concatenate, TYPE_CHECKING, Callable



def find_tools(cls, predicate=None):
    return {
        name: method 
        for name, method 
        in getmembers_static(
            cls, predicate=(predicate or (lambda x: callable(x) and not x.__name__.startswith('__')))
        )
    }

class Toolset(ABC):
    @classmethod
    def get_tools(cls):
        return find_tools(cls, lambda x: callable(x) and getattr(x, 'is_tool', False))
        
    def __init__(self, instance):
        self.instance: Instance = instance
    
    @staticmethod
    def tool(func):
        """Decorator to mark a method as a tool."""
        func.is_tool = True
        return func
    t = tool


class ToolResponse(object):
    pass

class Text(ToolResponse, str):
    pass
class Image(ToolResponse, str):
    pass



if TYPE_CHECKING:
    from .instance import Instance
    Tool = Callable[Concatenate[Instance, ...], Text | Image | None]