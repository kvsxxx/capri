from __future__ import annotations
from functools import cached_property
from inspect import signature
from traceback import format_exc

from ollama import Client, Message as OMessage, ResponseError
from typing import TYPE_CHECKING, Sequence, TypedDict, Literal, Protocol
from abc import ABC, abstractmethod

from .tools import Toolset, Text, Image, find_tools
from utils.print import DEBUG, ERROR

if TYPE_CHECKING:
    from .tools import Tool

MessageRole = Literal['system', 'user', 'assistant', 'tool']
class Message(TypedDict):
    role: MessageRole
    content: str


class Instance(ABC):
    @property
    @abstractmethod
    def SYSTEM_PROMPT(self) -> str:
        """System prompt für das Model"""
        pass
    MODEL = None
    HOST = None
    REMOTE = False
    
    def on_message(self, role: MessageRole, content: str | None, images: list[str] | None):
        """Callback Funktion, die bei jeder Message getriggered wird."""
        pass

    def on_chunk(self, message: OMessage):
        """Callback Funktion, die bei jedem Chunk aufgerufen wird."""
        pass

        
    
    class Settings:
        think = False
        keep_alive = None
        max_toolcalls: int = 100
        temperature: float | None = None
        num_ctx: int = 16384
    
    
    def __init__(self, model: str = None, host: str = None):
        self.model = getattr(self, 'MODEL', None) or model
        if self.model is None:
            raise ValueError('Model must be specified')
        
        self.tokens_used = 0
        
        if self.REMOTE:
            host = "192.168.178.96:11434"
        if self.HOST:
            host = self.HOST
        
        self._client = Client(host=host)
        
        self._toolHandler = self._ToolHandler(self)
        self._hooks = _Hooks(self)
    
        
        self.messages: list[Message] = []
        self.add_message('system', self.SYSTEM_PROMPT)
    
    class _ToolHandler:
        def __init__(self, instance: Instance):
            self.i = instance
            self.tools = self.collect()
            
        @cached_property
        def ollama_tools(self) -> list[Tool]:
            """Nur für Ollama client call, weil er gay ist"""
            tools = self.tools.values()
            # jetzt müsssen wir aber für alle die Signatur verändenr und das `self` rausholen
            for tool in tools:
                sig = signature(tool)
                DEBUG("=== Patching signature of tool ===", tool)
                tool.__signature__ = sig.replace(parameters=[v for v in sig.parameters.values() if v.name != 'self'])
            
            return tools
        
        def collect(self) -> dict[str, Tool]:
            if hasattr(self.i, 'Tools'):
                tools = self.i.Tools
                if isinstance(tools, Toolset):
                    return self.i.Tools.get_tools()
                
                return find_tools(tools)
            else:
                return {}
                    
            
        def process(self, tool_calls: Sequence[OMessage.ToolCall]):
            for tool in tool_calls:
                fn_name = tool.function.name
                fn = self.tools.get(fn_name)
                
                # Kein Tool gefunden
                if not fn:
                    ERROR(f"     [-] {fn_name} nicht gefunden")
                    self.i.add_message('tool', content="Error: Tool nicht gefunden!")
                    continue
                
                DEBUG("    [.] calling", fn_name, tool.function.arguments)
                try:
                    
                    try:
                          results = fn(self.i, **tool.function.arguments)
                    except TypeError:
                        results = fn(self.i, *tool.function.arguments.values())
                except Exception as e:
                    DEBUG("\n====================")
                    for message in self.i.messages[-10:]:
                        DEBUG(message)
                    DEBUG("=========\n")
                    results = f"=========\nError calling tool {tool.function.name}: `{format_exc()}`\nArguments: {tool.function.arguments}\n============"
                    
                # Erklärt sich gleich
                if not isinstance(results, (list, tuple)):
                    results = [results]
                
                text = None
                images = []
                for res in results:
                    if isinstance(res, Image):
                        images.append(res)
                    elif isinstance(res, (str, Text)):
                        text = res
                    else:
                        text = str(res)
                
                DEBUG("toolcall", fn_name, text)
                self.i.add_message("tool", content=text, images=images or None, tool_name=fn_name)
    
        
    @property
    def tools(self) -> dict[str, Tool]:
        return self._toolHandler.tools
    
        
    def add_message(self, role: MessageRole, content: str = None, *, images: list[str] = None, tool_calls: list = None, tool_name: str = None):
        """Fügt eine Nachricht zur Liste der Nachrichten hinzu."""
        if not content and not images and not tool_calls:
            raise ValueError("Either content, images or tool_calls must be provided.")
        
        self._on_message(role, content, images)
        
        data = {'role': role}
        if content is not None:
            data['content'] = content
        if images is not None:
            data['images'] = images
        if tool_calls is not None:
            data['tool_calls'] = tool_calls
        if tool_name is not None:
            data['tool_name'] = tool_name
        self.messages.append(data)
        
        # Gucken nach Kontext limit
        
        
    def message(self, content: str = None, *, images: list[str] = None) -> str:
        self.add_message(role='user', content=content, images=images)
        
        for _ in range(self.Settings.max_toolcalls):
            tool_calls = []
            collected_content: list[str] = []
            
            options = {}
            temperature = getattr(self, "temperature", self.Settings.temperature)
            if temperature is not None:
                options["temperature"] = temperature
            num_ctx = getattr(self.Settings, 'num_ctx', None)
            if num_ctx:
                options['num_ctx'] = num_ctx
            
            # =============================== Message ==================================================
            response = self._client.chat(
                model=self.model,
                messages=self.messages,
                stream=True,
                tools=self._toolHandler.ollama_tools,
                think=self.Settings.think,
                keep_alive=self.Settings.keep_alive,
                options=options or None,
            )
            try:
                for chunk in response:
                    message = chunk.message
                    if message.thinking:
                        self.print(message.thinking, end="", flush=True, think=True)
                    if message.content:
                        self.print(message.content, end="", flush=True)
                        collected_content.append(message.content)
                    if message.tool_calls:
                        tool_calls.extend(message.tool_calls)
                    if chunk.done:
                        self.tokens_used = chunk.prompt_eval_count
                    
                    self._on_chunk(chunk)
            except ResponseError as e:
                if e.status_code == 404:
                    print("available models", [o.model for o in self._client.list().models])
                if e.status_code == 500:
                    # Debug print
                    print("#############################################")
                    for _message in self.messages:
                        print(_message)
                    print('#############################################')
                raise
            # ===========================================================================================
            response = ''.join(collected_content) or None
            self.print()
            
            self.add_message(role='assistant', content=response, tool_calls=tool_calls)
            
            if tool_calls:
                self._toolHandler.process(tool_calls)
            else:
                break
        
        return response
    
    def _on_chunk(self, chunk):
        """Internal hook"""
        self._hooks.on_chunk(chunk.message)
    def _on_message(self, role: MessageRole, content: str = None, images: list[str] = None):
        """Internal hook"""
        if role == "user":
            DEBUG("Tokens used:", self.tokens_used, "/", getattr(self.Settings, 'num_ctx', "idk"))
        self._hooks.on_message(role, content, images)
    
    def print(self, content: str = "", *args, think: bool = False, **kwargs):
        print(content, *args, **kwargs)
        


class _Hooks:
    on_message: _OnMessage = None
    """Chunk für jede fertige Nachricht die hinzugefügt wird.
    
    Ist bei `.add_message` drinnen.
    """
    on_chunk: _OnChunk = None
    """Wird aufgerufen für jeden Ollama Chunk:
    
    ```
    for chunk in ollama.Client().chat():
        on_chunk(chunk)
    ```
    """
    
    _callbacks = ('on_message', 'on_chunk')
    
    def __init__(self, i: Instance):
        # Schiebt alle Callbacks von self nach _Hooks
        for callback_name in self._callbacks:
            if getattr(self, callback_name) is None:
                setattr(self, callback_name, getattr(i, callback_name, None))
    
    class _OnMessage(Protocol):
        def __call__(
            self,
            i: Instance,
            role: MessageRole,
            content: str | None,
            images: list[str] | None
        ) -> None: ...
        
    class _OnChunk(Protocol):
        def __call__(
            self,
            i: Instance,
            message: OMessage
        ) -> None: ...
