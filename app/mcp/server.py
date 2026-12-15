"""Servidor e roteador base para o protocolo MCP (Model Context Protocol)."""

import inspect
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from app import __version__
from app.errors.exceptions import BrainRouterError
from app.log import get_logger

ToolHandler = Callable[..., Awaitable[Any] | Any]
PromptRenderer = Callable[[dict[str, Any]], Awaitable[list[dict[str, Any]]] | list[dict[str, Any]]]
ResourceReader = Callable[[str], Awaitable[str] | str]
log = get_logger(__name__)


class ToolRegistration(BaseModel):
    """Metadados e contrato de uma ferramenta registrada no servidor MCP."""

    name: str
    description: str
    input_model: type[BaseModel]

    model_config = {"arbitrary_types_allowed": True}


class PromptArgument(BaseModel):
    """Definição de argumento de um prompt MCP."""

    name: str
    description: str
    required: bool = True


class PromptRegistration(BaseModel):
    """Metadados e argumentos de um prompt registrado no servidor MCP."""

    name: str
    description: str
    arguments: list[PromptArgument] = Field(default_factory=list)


class ResourceRegistration(BaseModel):
    """Metadados de um recurso exposto pelo servidor MCP."""

    uri: str
    name: str
    description: str = ""
    mime_type: str = "application/json"


class FastMCPServer:
    """Implementação leve de servidor MCP em Python para exposição de ferramentas e prompts RAG.

    Suporta descoberta de recursos, validação automática de esquemas via Pydantic e
    despacho padronizado sobre mensagens JSON-RPC 2.0.
    """

    def __init__(
        self,
        name: str = "brain-router-mcp",
        version: str = __version__,
        description: str = "Servidor MCP do motor de RAG e roteamento de contexto",
    ) -> None:
        self.name = name
        self.version = version
        self.description = description
        self.protocol_version = "2024-11-05"
        self._tools: dict[str, tuple[ToolRegistration, ToolHandler]] = {}
        self._prompts: dict[str, tuple[PromptRegistration, PromptRenderer]] = {}
        self._resources: dict[str, tuple[ResourceRegistration, ResourceReader]] = {}

    def register_tool(
        self,
        name: str,
        description: str,
        input_model: type[BaseModel],
        handler: ToolHandler,
    ) -> None:
        """Registra uma ferramenta no catálogo do servidor."""
        if name in self._tools:
            raise ValueError(f"Ferramenta '{name}' já foi registrada anteriormente.")

        reg = ToolRegistration(name=name, description=description, input_model=input_model)
        self._tools[name] = (reg, handler)

    def register_prompt(
        self,
        name: str,
        description: str,
        arguments: Sequence[PromptArgument],
        renderer: PromptRenderer,
    ) -> None:
        """Registra um template de prompt no catálogo MCP."""
        if not name.strip():
            raise ValueError("Nome do prompt não pode ser vazio.")
        if name in self._prompts:
            raise ValueError(f"Prompt '{name}' já foi registrado anteriormente.")
        reg = PromptRegistration(name=name, description=description, arguments=list(arguments))
        self._prompts[name] = (reg, renderer)

    def register_resource(
        self,
        uri: str,
        name: str,
        description: str,
        reader: ResourceReader,
        *,
        mime_type: str = "application/json",
    ) -> None:
        """Registra um recurso no catálogo MCP (`resources/list`, `resources/read`)."""
        if not uri.strip() or any(ch.isspace() for ch in uri):
            raise ValueError(f"URI do recurso inválida: {uri!r}")
        if not name.strip() or not mime_type.strip():
            raise ValueError("Nome e mime_type do recurso não podem ser vazios.")
        if uri in self._resources:
            raise ValueError(f"Recurso '{uri}' já foi registrado anteriormente.")
        reg = ResourceRegistration(uri=uri, name=name, description=description, mime_type=mime_type)
        self._resources[uri] = (reg, reader)

    def list_tools(self) -> list[dict[str, Any]]:
        """Retorna a lista de ferramentas disponíveis e seus esquemas JSON Schema."""
        return [
            {
                "name": reg.name,
                "description": reg.description,
                "inputSchema": reg.input_model.model_json_schema(),
            }
            for reg, _ in self._tools.values()
        ]

    def list_prompts(self) -> list[dict[str, Any]]:
        """Retorna a lista de prompts MCP disponíveis e seus argumentos."""
        return [
            {
                "name": reg.name,
                "description": reg.description,
                "arguments": [arg.model_dump() for arg in reg.arguments],
            }
            for reg, _ in self._prompts.values()
        ]

    def list_resources(self) -> list[dict[str, Any]]:
        """Retorna a lista de recursos MCP disponíveis."""
        return [
            {"uri": r.uri, "name": r.name, "description": r.description, "mimeType": r.mime_type}
            for r, _ in self._resources.values()
        ]

    def get_capabilities(self) -> dict[str, Any]:
        """Retorna as capacidades suportadas pelo servidor."""
        return {
            "tools": {"listChanged": False},
            "prompts": {"listChanged": False},
            "resources": {"subscribe": False, "listChanged": False},
            "serverInfo": {
                "name": self.name,
                "version": self.version,
                "description": self.description,
                "protocolVersion": self.protocol_version,
            },
        }

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Valida e executa uma ferramenta registrada."""
        if name not in self._tools:
            return {
                "isError": True,
                "content": [{"type": "text", "text": f"Ferramenta desconhecida: '{name}'"}],
            }

        reg, handler = self._tools[name]

        try:
            parsed_args = reg.input_model.model_validate(arguments)
        except ValidationError as err:
            return {
                "isError": True,
                "content": [{"type": "text", "text": f"Argumentos inválidos: {err}"}],
            }

        try:
            if inspect.iscoroutinefunction(handler):
                result = await handler(parsed_args)
            else:
                result = handler(parsed_args)

            data = result.model_dump() if isinstance(result, BaseModel) else result

            return {
                "isError": False,
                "content": [{"type": "text", "text": str(data)}],
                "structuredContent": data,
            }
        except Exception as exc:
            return {
                "isError": True,
                "content": [{"type": "text", "text": f"Erro durante a execução: {exc}"}],
            }

    async def get_prompt(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Valida argumentos obrigatórios e renderiza um prompt MCP."""
        if name not in self._prompts:
            raise KeyError(f"Prompt desconhecido: '{name}'")
        reg, renderer = self._prompts[name]
        args = dict(arguments or {})
        allowed = {arg.name for arg in reg.arguments}
        unknown = sorted(set(args) - allowed)
        if unknown:
            raise ValueError(f"Argumentos desconhecidos para '{name}': {unknown}")
        missing = [
            arg.name
            for arg in reg.arguments
            if arg.required and (arg.name not in args or str(args[arg.name]).strip() == "")
        ]
        if missing:
            raise ValueError(f"Argumentos obrigatórios ausentes para '{name}': {missing}")
        msgs = await renderer(args) if inspect.iscoroutinefunction(renderer) else renderer(args)
        return {"description": reg.description, "messages": msgs}

    async def read_resource(self, uri: str) -> dict[str, Any]:
        """Lê o conteúdo de um recurso registrado no catálogo MCP."""
        if not isinstance(uri, str) or not uri.strip() or any(ch.isspace() for ch in uri):
            raise ValueError("URI do recurso inválida ou vazia")
        if uri not in self._resources:
            raise KeyError(f"Recurso desconhecido: '{uri}'")
        reg, reader = self._resources[uri]
        raw = reader(uri)
        txt = await raw if inspect.isawaitable(raw) else raw
        return {"contents": [{"uri": uri, "mimeType": reg.mime_type, "text": txt}]}

    async def handle_jsonrpc(self, request: dict[str, Any]) -> dict[str, Any]:
        """Despacha requisição no padrão JSON-RPC 2.0."""
        req_id = request.get("id")
        method = request.get("method", "")
        params = request.get("params", {})

        if method == "initialize":
            caps = self.get_capabilities()
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": self.protocol_version,
                    "capabilities": {k: caps[k] for k in ("tools", "prompts", "resources")},
                    "serverInfo": caps["serverInfo"],
                },
            }

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.list_tools()}}

        if method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments", {})
            call_res = await self.call_tool(tool_name, tool_args)
            return {"jsonrpc": "2.0", "id": req_id, "result": call_res}

        if method == "prompts/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"prompts": self.list_prompts()}}

        if method == "prompts/get":
            prompt_name = params.get("name", "")
            prompt_args = params.get("arguments")
            try:
                prompt_res = await self.get_prompt(prompt_name, prompt_args)
                return {"jsonrpc": "2.0", "id": req_id, "result": prompt_res}
            except (KeyError, ValueError) as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": str(exc)},
                }

        if method == "resources/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"resources": self.list_resources()}}

        if method == "resources/read":
            uri = params.get("uri") if isinstance(params, dict) else ""
            try:
                res = await self.read_resource(uri if isinstance(uri, str) else "")
                return {"jsonrpc": "2.0", "id": req_id, "result": res}
            except KeyError as exc:
                code, msg = -32002, (str(exc.args[0]) if exc.args else str(exc))
            except (ValueError, BrainRouterError) as exc:
                code, msg = -32602, (exc.message if isinstance(exc, BrainRouterError) else str(exc))
            except Exception as exc:
                log.exception("mcp.resource_read_error", error=type(exc).__name__)
                code, msg = -32603, "Erro interno ao ler recurso"
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": msg}}

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Método não encontrado: '{method}'"},
        }
