"""Parser modular para documentos JSON estruturados (`.json`)."""

import json
from typing import Any, NoReturn

from app.parsers import interfaces as pi
from app.sanitize import sanitize_text

_TITLE_KEYS = ("title", "titulo", "name", "nome")


def _reject(token: str) -> NoReturn:
    raise pi.ParserError(f"constante JSON não suportada: {token}")


def _scalar(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    return sanitize_text(val).strip() if isinstance(val, str) else str(val)


def _flatten(value: Any, prefix: str, depth: int, max_depth: int) -> list[str]:
    if value is None:
        return []
    if isinstance(value, dict | list) and depth > max_depth:
        raise pi.ParserError(f"profundidade JSON excede o limite de {max_depth} níveis")
    if isinstance(value, dict):
        return [
            ln
            for rk, sv in value.items()
            if (k := sanitize_text(str(rk)).strip())
            for ln in _flatten(sv, f"{prefix}.{k}" if prefix else k, depth + 1, max_depth)
        ]
    if isinstance(value, list):
        if all(not isinstance(it, dict | list) for it in value):
            vals = [s for it in value if it is not None and (s := _scalar(it))]
            return [f"{prefix}: {', '.join(vals)}"] if (vals and prefix) else vals
        out: list[str] = []
        for i, it in enumerate(value):
            p = f"{prefix}[{i}]" if prefix else f"item[{i}]"
            out.extend(_flatten(it, p, depth + 1, max_depth))
        return out
    txt = _scalar(value)
    return ([f"{prefix}: {txt}"] if prefix else [txt]) if txt else []


class JsonParser(pi.BaseParser):
    """Valida JSON estrito e converte objetos/listas em texto estruturado indexável."""

    format = "json"
    suffixes = (".json",)

    def __init__(self, *, max_depth: int = 32) -> None:
        if type(max_depth) is not int or max_depth < 1:
            raise ValueError(f"max_depth deve ser inteiro >= 1, veio {max_depth!r}")
        self.max_depth = max_depth

    def parse(self, raw: str, *, source_uri: str | None = None) -> pi.ParsedDocument:
        if not isinstance(raw, str):
            raise TypeError(f"raw deve ser str, veio {type(raw).__name__}")
        if not raw.strip():
            return pi.ParsedDocument("json", "", metadata={"format": "json"})
        try:
            data = json.loads(raw, parse_constant=_reject)
        except json.JSONDecodeError as exc:
            raise pi.ParserError(f"JSON inválido (linha {exc.lineno}, col {exc.colno})") from None

        sections, title, meta = list[pi.ParsedSection](), None, dict[str, Any](format="json")

        def add(hd: str | None, val: Any, pfx: str, depth: int) -> None:
            if lines := _flatten(val, pfx, depth, self.max_depth):
                sections.append(pi.ParsedSection("\n".join(lines), hd, 1 if hd else 0))

        if isinstance(data, dict):
            title, extra = pi.extract_meta(data, _TITLE_KEYS)
            meta |= {"root_type": "object", **extra}
            for rk, v in data.items():
                if k := sanitize_text(str(rk)).strip():
                    add(k, v, k, 2)
        elif isinstance(data, list):
            meta["root_type"] = "array"
            for i, it in enumerate(data):
                hd = pi.extract_meta(it, _TITLE_KEYS)[0] if isinstance(it, dict) else None
                add(hd or f"item[{i}]", it, "" if isinstance(it, dict) else f"item[{i}]", 2)
        else:
            meta["root_type"] = "scalar"
            add(None, data, "", 1)
        text = "\n\n".join(s.content for s in sections)
        return pi.ParsedDocument("json", text, title, tuple(sections), meta)
