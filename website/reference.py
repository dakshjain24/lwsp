"""The settings and commands pages of the docs, made from the code. Update them with `uv run python website/reference.py`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer.main

from lwsp.cli import app
from lwsp.settings import Option, options

_FINDING = ("session", "url", "config", "profile")  # described once, above the tables
DOCS = Path(__file__).parent / "docs"
_TITLES = {
    "": ("Session", "`[defaults]` or `[profiles.NAME]`"),
    "compute": ("Compute", "`[defaults.compute]` or `[profiles.NAME.compute]`"),
    "inference": ("Inference", "`[defaults.inference]` or `[profiles.NAME.inference]`"),
}


def _cell(text: str) -> str:
    return " ".join(text.replace("\\[", "[").replace("|", "\\|").replace("<", "&lt;").replace("{", "&#123;").split())


def _help(param: Any) -> str:
    text = _cell(param.help or "")
    shown = param.default not in (None, "", [], ()) and not isinstance(param.default, bool)
    return f"{text} [default: {param.default}]" if shown else text


def _default(option: Option) -> str:
    if option.default in (None, []):
        return ""
    return f"`{str(option.default).lower() if option.type is bool else option.default}`"


def settings_tables() -> str:
    parts = []
    for group, (title, table) in _TITLES.items():
        rows = [f"### {title}", "", f"In {table}.", "", "| `lwsp.toml` | Flag | Default | What it does |", "|---|---|---|---|"]
        for option in options(group):
            flag = f"`{option.flag}`" + (f", `{option.short}`" if option.short else "")
            if option.type is bool:
                flag = f"`{option.flag}`, `{option.off_flag}`"
            if option.name == "model":
                flag = "first argument"
            help = option.help + (f" ({' and '.join(name.capitalize() for name in option.only)} only)" if option.only else "")
            help += ". A list; repeat the flag for more" if option.many else ""
            if option.choices:
                help += f". One of {', '.join(f'`{choice}`' for choice in option.choices)}"
            rows.append(f"| `{option.name}` | {flag} | {_default(option)} | {_cell(help)} |")
        parts.append("\n".join(rows))
    return "\n\n".join(parts)


def command_tables() -> str:
    """Each command with its arguments and the flags that aren't settings."""
    made = {option.name for option in options()}
    group = typer.main.get_command(app)
    parts = []
    for name, command in group.commands.items():  # type: ignore[attr-defined]
        rows, shared = [], False
        for param in command.params:
            if param.name in made and name in ("up", "config", "serve"):
                shared = True
                continue
            if param.name in _FINDING and name not in ("up", "config", "serve", "init"):
                continue
            names = [str(param.name).upper()] if param.param_type_name == "argument" else [*param.opts, *param.secondary_opts]
            rows.append(f"| {', '.join(f'`{n}`' for n in names)} | {_help(param)} |")  # type: ignore[attr-defined]
        text = f"### `lwsp {name}`\n\n{_cell(command.help or '')}"
        if shared:
            which = "`port`, `plugins` and the inference settings" if name == "serve" else "every setting"
            text += f"\n\nAlso takes the flags for {which} in [Configuration](./configuration.md#settings)."
        parts.append(text + ("\n\n| | |\n|---|---|\n" + "\n".join(rows) if rows else ""))
    return "\n\n".join(parts)


PAGES = {"configuration.md": ("settings", settings_tables), "cli.md": ("commands", command_tables)}


def updated(page: str) -> tuple[str, str]:
    """A page as it is, and as it should be."""
    marker, table = PAGES[page]
    text = (DOCS / page).read_text(encoding="utf-8")
    start, end = f"{{/* {marker}: generated */}}", f"{{/* {marker}: end */}}"
    before, rest = text.split(start)
    return text, f"{before}{start}\n\n{table()}\n\n{end}{rest.split(end)[1]}"


if __name__ == "__main__":
    for page in PAGES:
        (DOCS / page).write_text(updated(page)[1], encoding="utf-8")
