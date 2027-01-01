"""Resolve generated Obsidian links against live vault paths."""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from pathlib import Path

from .journal import Conflict, atomic_write, read_current
from .vault import SEARCH_EXCLUDES, excluded, is_available

log = logging.getLogger("engram")
UNSAFE = re.compile(r"[\[\]#|^\r\n\\]")
CODE_OR_LINK = re.compile(
    r"\x60{3}.*?\x60{3}|~~~.*?~~~|\x60[^\n\x60]*\x60|<!--.*?-->|(?<!!)\[\[([^\]\n]+)\]\]",
    re.DOTALL,
)


def target(path: Path) -> str:
    return (
        path if path.stem.casefold().endswith(".md") else path.with_suffix("")
    ).as_posix()


class Links:
    def __init__(self, root: Path, ignore: tuple[str, ...] = SEARCH_EXCLUDES):
        self.root = root
        self.names: dict[str, set[Path]] = defaultdict(set)
        self.paths: set[Path] = set()
        for path in root.rglob("*.md"):
            if excluded(path, root, SEARCH_EXCLUDES):
                continue
            rel = path.relative_to(root)
            self.names[path.stem.casefold()].add(path)
            self.names[rel.with_suffix("").as_posix().casefold()].add(path)
            if not excluded(path, root, ignore):
                self.paths.add(path)

    def resolve(self, name: str) -> Path | None:
        if UNSAFE.search(name):
            return None
        key = name.strip().casefold()
        hits = self.names.get(key, set())
        if key.endswith(".md"):
            hits = hits | self.names.get(key[:-3], set())
        if len(hits) != 1:
            return None
        path = next(iter(hits))
        if (
            path not in self.paths
            or not is_available(path)
            or path.is_symlink()
            or not path.is_file()
        ):
            return None
        return path

    def reference(self, path: Path, *, full: bool = False) -> str | None:
        if path not in self.paths:
            return None
        if (
            not full
            and not path.stem.casefold().endswith(".md")
            and self.resolve(path.stem) == path
        ):
            return path.stem
        name = target(path.relative_to(self.root))
        if self.resolve(name) == path:
            return f"{name}|{path.stem}"
        return None

    def related(self, source: Path, names: list[str | Path]) -> list[str]:
        result = []
        for name in names:
            path = name if isinstance(name, Path) else self.resolve(name)
            if (
                path
                and path != source
                and (ref := self.reference(path))
                and ref not in result
            ):
                result.append(ref)
        return result

    def validate(self, body: str) -> str:
        def check(match: re.Match) -> str:
            if not match[1]:
                return match[0]
            name, _, alias = match[1].partition("|")
            if name.startswith("#"):
                return match[0]
            path = self.resolve(name.partition("#")[0])
            if not path:
                return alias or name
            if path.stem.casefold().endswith(".md"):
                ref = self.reference(path)
                if ref:
                    section = name.partition("#")[2]
                    suffix = f"#{section}" if section else ""
                    return f"[[{ref.split('|')[0]}{suffix}|{alias or path.stem}]]"
                return alias or name
            return match[0]

        return CODE_OR_LINK.sub(check, body)

    def redirect(self, moves: dict[Path, Path]) -> list[Path]:
        """Only retarget unambiguous old wiki references. Leave generated pages to maintenance."""
        replacements: dict[str, set[Path]] = defaultdict(set)
        for old, new in moves.items():
            for name in (
                old.stem,
                old.relative_to(self.root).with_suffix("").as_posix(),
            ):
                replacements[name.casefold()].add(new)

        def replace(match: re.Match) -> str:
            if not match[1]:
                return match[0]
            ref, _, alias = match[1].partition("|")
            name, _, section = ref.partition("#")
            key = name.casefold()
            keys = {key, key.removesuffix(".md")}
            paths = {p for k in keys for p in replacements.get(k, ())}
            if len(paths) != 1 or any(self.names.get(k) for k in keys):
                return match[0]
            new = next(iter(paths))
            if not self.reference(new, full=True):
                return match[0]
            dest = target(new.relative_to(self.root))
            if section:
                dest += "#" + section
            return f"[[{dest}|{alias or new.stem}]]"

        changed = []
        for path in self.paths:
            if path.relative_to(self.root).parts[0] == "Synthesis":
                continue
            try:
                raw = read_current(path)
                if raw is None:
                    continue
                text = raw.decode()
                result = CODE_OR_LINK.sub(replace, text)
                if result != text:
                    atomic_write(path, result.encode(), raw)
                    changed.append(path)
            except (OSError, UnicodeError, Conflict):
                log.warning("Skipped a concurrently changed or unreadable backlink")
        return changed
