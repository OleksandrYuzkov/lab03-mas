"""Дії агента над базою знань. Повертають рядки-спостереження."""

import os
import re
from datetime import date
from pathlib import Path

from .store import KnowledgeStore
from .vault import parse_note, resolve_note_path, strip_wikilinks

NOT_FOUND = "NOT_FOUND"
INBOX = "Inbox"
SAFE_TITLE = re.compile(r"^[\w ,.'()-]{1,80}$")


class KnowledgeTools:
    def __init__(
        self,
        store: KnowledgeStore,
        vault: Path,
        top_k: int = 4,
        max_distance: float = 0.45,
        max_note_chars: int = 4000,
    ):
        self.store, self.vault = store, vault
        self.top_k, self.max_distance = top_k, max_distance
        self.max_note_chars = max_note_chars

    def search_knowledge(self, query: str, tag: str | None = None) -> str:
        """Семантичний пошук фрагментів нотаток, найближчих до запиту."""
        hits = self.store.search(query, self.top_k, tag)
        relevant = [h for h in hits if h.distance <= self.max_distance]
        if not relevant:
            best = f"{hits[0].distance:.3f}" if hits else "n/a"
            return (
                f"{NOT_FOUND}: no notes closer than {self.max_distance} "
                f"for query '{query}' (best distance: {best})."
            )
        return "\n".join(
            f'<fragment source="[[{h.title}#{h.heading.split(" > ")[-1]}]]" '
            f'path="{h.path}" distance="{h.distance:.3f}">\n'
            f"{strip_wikilinks(h.text)}\n</fragment>"
            for h in relevant
        )

    def read_note(self, path: str) -> str:
        """Повний текст нотатки зі сховища (для деталей поза фрагментом)."""
        try:
            file = resolve_note_path(self.vault, path)
        except ValueError as exc:
            return f"ERROR: {exc}"
        except FileNotFoundError:
            return f"{NOT_FOUND}: note '{path}' does not exist."
        note = parse_note(self.vault, file)
        text = strip_wikilinks(note.body).strip()
        if len(text) > self.max_note_chars:
            text = text[: self.max_note_chars] + "\n[...truncated]"
        links = ", ".join(note.links) or "none"
        return (
            f'<note source="[[{note.title}]]" path="{note.path}" '
            f'tags="{", ".join(note.tags)}" links="{links}">\n{text}\n</note>'
        )

    def write_note(self, title: str, text: str) -> str:
        """Створює нову нотатку лише в папці Inbox/, наявні файли не перезаписує."""
        title = title.strip()
        if not SAFE_TITLE.match(title) or title.startswith("."):
            return f"ERROR: unsafe note title: {title!r}"
        folder = self.vault / INBOX
        target = folder / f"{title}.md"
        if target.exists():
            return f"ERROR: note '{INBOX}/{title}.md' already exists"
        folder.mkdir(exist_ok=True)
        target.write_text(
            f"---\ntags: [inbox]\nsource: 'створено агентом, потребує перевірки'\n"
            f"updated: {date.today().isoformat()}\n---\n# {title}\n\n{text.strip()}\n",
            encoding="utf-8",
        )
        return f"CREATED: {INBOX}/{title}.md"


def make_client(cfg):
    """PersistentClient за замовчуванням, HttpClient якщо задано CHROMA_HOST."""
    import chromadb

    host = os.getenv("CHROMA_HOST")
    if host:
        name, _, port = host.partition(":")
        return chromadb.HttpClient(host=name, port=int(port or 8000))
    return chromadb.PersistentClient(path=str(cfg.chroma_path))


def build_store(cfg, rebuild: bool = False) -> KnowledgeStore:
    from .embedder import make_embedder

    client = make_client(cfg)
    if rebuild and cfg.collection in [c.name for c in client.list_collections()]:
        client.delete_collection(cfg.collection)
    return KnowledgeStore(
        make_embedder(cfg.embed_model, cfg.embed_dim), cfg.collection, client=client
    )


def build_tools() -> KnowledgeTools:
    """Збирає робочі інструменти з параметрів .env."""
    from .config import load_config

    cfg = load_config()
    return KnowledgeTools(build_store(cfg), cfg.vault_path, cfg.top_k, cfg.max_distance)
