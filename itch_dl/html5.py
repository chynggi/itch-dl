from __future__ import annotations

import hashlib
import json
import logging
import os
import posixpath
import re
import shutil
import tempfile
import zipfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote, urljoin, urlsplit, urlunsplit

import requests
from bs4 import BeautifulSoup


_ASSET_EXTENSIONS = (
    "wasm|pck|mjs|js|css|html?|json|png|jpe?g|webp|gif|svg|ico|bmp|"
    "mp3|ogg|wav|m4a|flac|mp4|webm|ogv|woff2?|ttf|otf|eot|glb|gltf|bin|"
    "data|unityweb|bundle|resS|resource|assets|byte|symbols"
)
_ASSET_LITERAL_RE = re.compile(
    r"""(["'`])([^"'`\r\n<>]{1,500}?\.(?:""" + _ASSET_EXTENSIONS + r""")(?:\?[^"'`\r\n<>]*)?)\1""",
    re.IGNORECASE,
)
# Keep this case-sensitive and require a non-identifier before it: otherwise
# JavaScript methods such as window.URL(...) look like CSS url(...) references.
_CSS_URL_RE = re.compile(r"""(?<![\w.])url\(\s*(['"]?)([^)'"\s]+)\1\s*\)""")
_GODOT_CONFIG_RE = re.compile(r"GODOT_CONFIG\s*=\s*(\{.*?\})\s*;", re.DOTALL)
_GODOT_THREADS_RE = re.compile(r"GODOT_THREADS_ENABLED\s*=\s*true\b")
_TEXT_EXTENSIONS = {".html", ".htm", ".js", ".mjs", ".css", ".json", ".svg"}
_CHUNK_SIZE = 1024 * 1024


@dataclass(frozen=True)
class AssetReference:
    url: str
    required: bool = False
    expected_size: int | None = None


def canonical_url(url: str) -> str:
    """Return a stable URL identity, dropping cache-busting queries and fragments."""
    parsed = urlsplit(url)
    return urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path or "/", "", ""))


def url_to_relative_path(url: str, base_url: str) -> str | None:
    """Map a URL below ``base_url`` to a safe, forward-slash relative path.

    Returning ``None`` rejects other origins, paths outside the game directory
    and traversal attempts.  The result is always relative to the HTML5 root.
    """
    parsed = urlsplit(url)
    base = urlsplit(base_url)

    if (parsed.scheme.lower(), parsed.netloc.lower()) != (base.scheme.lower(), base.netloc.lower()):
        return None
    if not parsed.path.startswith(base.path):
        return None

    relative = unquote(parsed.path[len(base.path) :]).lstrip("/")
    if not relative:
        relative = "index.html"
    if "\\" in relative or "\x00" in relative or ":" in relative:
        return None

    normalized = posixpath.normpath(relative)
    if normalized in (".", "..") or normalized.startswith("../"):
        return None

    parts = PurePosixPath(normalized).parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        return None
    return "/".join(parts)


def _is_itch_embedding_url(url: str) -> bool:
    hostname = (urlsplit(url).hostname or "").lower()
    return hostname == "itch.zone" or hostname.endswith(".itch.zone")


def find_embedded_game_url(site: BeautifulSoup, page_url: str | None = None) -> str | None:
    """Find the direct itch.zone game iframe on a game page or its placeholder."""
    candidates: list[str] = []

    for iframe in site.find_all("iframe"):
        src = iframe.get("src")
        if src:
            candidates.append(src if page_url is None else urljoin(page_url, src))

    for placeholder in site.select("[data-iframe]"):
        raw_iframe = placeholder.get("data-iframe")
        if not raw_iframe:
            continue
        inner = BeautifulSoup(str(raw_iframe), "html.parser")
        for iframe in inner.find_all("iframe"):
            src = iframe.get("src")
            if src:
                candidates.append(src if page_url is None else urljoin(page_url, src))

    for candidate in candidates:
        if _is_itch_embedding_url(candidate):
            return candidate
    return None


def _make_reference(
    raw_url: str,
    base_url: str,
    *,
    root_url: str | None = None,
    required: bool = False,
    expected_size: int | None = None,
) -> tuple[AssetReference | None, str | None]:
    raw_url = raw_url.strip().strip("\"'")
    if not raw_url or raw_url.startswith("#"):
        return None, None
    if raw_url.lower().startswith(("data:", "blob:", "javascript:", "mailto:", "tel:")):
        return None, None

    absolute = urljoin(base_url, raw_url)
    parsed = urlsplit(absolute)
    if parsed.scheme.lower() not in ("http", "https"):
        return None, None
    root = root_url or base_url
    if url_to_relative_path(absolute, root) is None:
        root_parts = urlsplit(root)
        if (parsed.scheme.lower(), parsed.netloc.lower()) == (
            root_parts.scheme.lower(),
            root_parts.netloc.lower(),
        ):
            return None, None
        return None, canonical_url(absolute)
    return AssetReference(canonical_url(absolute), required, expected_size), None


def _valid_code_literal(value: str) -> bool:
    if not value or len(value) > 500:
        return False
    if any(char in value for char in "${}\\<>\"'`\t\r\n"):
        return False
    return not value.startswith(".")


def extract_code_references(
    text: str,
    base_url: str,
    root_url: str | None = None,
) -> tuple[list[AssetReference], list[str]]:
    """Find quoted, relative asset paths in JavaScript, CSS or JSON text."""
    references: list[AssetReference] = []
    external_urls: list[str] = []
    seen: set[str] = set()

    for pattern in (_ASSET_LITERAL_RE, _CSS_URL_RE):
        for match in pattern.finditer(text):
            raw_url = match.group("path") if "path" in match.groupdict() else match.group(2)
            if not _valid_code_literal(raw_url):
                continue
            reference, external = _make_reference(raw_url, base_url, root_url=root_url)
            if reference is not None and reference.url not in seen:
                references.append(reference)
                seen.add(reference.url)
            elif external is not None and external not in external_urls:
                external_urls.append(external)

    return references, external_urls


def extract_html_references(
    text: str,
    base_url: str,
    root_url: str | None = None,
) -> tuple[list[AssetReference], list[str]]:
    """Extract dependency references from HTML attributes and inline code."""
    soup = BeautifulSoup(text, "lxml")
    references: list[AssetReference] = []
    external_urls: list[str] = []
    seen: set[str] = set()

    def add_reference(raw_url: str | None, *, required: bool = False) -> None:
        if not raw_url:
            return
        reference, external = _make_reference(raw_url, base_url, root_url=root_url, required=required)
        if reference is not None and reference.url not in seen:
            references.append(reference)
            seen.add(reference.url)
        elif external is not None and external not in external_urls:
            external_urls.append(external)

    for tag in soup.find_all(True):
        name = (tag.name or "").lower()
        if name == "script":
            add_reference(tag.get("src"), required=True)
        elif name == "link":
            href = tag.get("href")
            rels = {str(item).lower() for item in (tag.get("rel") or [])}
            add_reference(href, required=bool(rels.intersection({"stylesheet", "modulepreload"})))
        elif name in ("img", "iframe", "embed", "source", "audio", "video", "track", "input"):
            add_reference(tag.get("src"))
        elif name == "object":
            add_reference(tag.get("data"))

        if name == "video":
            add_reference(tag.get("poster"))

        srcset = tag.get("srcset")
        for srcset_value in ([srcset] if srcset else []):
            for item in str(srcset_value).split(","):
                add_reference(item.strip().split()[0] if item.strip() else None)

        style_value = tag.get("style")
        if style_value:
            css_refs, css_external = extract_code_references(str(style_value), base_url, root_url)
            for ref in css_refs:
                if ref.url not in seen:
                    references.append(ref)
                    seen.add(ref.url)
            for external in css_external:
                if external not in external_urls:
                    external_urls.append(external)

    for tag in soup.find_all(["script", "style"]):
        if tag.get("src"):
            continue
        code_refs, code_external = extract_code_references(tag.get_text(""), base_url, root_url)
        for ref in code_refs:
            if ref.url not in seen:
                references.append(ref)
                seen.add(ref.url)
        for external in code_external:
            if external not in external_urls:
                external_urls.append(external)

    return references, external_urls


def extract_godot_references(
    text: str,
    base_url: str,
    root_url: str | None = None,
) -> tuple[list[AssetReference], list[str]]:
    """Extract the files a Godot web export loads, including audio worklets."""
    references: list[AssetReference] = []
    external_urls: list[str] = []
    seen: set[str] = set()
    soup = BeautifulSoup(text, "lxml")

    def add_reference(
        raw_url: str | None,
        *,
        required: bool = False,
        expected_size: int | None = None,
    ) -> None:
        if not raw_url:
            return
        reference, external = _make_reference(
            raw_url,
            base_url,
            root_url=root_url,
            required=required,
            expected_size=expected_size,
        )
        if reference is not None and reference.url not in seen:
            references.append(reference)
            seen.add(reference.url)
        elif external is not None and external not in external_urls:
            external_urls.append(external)

    for script in soup.find_all("script"):
        script_text = script.get_text("")
        for match in _GODOT_CONFIG_RE.finditer(script_text):
            try:
                config = json.loads(match.group(1))
            except (json.JSONDecodeError, TypeError):
                logging.warning("Could not parse GODOT_CONFIG; falling back to generic discovery")
                continue
            if not isinstance(config, dict):
                continue

            file_sizes = config.get("fileSizes") or {}
            if isinstance(file_sizes, dict):
                for filename, size in file_sizes.items():
                    if isinstance(filename, str):
                        add_reference(
                            filename,
                            required=True,
                            expected_size=size if isinstance(size, int) else None,
                        )

            main_pack = config.get("mainPack")
            if isinstance(main_pack, str):
                add_reference(main_pack, required=True)

            executable = config.get("executable")
            if isinstance(executable, str) and executable:
                add_reference(f"{executable}.audio.worklet.js")
                add_reference(f"{executable}.audio.position.worklet.js")
                if _GODOT_THREADS_RE.search(text):
                    add_reference(f"{executable}.worker.js")
                    add_reference(f"{executable}.service.worker.js")

            for library in config.get("gdextensionLibs") or []:
                if isinstance(library, str):
                    add_reference(library)

    return references, external_urls


class Html5Downloader:
    """Mirror an embedded HTML5 game's entry page and its referenced assets."""

    def __init__(
        self,
        session: requests.Session,
        files_root: str | os.PathLike[str],
        archive_path: str | os.PathLike[str] | None = None,
    ) -> None:
        self.session = session
        self.files_root = Path(files_root)
        self.archive_path = Path(archive_path) if archive_path is not None else None
        self.base_url = ""
        self.entry_url = ""
        self.godot_mode = False

    def download(self, entry_url: str) -> dict[str, Any]:
        errors: list[str] = []
        missing_optional: list[dict[str, Any]] = []
        external_urls: set[str] = set()
        downloaded: dict[str, dict[str, Any]] = {}
        references: dict[str, AssetReference] = {}
        queue: deque[str] = deque()
        pending: set[str] = set()
        processed: set[str] = set()

        self.files_root.parent.mkdir(parents=True, exist_ok=True)
        staging: Path | None = Path(tempfile.mkdtemp(prefix=".html5-", dir=str(self.files_root.parent)))
        temporary_archive: Path | None = None
        final_entry_url = entry_url
        entry_rel = "index.html"
        archive_info: dict[str, Any] | None = None
        complete = False

        def add_reference(reference: AssetReference | None) -> None:
            if reference is None:
                return
            existing = references.get(reference.url)
            if existing is not None:
                references[reference.url] = AssetReference(
                    reference.url,
                    existing.required or reference.required,
                    existing.expected_size if existing.expected_size is not None else reference.expected_size,
                )
                return
            references[reference.url] = reference
            if reference.url not in processed:
                queue.append(reference.url)
                pending.add(reference.url)

        def add_extracted(refs: list[AssetReference], externals: list[str]) -> None:
            for ref in refs:
                add_reference(ref)
            external_urls.update(externals)

        try:
            # Fetch the entry page separately so redirects determine the base
            # URL before any relative asset paths are turned into filesystem paths.
            try:
                with self.session.get(entry_url, stream=True, timeout=(20, 120)) as response:
                    response.raise_for_status()
                    final_entry_url = response.url
                    entry_encoding = response.encoding or "utf-8"
                    entry_content_type = response.headers.get("content-type", "")
                    entry_bytes = b"".join(response.iter_content(_CHUNK_SIZE))
            except requests.RequestException as exc:
                errors.append(f"Could not download HTML5 entry page {entry_url}: {exc}")
                return self._result(entry_url, final_entry_url, entry_rel, [], errors, missing_optional,
                                    external_urls, downloaded, archive_info, complete)

            self.entry_url = final_entry_url
            self.base_url = urljoin(final_entry_url, "./")
            entry_rel_value = url_to_relative_path(final_entry_url, self.base_url)
            if entry_rel_value is None:
                errors.append(f"HTML5 entry URL is outside the game directory: {final_entry_url}")
                return self._result(entry_url, final_entry_url, entry_rel, [], errors, missing_optional,
                                    external_urls, downloaded, archive_info, complete)
            entry_rel = entry_rel_value

            entry_path = staging.joinpath(*entry_rel.split("/"))
            entry_path.parent.mkdir(parents=True, exist_ok=True)
            entry_path.write_bytes(entry_bytes)
            entry_sha256 = hashlib.sha256(entry_bytes).hexdigest()
            entry_canonical = canonical_url(final_entry_url)
            processed.add(entry_canonical)
            references[entry_canonical] = AssetReference(entry_canonical, True)
            downloaded[entry_canonical] = {
                "path": entry_rel,
                "url": entry_canonical,
                "size": len(entry_bytes),
                "sha256": entry_sha256,
                "required": True,
                "expected_size": None,
                "content_type": entry_content_type,
            }

            entry_text = self._decode(entry_bytes, entry_encoding)
            add_extracted(*extract_html_references(entry_text, final_entry_url, self.base_url))
            godot_refs, godot_external = extract_godot_references(entry_text, final_entry_url, self.base_url)
            add_extracted(godot_refs, godot_external)
            self.godot_mode = bool(godot_refs)

            while queue:
                url = queue.popleft()
                pending.discard(url)
                processed.add(url)
                reference = references[url]
                relative = url_to_relative_path(url, self.base_url)
                if relative is None:
                    if reference.required:
                        errors.append(f"HTML5 asset URL is outside the game directory: {url}")
                    continue

                destination = staging.joinpath(*relative.split("/"))
                destination.parent.mkdir(parents=True, exist_ok=True)
                part_path = destination.with_name(destination.name + ".part")
                logging.info("Downloading HTML5 asset %s", relative)
                try:
                    with self.session.get(url, stream=True, timeout=(20, 120)) as response:
                        status = response.status_code
                        if status != 200:
                            if reference.required:
                                errors.append(f"HTML5 asset {url} returned HTTP {status}")
                            else:
                                missing_optional.append({"url": url, "status": status})
                            continue

                        content_type = response.headers.get("content-type", "")
                        is_text = destination.suffix.lower() in _TEXT_EXTENSIONS or content_type.startswith("text/")
                        text_chunks: list[bytes] = []
                        hasher = hashlib.sha256()
                        size = 0
                        with part_path.open("wb") as handle:
                            for chunk in response.iter_content(_CHUNK_SIZE):
                                if not chunk:
                                    continue
                                handle.write(chunk)
                                hasher.update(chunk)
                                size += len(chunk)
                                if is_text:
                                    text_chunks.append(chunk)
                        encoding = response.encoding or "utf-8"
                        effective_url = response.url
                except requests.RequestException as exc:
                    if reference.required:
                        errors.append(f"Could not download HTML5 asset {url}: {exc}")
                    else:
                        missing_optional.append({"url": url, "error": str(exc)})
                    part_path.unlink(missing_ok=True)
                    continue

                if reference.expected_size is not None and size != reference.expected_size:
                    errors.append(
                        f"HTML5 asset {url} has size {size}, expected {reference.expected_size}",
                    )
                    part_path.unlink(missing_ok=True)
                    continue

                os.replace(part_path, destination)
                record = {
                    "path": relative,
                    "url": url,
                    "size": size,
                    "sha256": hasher.hexdigest(),
                    "required": reference.required,
                    "expected_size": reference.expected_size,
                    "content_type": content_type,
                }
                downloaded[url] = record

                if not is_text:
                    continue
                text = self._decode(b"".join(text_chunks), encoding)
                if destination.suffix.lower() in (".html", ".htm"):
                    add_extracted(*extract_html_references(text, effective_url, self.base_url))
                    add_extracted(*extract_godot_references(text, effective_url, self.base_url))
                elif self.godot_mode and destination.suffix.lower() in (".js", ".mjs"):
                    # The Godot loader contains string templates and function
                    # names that are not asset paths. GODOT_CONFIG.fileSizes
                    # and the known worklet names above are authoritative.
                    continue
                else:
                    add_extracted(*extract_code_references(text, effective_url, self.base_url))

            for url, reference in references.items():
                if reference.required and url not in downloaded:
                    message = f"Required HTML5 asset was not downloaded: {url}"
                    if not any(message in error for error in errors):
                        errors.append(message)

            complete = not errors and entry_canonical in downloaded
            if not complete:
                return self._result(
                    entry_url,
                    final_entry_url,
                    entry_rel,
                    references,
                    errors,
                    missing_optional,
                    external_urls,
                    downloaded,
                    archive_info,
                    complete,
                )

            # Replace the published copy only after every required asset has
            # arrived and all exporter-declared sizes match.
            if self.files_root.exists():
                shutil.rmtree(self.files_root)
            os.replace(staging, self.files_root)
            staging = None

            if self.archive_path is not None:
                self.archive_path.parent.mkdir(parents=True, exist_ok=True)
                temporary_archive = self.archive_path.with_name(self.archive_path.name + ".part")
                temporary_archive.unlink(missing_ok=True)
                with zipfile.ZipFile(temporary_archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
                    for path in sorted(self.files_root.rglob("*")):
                        if path.is_file():
                            archive.write(path, path.relative_to(self.files_root).as_posix())
                os.replace(temporary_archive, self.archive_path)
                archive_info = self._hash_file(self.archive_path)
                archive_info["file"] = self.archive_path.name

            return self._result(
                entry_url,
                final_entry_url,
                entry_rel,
                references,
                errors,
                missing_optional,
                external_urls,
                downloaded,
                archive_info,
                complete,
            )
        except Exception as exc:
            errors.append(f"HTML5 download failed: {exc}")
            complete = False
            return self._result(
                entry_url,
                final_entry_url,
                entry_rel,
                references,
                errors,
                missing_optional,
                external_urls,
                downloaded,
                archive_info,
                complete,
            )
        finally:
            if staging is not None and staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            if temporary_archive is not None and temporary_archive.exists():
                temporary_archive.unlink(missing_ok=True)

    @staticmethod
    def _decode(content: bytes, encoding: str) -> str:
        try:
            return content.decode(encoding, errors="replace")
        except LookupError:
            return content.decode("utf-8", errors="replace")

    @staticmethod
    def _hash_file(path: Path) -> dict[str, Any]:
        hasher = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
                hasher.update(chunk)
        return {"size": path.stat().st_size, "sha256": hasher.hexdigest()}

    @staticmethod
    def _result(
        entry_url: str,
        final_entry_url: str,
        entry_rel: str,
        references: dict[str, AssetReference],
        errors: list[str],
        missing_optional: list[dict[str, Any]],
        external_urls: set[str],
        downloaded: dict[str, dict[str, Any]],
        archive_info: dict[str, Any] | None,
        complete: bool,
    ) -> dict[str, Any]:
        files = []
        for url, record in downloaded.items():
            item = dict(record)
            reference = references.get(url)
            if reference is not None:
                item["required"] = reference.required
                item["expected_size"] = reference.expected_size
            files.append(item)
        files.sort(key=lambda item: item["path"])
        missing_optional.sort(key=lambda item: item["url"])

        return {
            "complete": complete,
            "entry_url": entry_url,
            "final_url": final_entry_url,
            "entry": entry_rel,
            "files": files,
            "errors": errors,
            "missing_optional": missing_optional,
            "external_urls": sorted(external_urls),
            "archive": archive_info,
        }
