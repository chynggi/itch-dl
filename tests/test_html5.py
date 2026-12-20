import hashlib
import json
import tempfile
import threading
import unittest
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from itch_dl.html5 import (
    AssetReference,
    Html5Downloader,
    extract_code_references,
    extract_godot_references,
    extract_html_references,
    find_embedded_game_url,
    url_to_relative_path,
)


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass


@contextmanager
def serve_directory(directory: Path) -> Iterator[str]:
    handler = partial(QuietHandler, directory=str(directory))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address[:2]
        yield f"http://{host}:{port}/"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class Html5DiscoveryTests(unittest.TestCase):
    def test_finds_embed_in_lazy_placeholder(self) -> None:
        site = BeautifulSoup(
            """
            <div class="iframe_placeholder"
                 data-iframe='&lt;iframe id="game_drop"
                 src="https://html-classic.itch.zone/html/123/index.html?v=7"&gt;&lt;/iframe&gt;'>
            </div>
            """,
            "lxml",
        )
        self.assertEqual(
            find_embedded_game_url(site, "https://example.itch.io/game"),
            "https://html-classic.itch.zone/html/123/index.html?v=7",
        )

    def test_ignores_non_itch_iframes(self) -> None:
        site = BeautifulSoup('<iframe src="https://www.youtube.com/embed/abc"></iframe>', "lxml")
        self.assertIsNone(find_embedded_game_url(site, "https://example.itch.io/game"))

    def test_relative_paths_are_confined_to_game_directory(self) -> None:
        base = "https://html-classic.itch.zone/html/123/"
        self.assertEqual(url_to_relative_path(base + "assets/game.pck?v=1", base), "assets/game.pck")
        self.assertEqual(url_to_relative_path(base, base), "index.html")
        self.assertIsNone(url_to_relative_path("https://html-classic.itch.zone/html/124/index.html", base))
        self.assertIsNone(url_to_relative_path(base + "%2e%2e/124/index.html", base))
        self.assertIsNone(url_to_relative_path(base + "C:/Windows/win.ini", base))
        self.assertIsNone(url_to_relative_path(base + "file%5Cname.js", base))

    def test_extracts_html_and_inline_code_references(self) -> None:
        base = "https://html-classic.itch.zone/html/123/"
        html = """
            <html><head>
              <link rel="icon" href="favicon.png">
              <link rel="stylesheet" href="css/style.css?v=2">
            </head><body>
              <img src="images/bg.png" srcset="images/bg-2x.png 2x">
              <script src="game.js"></script>
              <script>const config = {"data": "data/game.bin"};</script>
              <script src="https://cdn.example.net/analytics.js"></script>
              <div style="background:url('images/inline.png')"></div>
            </body></html>
        """
        references, external = extract_html_references(html, base)
        by_url = {ref.url: ref for ref in references}
        self.assertTrue(by_url[base + "game.js"].required)
        self.assertTrue(by_url[base + "css/style.css"].required)
        self.assertFalse(by_url[base + "favicon.png"].required)
        self.assertIn(base + "images/bg-2x.png", by_url)
        self.assertIn(base + "data/game.bin", by_url)
        self.assertIn(base + "images/inline.png", by_url)
        self.assertEqual(external, ["https://cdn.example.net/analytics.js"])

    def test_extracts_godot_export_files_and_sizes(self) -> None:
        base = "https://html-classic.itch.zone/html/123/"
        html = """
            <script>
              const GODOT_CONFIG = {"executable":"index","fileSizes":{"index.pck":12,"index.wasm":7},
                                    "gdextensionLibs":[]};
              const GODOT_THREADS_ENABLED = false;
            </script>
        """
        references, _ = extract_godot_references(html, base)
        by_url = {ref.url: ref for ref in references}
        self.assertEqual(by_url[base + "index.pck"], AssetReference(base + "index.pck", True, 12))
        self.assertEqual(by_url[base + "index.wasm"], AssetReference(base + "index.wasm", True, 7))
        self.assertIn(base + "index.audio.worklet.js", by_url)
        self.assertIn(base + "index.audio.position.worklet.js", by_url)
        self.assertNotIn(base + "index.worker.js", by_url)

    def test_code_references_ignore_traversal_placeholders_and_data_urls(self) -> None:
        base = "https://html-classic.itch.zone/html/123/"
        code = """
            const a = "../other/game.js";
            const b = "%2e%2e/other/game.js";
            const c = `${loadPath}.wasm`;
            const d = "data:image/png;base64,AAAA";
            const e = "assets/game.pck?v=3";
            const f = "https://example.net/analytics.js";
        """
        references, external = extract_code_references(code, base)
        self.assertEqual([ref.url for ref in references], [base + "assets/game.pck"])
        self.assertEqual(external, ["https://example.net/analytics.js"])


class Html5DownloaderTests(unittest.TestCase):
    def test_downloads_closure_verifies_sizes_and_creates_archive(self) -> None:
        expected = {
            "index.html": (
                b"<!doctype html><html><head>"
                b'<link rel="icon" href="index.icon.png">'
                b'<link rel="stylesheet" href="style.css">'
                b"<script>const GODOT_CONFIG = "
                b'{"executable":"index","fileSizes":{"index.pck":12,"index.wasm":7},'
                b'"gdextensionLibs":[]};</script>'
                b'<script>const extra = "inline.json"; const optionalMissing = "absent.bin";</script>'
                b'<script src="https://cdn.example.net/analytics.js"></script>'
                b'</head><body><script src="index.js?v=2"></script></body></html>'
            ),
            "index.js": b'console.log("running"); fetch("index.pck");',
            "style.css": b'body { background: url("images/bg.png"); }',
            "inline.json": b'{"image":"images/nested.png"}',
            "images/bg.png": b"background",
            "images/nested.png": b"nested",
            "index.icon.png": b"icon",
            "index.pck": b"0123456789ab",
            "index.wasm": b"wasm123",
            "index.audio.worklet.js": b"// audio worklet",
            "index.audio.position.worklet.js": b"// position worklet",
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            site = temp / "site"
            for name, content in expected.items():
                target = site / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)

            output_root = temp / "output" / "files" / "html5"
            archive_path = temp / "output" / "files" / "game-html5.zip"

            with serve_directory(site) as base_url:
                result = Html5Downloader(requests.Session(), output_root, archive_path).download(
                    base_url + "index.html?v=1",
                )

            self.assertTrue(result["complete"], result["errors"])
            self.assertEqual(result["errors"], [])
            self.assertEqual(result["entry"], "index.html")
            self.assertIn(base_url + "absent.bin", [item["url"] for item in result["missing_optional"]])
            self.assertEqual(result["external_urls"], ["https://cdn.example.net/analytics.js"])
            self.assertEqual({item["path"] for item in result["files"]}, set(expected))

            for relative, content in expected.items():
                downloaded = output_root / relative
                self.assertEqual(downloaded.read_bytes(), content)
                record = next(item for item in result["files"] if item["path"] == relative)
                self.assertEqual(record["size"], len(content))
                self.assertEqual(record["sha256"], hashlib.sha256(content).hexdigest())

            with zipfile.ZipFile(archive_path) as archive:
                self.assertIsNone(archive.testzip())
                self.assertEqual(set(archive.namelist()), set(expected))
                for relative, content in expected.items():
                    self.assertEqual(archive.read(relative), content)

            self.assertEqual(result["archive"]["size"], archive_path.stat().st_size)
            self.assertFalse(list(output_root.parent.glob(".html5-*")))

    def test_missing_required_asset_fails_without_replacing_previous_copy(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            site = temp / "site"
            site.mkdir()
            (site / "index.html").write_text(
                '<script>const GODOT_CONFIG = {"executable":"index",'
                '"fileSizes":{"index.pck":4,"index.wasm":4},"gdextensionLibs":[]};</script>',
                encoding="utf-8",
            )
            (site / "index.pck").write_bytes(b"good")
            output_root = temp / "output" / "files" / "html5"
            archive_path = temp / "output" / "files" / "game-html5.zip"
            output_root.mkdir(parents=True)
            (output_root / "old.txt").write_text("keep", encoding="utf-8")

            with serve_directory(site) as base_url:
                result = Html5Downloader(requests.Session(), output_root, archive_path).download(
                    base_url + "index.html",
                )

            self.assertFalse(result["complete"])
            self.assertTrue(any("index.wasm" in error for error in result["errors"]))
            self.assertTrue((output_root / "old.txt").is_file())
            self.assertFalse(archive_path.exists())
            self.assertFalse(list(output_root.parent.glob(".html5-*")))

    def test_rejects_declared_file_with_wrong_size(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            site = temp / "site"
            site.mkdir()
            (site / "index.html").write_text(
                '<script>const GODOT_CONFIG = {"executable":"index",'
                '"fileSizes":{"index.pck":99},"gdextensionLibs":[]};</script>',
                encoding="utf-8",
            )
            (site / "index.pck").write_bytes(b"too small")
            output_root = temp / "output" / "files" / "html5"

            with serve_directory(site) as base_url:
                result = Html5Downloader(requests.Session(), output_root).download(base_url + "index.html")

            self.assertFalse(result["complete"])
            self.assertTrue(any("expected 99" in error for error in result["errors"]))
            self.assertFalse(output_root.exists())

    def test_manifest_is_json_serializable(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            site = temp / "site"
            site.mkdir()
            (site / "index.html").write_text("<html><body>tiny game</body></html>", encoding="utf-8")
            result = None
            with serve_directory(site) as base_url:
                result = Html5Downloader(requests.Session(), temp / "out").download(base_url + "index.html")
            json.dumps(result)
            self.assertTrue(result["complete"])
            self.assertEqual(len(result["files"]), 1)


if __name__ == "__main__":
    unittest.main()
