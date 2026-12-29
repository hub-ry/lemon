from __future__ import annotations

import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from .data import SwipeDeckStore
from .outfits import OutfitComposer
from personal_finder.ranker import load_dotenv_key

STATIC_DIR = Path(__file__).resolve().parent / "static"


class SwipeDeckServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], store: SwipeDeckStore) -> None:
        self.store = store
        self.outfits = OutfitComposer(
            store,
            db_path=store.repo_root / "swipe_deck" / "swipe_deck_outfits.sqlite",
        )
        self.index_html_bytes = (STATIC_DIR / "index.html").read_bytes()
        super().__init__(server_address, SwipeDeckHandler)


class SwipeDeckHandler(BaseHTTPRequestHandler):
    server: SwipeDeckServer

    def log_message(self, format: str, *args: Any) -> None:
        super().log_message(format, *args)

    def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(min(length, 1_000_000))
        if not raw:
            return {}
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path in {"/", "/index.html", "/cover.html", "/deck", "/outfits"}:
            body = (self.server.index_html_bytes if path in {"/deck", "/outfits"}
                    else (STATIC_DIR / "cover.html").read_bytes())
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return

        if path.startswith("/pieces/"):
            asset = STATIC_DIR / "pieces" / Path(path).name
            if asset.suffix != ".png" or not asset.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            data = asset.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/api/cards":
            qs = parse_qs(parsed.query)
            source = qs.get("source", ["all"])[0]
            flt = qs.get("filter", ["unrated"])[0]
            all_cards = self.server.store._build_all_cards()
            cards = self.server.store.get_cards(source=source, filter_mode=flt, all_cards=all_cards)
            stats = self.server.store.get_stats(all_cards=all_cards)
            self._send_json({"cards": cards, "stats": stats})
            return

        if path == "/api/stats":
            self._send_json(self.server.store.get_stats())
            return

        if path.startswith("/api/image/"):
            listing_key = unquote(path[len("/api/image/"):])
            local_path, remote_url = self.server.store.get_image_target(listing_key)
            if local_path:
                try:
                    data = Path(local_path).read_bytes()
                    ctype, _ = mimetypes.guess_type(local_path)
                    if not ctype:
                        ctype = "image/jpeg"
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "public, max-age=3600")
                    self.send_header("X-Image-Source", "local-cache")
                    self.end_headers()
                    self.wfile.write(data)
                    return
                except OSError:
                    pass
            if remote_url:
                self.send_response(HTTPStatus.FOUND)
                self.send_header("Location", remote_url)
                self.send_header("X-Image-Source", "remote-redirect")
                self.end_headers()
                return
            self._send_json({"error": "image_not_found", "listing_key": listing_key}, HTTPStatus.NOT_FOUND)
            return

        if path == "/api/outfits/slots":
            qs = parse_qs(parsed.query)
            include_muted = qs.get("include_muted", ["0"])[0] in {"1", "true", "yes"}
            self._send_json(self.server.outfits.get_slots(include_muted=include_muted))
            return

        if path in {"/api/outfits", "/api/outfits/generate"}:
            qs = parse_qs(parsed.query)
            try:
                count = int(qs.get("count", ["6"])[0] or 6)
                seed = int(qs.get("seed", ["0"])[0] or 0)
            except ValueError:
                self._send_json({"ok": False, "error": "count and seed must be integers"}, HTTPStatus.BAD_REQUEST)
                return
            locks = {}
            for slot in ("outerwear", "top", "bottom", "accessory"):
                val = (qs.get(f"lock_{slot}", [""])[0] or "").strip()
                if val:
                    locks[slot] = val
            try:
                self._send_json(self.server.outfits.generate(count=count, seed=seed, locks=locks))
            except Exception as exc:
                self._send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if path == "/api/outfits/saved":
            saved = self.server.outfits.list_saved()
            self._send_json({"ok": True, "count": len(saved), "saved": saved})
            return

        self._send_json({"error": "not_found", "path": path}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
        except (ValueError, UnicodeDecodeError) as exc:
            self._send_json({"ok": False, "error": f"invalid_json: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/vote":
            listing_key = str(body.get("listing_id") or body.get("listing_key") or "").strip()
            vote = str(body.get("vote") or "").strip().lower()
            note = str(body.get("note") or "")
            if not listing_key or vote not in {"up", "down"}:
                self._send_json(
                    {"ok": False, "error": "listing_id and vote ('up'|'down') are required"},
                    HTTPStatus.BAD_REQUEST,
                )
                return
            try:
                res = self.server.store.record_vote(listing_key, vote, note=note)
            except KeyError as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.NOT_FOUND)
                return
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            self._send_json(res)
            return

        if path == "/api/undo":
            res = self.server.store.undo_last_vote()
            self._send_json(res)
            return

        if path == "/api/score-batch":
            raw_limit = body.get("limit", 10)
            try:
                limit = int(10 if raw_limit in (None, "") else raw_limit)
            except (TypeError, ValueError):
                self._send_json({"ok": False, "error": "limit must be an integer"}, HTTPStatus.BAD_REQUEST)
                return
            try:
                res = self.server.store.score_unscored_batch(limit=limit)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self._send_json(res)
            return

        if path == "/api/outfits/save":
            try:
                saved = self.server.outfits.save_outfit(body)
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            self._send_json({"ok": True, "saved": saved})
            return

        if path == "/api/outfits/score":
            items = body.get("items")
            api_key = load_dotenv_key("OPENROUTER_API_KEY", repo_root=self.server.store.repo_root)
            res = self.server.outfits.score_with_jev(items if isinstance(items, dict) else {}, api_key=api_key)
            self._send_json(res)
            return

        self._send_json({"error": "not_found", "path": path}, HTTPStatus.NOT_FOUND)

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path.startswith("/api/outfits/"):
            raw_id = unquote(path[len("/api/outfits/"):]).strip("/")
            try:
                outfit_id = int(raw_id)
            except ValueError:
                self._send_json({"ok": False, "error": "outfit id must be an integer"}, HTTPStatus.BAD_REQUEST)
                return
            if self.server.outfits.delete_outfit(outfit_id):
                self._send_json({"ok": True, "deleted": outfit_id})
            else:
                self._send_json({"ok": False, "error": "saved outfit not found"}, HTTPStatus.NOT_FOUND)
            return
        self._send_json({"error": "not_found", "path": path}, HTTPStatus.NOT_FOUND)

def create_server(
    repo_root: Path | str,
    host: str = "127.0.0.1",
    port: int = 8787,
    store: SwipeDeckStore | None = None,
) -> SwipeDeckServer:
    active_store = store or SwipeDeckStore(repo_root)
    return SwipeDeckServer((host, port), active_store)
