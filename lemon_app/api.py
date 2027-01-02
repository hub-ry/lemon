"""Application routes. Transport and browser security live in server.py."""

from __future__ import annotations

from collections.abc import Callable
from http import HTTPStatus
from typing import TYPE_CHECKING

from lemon_app.http_inputs import Payload, price_filter

if TYPE_CHECKING:
    from lemon_app.server import LemonApp


class RouteError(Exception):
    def __init__(self, status: HTTPStatus, message: str) -> None:
        self.status = status
        super().__init__(message)


class Api:
    def __init__(self, app: LemonApp) -> None:
        self.app = app
        self.actions: dict[str, Callable[[Payload], Payload]] = {
            'boards': self.boards,
            'boards/select': self.boards_select,
            'prospect': self.prospect,
            'unprospect': self.unprospect,
            'dismiss': self.dismiss,
            'unflag': self.unflag,
            'threads': self.threads,
            'threads/delete': self.threads_delete,
            'requests': self.requests,
            'session': self.session,
            'mannequin': self.mannequin,
            'peak_outfits/delete': self.peak_outfits_delete,
            'peak_outfits': self.peak_outfits,
            'cohort_vote': self.cohort_vote,
            'lens': self.lens,
            'click': self.click,
            'liveness/sweep': self.liveness_sweep,
            'cohort/reload': self.cohort_reload,
        }

    def item_id(self, path: str) -> int:
        value = path.rsplit('/', 1)[-1]
        if len(value) <= 18 and value.isdecimal() and int(value) in self.app.catalog.by_id:
            return int(value)
        raise RouteError(HTTPStatus.NOT_FOUND, 'not_found')

    def get(self, route: str, params: dict[str, str]) -> Payload:
        app = self.app
        cohort = params.get('cohort', '')
        if route.startswith('similar/'):
            item_id = self.item_id(route)
            maximum, mode = price_filter(params, 'bands')
            return app.feed.get_similar_board(
                item_id,
                max_price=maximum,
                price_mode=mode,
                strict_fit=params.get('strict_fit') != '0',
            )
        queries: dict[str, Callable[[], Payload]] = {
            'flagged': lambda: {'items': app.catalog.get_flagged_items()},
            'threads': lambda: {'threads': app.store.get_threads()},
            'boards': app.feed.boards.describe,
            'requests': lambda: {'requests': app.requests.recent()},
            'feed': lambda: self._feed(params),
            'blind_queue': lambda: app.feed.get_blind_queue(
                cohort_id=cohort, max_price=price_filter(params)[0]
            ),
            'cohort_metrics': lambda: app.feed.get_cohort_metrics(cohort),
            'peak_outfits': app.providers.peak_gallery,
            'closet': app.feed.get_closet_and_profile,
        }
        if route not in queries:
            raise RouteError(HTTPStatus.NOT_FOUND, 'not_found')
        return queries[route]()

    def _feed(self, params: dict[str, str]) -> Payload:
        app = self.app
        key = params.get('request_id')
        maximum, mode = price_filter(params)
        return app.feed.query_feed(
            q=params.get('q', ''),
            request=app.requests.get(key) if key else None,
            category=params.get('category', ''),
            max_price=maximum,
            price_mode=mode,
            strict_fit=params.get('strict_fit') != '0',
            seed_id=int(params['seed_id']) if 'seed_id' in params else None,
            inspo_id=params.get('inspo_id', ''),
            lens_id=params.get('lens_id', ''),
            board=params.get('board', ''),
            cohort=params.get('cohort', 'all'),
            gems_only=params.get('gems') == '1',
        )

    def boards(self, body: Payload) -> Payload:
        with self.app.lock:
            try:
                self.app.feed.boards.add(body['url'])
            except ValueError:
                raise
            except Exception:
                raise RouteError(
                    HTTPStatus.BAD_GATEWAY,
                    'Could not import this board. Check Pinterest access and try again.',
                ) from None
            return self.app.feed.boards.describe()

    def boards_select(self, body: Payload) -> Payload:
        with self.app.lock:
            self.app.feed.boards.select(body['urls'])
            return self.app.feed.boards.describe()

    def prospect(self, body: Payload) -> Payload:
        lk = body['listing_key']
        board = body.get('board', 'Dark')
        self.app.store.save_prospect(lk, board=board, note=body.get('note', ''))
        return {'ok': True, 'listing_key': lk, 'board': board}

    def unprospect(self, body: Payload) -> Payload:
        lk = body['listing_key']
        self.app.store.remove_prospect(lk)
        return {'ok': True, 'listing_key': lk}

    def dismiss(self, body: Payload) -> Payload:
        lk = body['listing_key']
        self.app.store.dismiss_item(lk)
        return {'ok': True, 'listing_key': lk}

    def unflag(self, body: Payload) -> Payload:
        lk = body['listing_key']
        self.app.catalog.unflag_item(lk)
        return {'ok': True, 'listing_key': lk}

    def threads(self, body: Payload) -> Payload:
        thread = self.app.store.create_thread(
            body.get('emoji', '✨'), body['name'], body.get('keywords', ''), body.get('vibe_note', '')
        )
        return {'ok': True, 'thread': thread}

    def threads_delete(self, body: Payload) -> Payload:
        self.app.store.delete_thread(body['slug'])
        return {'ok': True}

    def requests(self, body: Payload) -> Payload:
        record = self.app.requests.submit(body['text'])
        self.app.store.log_session(record['text'], '', None)
        return record

    def session(self, body: Payload) -> Payload:
        self.app.store.log_session(body.get('preface', ''), body.get('category', ''), body.get('max_price'))
        return {'ok': True}

    def mannequin(self, body: Payload) -> Payload:
        keys = body.get('prospect_keys') or []
        if keys:
            owned = body.get('closet_ids') or []
            saved = self.app.store.get_prospects_map()
            if (
                len(keys) > 3
                or len(owned) > 2
                or any(key not in saved or key not in self.app.catalog.by_key for key in keys)
            ):
                return {
                    'ok': False,
                    'error': 'Check your selection. Choose up to 3 prospects and 2 owned pieces.',
                }
            return self.app.providers.generate_multi_item_mannequin(
                [self.app.catalog.by_key[key]['id'] for key in keys],
                closet_ids=owned,
                shoe_style=body.get('shoes') or 'black leather lug-sole derbies',
                backend=body.get('backend') or 'bfl_4b',
            )
        return self.app.providers.generate_mannequin(
            item_id=body.get('item_id'),
            closet_ids=body.get('closet_ids') or [],
            shoe_style=body.get('shoes') or 'black leather lug-sole derbies',
            backend=body.get('backend') or '',
        )

    def peak_outfits_delete(self, body: Payload) -> Payload:
        deleted = self.app.store.delete_peak(
            body['peak_id'], self.app.providers.mannequin_cache, encode=not self.app.demo
        )
        return {'ok': deleted}

    def peak_outfits(self, body: Payload) -> Payload:
        item_ids = body.get('item_ids') or []
        if item_ids:
            pool = [self.app.catalog.by_id[i] for i in item_ids if i in self.app.catalog.by_id]
        else:
            pool = self.app.feed.query_feed(price_mode='bands', limit=24)['items']
        return self.app.providers.generate_peak_outfits(
            pool,
            max_outfits=min(4, max(1, body.get('max_outfits', 3))),
            render=bool(body.get('render', True)),
            backend=body.get('backend') or 'nb_pro',
        )

    def cohort_vote(self, body: Payload) -> Payload:
        self.app.store.save_cohort_vote(
            body['cohort_id'],
            body['listing_key'],
            body['label'],
            arm=body.get('arm', ''),
            prospect_board=body.get('prospect_board', ''),
            presented_idx=body.get('presented_idx'),
            elapsed_ms=body.get('elapsed_ms'),
        )
        return {'ok': True}

    def lens(self, body: Payload) -> Payload:
        try:
            return self.app.feed.register_lens_upload(
                body['image'],
                label=body.get('label', 'Uploaded photo'),
                slot=body.get('slot', 'auto'),
            )
        except Exception as exc:
            raise ValueError(f'{type(exc).__name__}: {exc}') from exc

    def click(self, body: Payload) -> Payload:
        lk = body['listing_key']
        self.app.store.record_click(lk, unsaved=body.get('outcome') == 'unsaved')
        return {'ok': True, 'session_clicks': len(self.app.store.get_recent_clicks(10))}

    def liveness_sweep(self, body: Payload) -> Payload:
        prospects = list(self.app.store.get_prospects_map().keys())
        return self.app.providers.sweep_liveness(prospects)

    def cohort_reload(self, body: Payload) -> Payload:
        return self.app.reload_catalog()
