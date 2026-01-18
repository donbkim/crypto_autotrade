from __future__ import annotations

import hashlib
import logging
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode

import jwt
import requests

logger = logging.getLogger(__name__)


@dataclass
class UpbitOrder:
    uuid: str
    side: str
    ord_type: str
    state: str
    market: str
    executed_volume: float
    remaining_volume: float
    paid_fee: float
    avg_price: float
    volume: float
    trades: List[Dict[str, Any]]


class UpbitClient:
    """Thin REST client for Upbit private/public endpoints."""

    def __init__(
        self,
        access_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        base_url: str = "https://api.upbit.com",
        session: Optional[requests.Session] = None,
    ) -> None:
        self.access_key = access_key or os.getenv("UPBIT_ACCESS_KEY")
        self.secret_key = secret_key or os.getenv("UPBIT_SECRET_KEY")
        if not self.access_key or not self.secret_key:
            raise RuntimeError("UPBIT_ACCESS_KEY/UPBIT_SECRET_KEY must be set in environment or passed explicitly.")
        self.base_url = base_url.rstrip("/")
        self.session = session or requests.Session()

    # ------------------------------------------------------------------
    # Public endpoints
    # ------------------------------------------------------------------
    def fetch_candles(self, market: str, minutes: int = 15, count: int = 200) -> List[Dict[str, Any]]:
        url = f"{self.base_url}/v1/candles/minutes/{minutes}"
        params = {"market": market, "count": count}
        response = self.session.get(url, params=params, timeout=10)
        response.raise_for_status()
        return response.json()

    def get_ticker(self, markets: List[str]) -> List[Dict[str, Any]]:
        url = f"{self.base_url}/v1/ticker"
        params = {"markets": ",".join(markets)}
        response = self.session.get(url, params=params, timeout=10)
        response.raise_for_status()
        return response.json()

    def get_markets(self, market_type: str = "KRW") -> List[str]:
        """Return market symbols filtered by market type (e.g., 'KRW')."""
        url = f"{self.base_url}/v1/market/all"
        params = {"isDetails": "false"}
        response = self.session.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        markets: List[str] = []
        prefix = f"{market_type}-"
        for entry in data:
            market = entry.get("market")
            if isinstance(market, str) and market.startswith(prefix):
                markets.append(market)
        return markets

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _headers(self, params: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
        payload: Dict[str, Any] = {
            "access_key": self.access_key,
            "nonce": str(uuid.uuid4()),
        }
        if params:
            if isinstance(params, list):
                query = urlencode(params)
            else:
                query = urlencode(list(params.items()))
            query_hash = hashlib.sha512(query.encode()).hexdigest()
            payload["query_hash"] = query_hash
            payload["query_hash_alg"] = "SHA512"
        token = jwt.encode(payload, self.secret_key, algorithm="HS256")
        if isinstance(token, bytes):
            token = token.decode("utf-8")
        return {"Authorization": f"Bearer {token}"}

    def _request_private(self, method: str, path: str, params: Optional[Dict[str, Any]] = None) -> Any:
        url = f"{self.base_url}{path}"
        headers = self._headers(params)
        response = self.session.request(
            method,
            url,
            params=params if method.upper() == "GET" else None,
            data=params if method.upper() != "GET" else None,
            headers=headers,
            timeout=10,
        )
        if response.status_code >= 400:
            logger.error("Upbit API error: %s %s -> %s", method, path, response.text)
            response.raise_for_status()
        return response.json()

    # ------------------------------------------------------------------
    # Private endpoints
    # ------------------------------------------------------------------
    def get_balances(self) -> List[Dict[str, Any]]:
        return self._request_private("GET", "/v1/accounts")

    def get_balance(self, currency: str) -> float:
        for entry in self.get_balances():
            if entry.get("currency") == currency:
                return float(entry.get("balance", 0) or 0)
        return 0.0

    def place_order(self, **params: Any) -> Dict[str, Any]:
        """Low-level order placement supporting both limit and market orders."""
        return self._request_private("POST", "/v1/orders", params=params)

    def get_order(self, uuid_value: str) -> Dict[str, Any]:
        return self._request_private("GET", "/v1/order", params={"uuid": uuid_value})

    # Convenience wrappers -------------------------------------------------
    def place_market_buy(
        self,
        market: str,
        funds: float,
        *,
        wait: bool = True,
        poll_interval: float = 1.0,
        timeout: float = 30.0,
    ) -> UpbitOrder:
        params = {
            "market": market,
            "side": "bid",
            "price": str(round(funds, 0)),
            "ord_type": "price",
        }
        order = self.place_order(**params)
        if wait:
            order = self.wait_for_order(order["uuid"], poll_interval=poll_interval, timeout=timeout)
        return self._parse_order(order)

    def place_market_sell(
        self,
        market: str,
        volume: float,
        *,
        wait: bool = True,
        poll_interval: float = 1.0,
        timeout: float = 30.0,
    ) -> UpbitOrder:
        params = {
            "market": market,
            "side": "ask",
            "volume": str(volume),
            "ord_type": "market",
        }
        order = self.place_order(**params)
        if wait:
            order = self.wait_for_order(order["uuid"], poll_interval=poll_interval, timeout=timeout)
        return self._parse_order(order)

    def wait_for_order(
        self,
        uuid_value: str,
        *,
        poll_interval: float = 1.0,
        timeout: float = 30.0,
    ) -> Dict[str, Any]:
        start = time.time()
        while True:
            order = self.get_order(uuid_value)
            state = order.get("state")
            if state in {"done", "cancel"}:
                return order
            if time.time() - start > timeout:
                raise TimeoutError(f"Upbit order {uuid_value} not filled within {timeout} seconds")
            time.sleep(poll_interval)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_order(order: Dict[str, Any]) -> UpbitOrder:
        trades = order.get("trades", [])
        executed_volume = float(order.get("executed_volume", 0) or 0)
        if executed_volume > 0 and trades:
            total = sum(float(t.get("price", 0)) * float(t.get("volume", 0)) for t in trades)
            avg_price = total / executed_volume if executed_volume > 0 else float(order.get("price") or 0)
        else:
            avg_price = float(order.get("price") or 0)
        paid_fee = float(order.get("paid_fee", 0) or 0)
        remaining_volume = float(order.get("remaining_volume", 0) or 0)
        return UpbitOrder(
            uuid=order.get("uuid"),
            side=order.get("side"),
            ord_type=order.get("ord_type"),
            state=order.get("state"),
            market=order.get("market"),
            executed_volume=executed_volume,
            remaining_volume=remaining_volume,
            paid_fee=paid_fee,
            avg_price=avg_price,
            volume=float(order.get("volume", 0) or 0),
            trades=trades,
        )
