from pathlib import Path
from runpy import run_path

import httpx
import pytest

MODULE = run_path(str(Path(__file__).resolve().parents[1] / "experiments" / "resolve.py"))
CONDITION = "0x" + "a" * 64
GAMMA = {
    "slug": "btc-updown-5m-300",
    "conditionId": CONDITION,
    "closed": True,
    "resolutionStatus": "resolved",
    "outcomes": '["Up","Down"]',
    "clobTokenIds": '["12","13"]',
    "outcomePrices": '["0","1"]',
    "eventStartTime": "1970-01-01T00:05:00Z",
    "endDate": "1970-01-01T00:10:00Z",
}
CLOB = {
    "market_slug": "btc-updown-5m-300",
    "condition_id": CONDITION,
    "closed": True,
    "tokens": [
        {"outcome": "Down", "token_id": "13", "price": 1, "winner": True},
        {"outcome": "Up", "token_id": "12", "price": 0, "winner": False},
    ],
}


def test_two_public_checks():
    def server(request):
        assert request.method == "GET" and "authorization" not in request.headers
        payload = {
            "https://gamma-api.polymarket.com/markets/slug/btc-updown-5m-300": GAMMA,
            f"https://clob.polymarket.com/markets/{CONDITION}": CLOB,
        }[str(request.url)]
        return httpx.Response(200, json=payload)

    with httpx.Client(transport=httpx.MockTransport(server)) as client:
        result = MODULE["resolve"](client, 300, "12")
    assert result == {"start": 300, "token_id": "12", "settlement": 0}


@pytest.mark.parametrize(
    "patch",
    [
        {"closed": False},
        {"resolutionStatus": "pending"},
        {"slug": "other"},
        {"conditionId": "other"},
        {"outcomePrices": '["0.5","0.5"]'},
        {"outcomePrices": '["1","0"]'},
        {"clobTokenIds": '["13","12"]'},
        {"eventStartTime": "1970-01-01T00:05:00"},
        {"endDate": "1970-01-01T00:15:00Z"},
    ],
)
def test_skip_unverifiable_or_inconsistent_settlement(patch):
    with pytest.raises(ValueError):
        MODULE["verify"](GAMMA | patch, CLOB, 300, "12")
