import json
from pathlib import Path

import httpx
import pytest

from pmrl.desk_outcome import check_outcome

CONDITION = "0x" + "ab" * 32
MARKET = {
    "id": "12345",
    "condition_id": CONDITION,
    "slug": "first-team-to-score",
    "outcomes": ["Reds", "Blues"],
    "tokens": ["81", "82"],
}
GAMMA = {
    "id": "12345",
    "conditionId": CONDITION,
    "slug": MARKET["slug"],
    "outcomes": MARKET["outcomes"],
    "clobTokenIds": MARKET["tokens"],
    "closed": True,
    "umaResolutionStatus": "resolved",
    "outcomePrices": ["1", "0"],
}
CLOB = {
    "condition_id": CONDITION,
    "market_slug": MARKET["slug"],
    "closed": True,
    "tokens": [
        {"token_id": "82", "outcome": "Blues", "winner": False, "price": 0.0},
        {"token_id": "81", "outcome": "Reds", "winner": True, "price": 1},
    ],
}


def _check(index=0, *, market=MARKET, gamma=GAMMA, clob=CLOB):
    def server(request):
        assert request.method == "GET"
        assert not {"authorization", "cookie", "x-private"}.intersection(request.headers)
        payload = {
            f"https://gamma-api.polymarket.com/markets/{market['id']}": gamma,
            f"https://clob.polymarket.com/markets/{market['condition_id']}": clob,
        }[str(request.url)]
        assert payload is not None, "unexpected request"
        return httpx.Response(200, json=payload)

    with httpx.Client(
        transport=httpx.MockTransport(server),
        headers={"x-private": "unused"},
        cookies={"private": "unused"},
        params={"key": "unused"},
        auth=("unused", "unused"),
    ) as client:
        return check_outcome(client, market, index)


def test_match_by_token_even_if_clob_reverses_arbitrary_labels():
    assert _check(0) == 1
    assert _check(1) == 0


def test_use_same_id_and_whitespace_normalization_as_market_discovery():
    gamma = GAMMA | {"id": 12345, "outcomes": [" Reds ", "Blues"]}
    clob = CLOB | {"tokens": [CLOB["tokens"][0] | {"outcome": "Blues "}, CLOB["tokens"][1]]}
    assert _check(0, gamma=gamma, clob=clob) == 1


def test_saved_public_resolutions():
    path = Path(__file__).resolve().parents[1] / "results/metrics/stream/resolutions.json"
    for hour, record in json.loads(path.read_text()).items():
        # The published slug lookup omitted the numeric market ID. Supply a mock ID.
        gamma = record["gamma"] | {"id": hour}
        market = {
            "id": hour,
            "condition_id": gamma["conditionId"],
            "slug": gamma["slug"],
            "tokens": json.loads(gamma["clobTokenIds"]),
            "outcomes": json.loads(gamma["outcomes"]),
        }
        for i in (0, 1):
            result = _check(i, market=market, gamma=gamma, clob=record["clob"])
            expected = record["verified"]["settlement"]
            assert type(result) is int and result == (expected if i == 0 else 1 - expected)


@pytest.mark.parametrize(
    "patch", [{"closed": False}, {"umaResolutionStatus": "proposed"}, {"umaResolutionStatus": None}]
)
def test_wait_for_gamma_before_querying_clob(patch):
    assert _check(gamma=GAMMA | patch, clob=None) is None


def test_wait_for_clob():
    assert _check(clob=CLOB | {"closed": False}) is None


@pytest.mark.parametrize(
    "patch, index",
    [
        ({"id": "../other"}, 0),
        ({"id": "0"}, 0),
        ({"id": 12345}, 0),
        ({"id": "１２"}, 0),
        ({"condition_id": CONDITION + "?other"}, 0),
        ({"tokens": ["81", "81"]}, 0),
        ({"tokens": ["81", "081"]}, 0),
        ({"tokens": ["81", str(2**256)]}, 0),
        ({"outcomes": ["Reds", "Reds"]}, 0),
        ({"outcomes": ["Reds"]}, 0),
        ({"slug": ""}, 0),
        ({}, -1),
        ({}, 2),
        ({}, True),
    ],
)
def test_invalid_forecast_never_sent(patch, index):
    with pytest.raises(ValueError):
        _check(index, market=MARKET | patch, gamma=None, clob=None)


@pytest.mark.parametrize(
    "patch",
    [
        {"id": "54321"},
        {"conditionId": "0x" + "0" * 64},
        {"slug": "another"},
        {"outcomes": '["Blues","Reds"]'},
        {"clobTokenIds": '["82","81"]'},
        {"resolutionStatus": "disputed"},
        {"closed": 1},
        {"outcomePrices": '["0.5","0.5"]'},
        {"outcomePrices": "[0.999999999999999999,0]"},
        {"outcomePrices": "[1e9999999999999999999999,0]"},
        {"outcomePrices": [True, False]},
        {"outcomePrices": ["1", "1"]},
        {"outcomePrices": ["1"]},
    ],
)
def test_reject_changed_identity_and_unsupported_payout_before_clob(patch):
    with pytest.raises(ValueError):
        _check(gamma=GAMMA | patch, clob=None)


@pytest.mark.parametrize(
    "patch",
    [
        {"market_slug": "another"},
        {"condition_id": "0x" + "0" * 64},
        {"tokens": []},
        {"tokens": [CLOB["tokens"][1]] * 2},
        *[
            {"tokens": [CLOB["tokens"][0] | update, CLOB["tokens"][1]]}
            for update in (
                {"winner": True},
                {"winner": 0},
                {"outcome": "Other"},
                {"price": 1},
                {"price": False},
            )
        ],
    ],
)
def test_both_tokens_must_agree_even_when_selected_leg_matches(patch):
    with pytest.raises(ValueError):
        _check(clob=CLOB | patch)


def test_redirect_cannot_change_destination():
    def server(request):
        assert request.url.host == "gamma-api.polymarket.com"
        return httpx.Response(302, headers={"location": "https://other.invalid/"})

    with httpx.Client(transport=httpx.MockTransport(server), follow_redirects=True) as client:
        with pytest.raises(httpx.HTTPStatusError):
            check_outcome(client, MARKET, 0)
