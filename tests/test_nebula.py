from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import httpx
import pytest

from tg_signer import nebula as nebula_module
from tg_signer.config import WebViewCheckinAction
from tg_signer.core import UserSigner
from tg_signer.nebula import APP, OFFERS, run_nebula


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case,expected",
    [
        ("checkin", True),
        ("guarded", True),
        ("guarded_turnstile", True),
        ("guarded_no_key", False),
        ("guarded_solve_failed", False),
        ("unchanged", False),
        ("already", True),
        ("renew", True),
        ("empty", False),
        ("ambiguous", False),
        ("no_extension", False),
        ("insufficient", False),
    ],
)
async def test_nebula(tmp_path, case, expected, monkeypatch):
    signer = UserSigner(session_dir=tmp_path, workdir=tmp_path)
    signer._send_bark_notification = AsyncMock()
    action = WebViewCheckinAction(
        bot_username="Nebula_Account_bot", auto_renew_threshold_days=10
    )
    now = datetime.now(timezone.utc)
    guarded_cases = {
        "guarded",
        "guarded_turnstile",
        "guarded_no_key",
        "guarded_solve_failed",
    }
    due = case not in {"checkin", "unchanged", "already"} | guarded_cases
    home = {
        "points": {"balance": 398, "reserved": 350 if case == "insufficient" else 0},
        "membership": {
            "expires_at": (now + timedelta(days=5 if due else 34)).isoformat(),
            "renew_with": ["points"],
        },
        "checkin": {"enabled": True, "checked_in_today": due or case == "already"},
    }
    calls = []
    if case in guarded_cases:
        monkeypatch.setenv("TWOCAPTCHA_API_KEY", "test-key")
    else:
        monkeypatch.delenv("TWOCAPTCHA_API_KEY", raising=False)
        monkeypatch.delenv("TWO_CAPTCHA_API_KEY", raising=False)
    if case == "guarded":
        monkeypatch.setattr(
            nebula_module,
            "_solve_hcaptcha",
            AsyncMock(return_value="captcha-token"),
        )
    elif case == "guarded_turnstile":
        signer._solve_twocaptcha_turnstile = AsyncMock(
            return_value={"token": "captcha-token"}
        )
    elif case == "guarded_solve_failed":
        monkeypatch.setattr(
            nebula_module,
            "_solve_hcaptcha",
            AsyncMock(side_effect=TimeoutError("timeout")),
        )

    def handle(request):
        path = request.url.path
        calls.append(path)
        if path == f"{APP}/session":
            assert b"init_data" in request.content
            assert "X-Emby-Token" not in request.headers
            return httpx.Response(
                200,
                json={
                    "linked": True,
                    "token": "test",
                    "user": {"id": "1"},
                    "home": home,
                },
            )
        assert request.headers["X-Emby-Token"] == "test"
        if path == "/api/v1/points/checkin":
            assert not due and case != "already"
            if case in guarded_cases:
                return httpx.Response(428, json={"Code": "action_required"})
            home["checkin"]["checked_in_today"] = True
            if case == "checkin":
                home["points"]["balance"] += 4
            return httpx.Response(200, json={"awarded": 4})
        if path == "/api/v1/actions":
            assert case in guarded_cases
            assert request.method == "POST"
            return httpx.Response(
                200,
                json={
                    "path": "/api/v1/actions/checkin",
                    "wait_ms": 0,
                    "challenge": {
                        "provider": (
                            "turnstile" if case == "guarded_turnstile" else "hcaptcha"
                        ),
                        "site_key": "site-key",
                        "action": "checkin",
                        "cdata": "cdata",
                    },
                },
            )
        if path == "/api/v1/actions/checkin":
            assert case in {"guarded", "guarded_turnstile"}
            assert request.method == "POST"
            assert request.content == b'{"challenge":"captcha-token"}'
            home["checkin"]["checked_in_today"] = True
            home["points"]["balance"] += 4
            return httpx.Response(200, json={"awarded": 4})
        if path == f"{APP}/home":
            return httpx.Response(200, json=home)
        if path == OFFERS:
            assert due
            offer = {
                "id": "monthly",
                "active": True,
                "points": 80,
                "grant": {"playback": True, "duration_seconds": 30 * 86400},
            }
            count = {"empty": 0, "ambiguous": 2}.get(case, 1)
            return httpx.Response(200, json={"items": [offer] * count})
        # 不允许没有商品、余额不足或多项匹配时扣分。
        assert case in {"renew", "no_extension"}
        assert path == f"{OFFERS}/monthly/redeem"
        assert request.method == "POST" and request.headers["Idempotency-Key"]
        if case == "renew":
            home["membership"]["expires_at"] = (now + timedelta(days=35)).isoformat()
        return httpx.Response(200, json={"balance": 318})

    async with httpx.AsyncClient(
        base_url="https://example.com", transport=httpx.MockTransport(handle)
    ) as client:
        assert (
            await run_nebula(signer, action, client, "test", "https://example.com/tg")
            is expected
        )
    if case in {"guarded_no_key", "guarded_solve_failed"}:
        assert "人机验证" in signer._send_bark_notification.call_args.args[-1]
    if case in {"guarded", "guarded_turnstile"}:
        assert calls.count("/api/v1/actions/checkin") == 1
        assert "签到成功" in signer._send_bark_notification.call_args.args[-1]
    if case == "guarded_turnstile":
        signer._solve_twocaptcha_turnstile.assert_awaited_once()
    if case == "already":
        assert calls == [f"{APP}/session"]
    if case in {"renew", "no_extension"}:
        assert calls.count(f"{OFFERS}/monthly/redeem") == 1
