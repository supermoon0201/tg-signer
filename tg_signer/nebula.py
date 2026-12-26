"""新版 Nebula 小程序签到与积分续费。"""

import asyncio
import os
import time
from hashlib import sha256
from urllib.parse import quote

import httpx

APP = "/api/v1/telegram/app"
OFFERS = "/api/v1/points/offers"
ACTIONS = "/api/v1/actions"


async def _home(client):
    return (await client.get(f"{APP}/home")).raise_for_status().json()


async def _solve_hcaptcha(
    api_key: str,
    website_url: str,
    challenge: dict,
    timeout_seconds: int = 90,
    poll_interval_seconds: int = 5,
) -> str:
    task = {
        "type": "HCaptchaTaskProxyless",
        "websiteURL": website_url,
        "websiteKey": challenge["site_key"],
    }
    if challenge.get("action"):
        task["action"] = challenge["action"]
    if challenge.get("cdata"):
        task["cdata"] = challenge["cdata"]

    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            "https://api.2captcha.com/createTask",
            json={"clientKey": api_key, "task": task},
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("errorId") != 0:
            raise ValueError(
                "2captcha hCaptcha 提交失败: "
                f"{payload.get('errorDescription') or payload}"
            )

        task_id = payload["taskId"]
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            await asyncio.sleep(max(poll_interval_seconds, 1))
            response = await client.post(
                "https://api.2captcha.com/getTaskResult",
                json={"clientKey": api_key, "taskId": task_id},
            )
            response.raise_for_status()
            payload = response.json()
            if payload.get("errorId") != 0:
                raise ValueError(
                    "2captcha hCaptcha 识别失败: "
                    f"{payload.get('errorDescription') or payload}"
                )
            if payload.get("status") == "processing":
                continue
            if payload.get("status") == "ready":
                solution = payload.get("solution") or {}
                token = solution.get("gRecaptchaResponse") or solution.get("token")
                if not token:
                    raise ValueError("2captcha hCaptcha 返回结果缺少 token")
                return token

    raise TimeoutError(f"2captcha 在 {timeout_seconds} 秒内未返回 hCaptcha 结果")


async def _guarded_checkin(client, signer, website_url: str):
    manual_message = (
        "请在 Telegram 打开 @Nebula_Account_bot → 面板 → 签到，完成人机验证"
    )
    api_key = os.environ.get("TWOCAPTCHA_API_KEY") or os.environ.get(
        "TWO_CAPTCHA_API_KEY"
    )
    if not api_key:
        return None, manual_message

    response = await client.post(ACTIONS, json={"action": "checkin", "ref": ""})
    response.raise_for_status()
    flow = response.json()
    challenge = flow.get("challenge") or {}
    provider = challenge.get("provider")
    if provider not in {"hcaptcha", "turnstile"} or not challenge.get("site_key"):
        signer.log(
            f"未支持的 Nebula 人机验证类型: {provider}",
            level="WARNING",
        )
        return None, manual_message

    try:
        if provider == "hcaptcha":
            signer.log("检测到 Nebula hCaptcha，正在调用 2captcha。")
            token = await _solve_hcaptcha(api_key, website_url, challenge)
        else:
            signer.log("检测到 Nebula Turnstile，正在调用 2captcha。")
            solution = await signer._solve_twocaptcha_turnstile(
                api_key,
                website_url,
                challenge["site_key"],
                challenge.get("action"),
                challenge.get("cdata"),
                None,
                90,
                5,
            )
            token = solution["token"]
        wait_ms = flow.get("wait_ms") or 0
        if wait_ms > 0:
            await asyncio.sleep(wait_ms / 1000)
        response = await client.post(flow["path"], json={"challenge": token})
        response.raise_for_status()
    except (httpx.HTTPError, ValueError, TimeoutError, KeyError) as exc:
        signer.log(f"Nebula 人机验证失败: {exc}", level="WARNING")
        return None, manual_message
    return response, None


async def _checkin(client, home, signer, website_url: str):
    state = home["checkin"]
    if state["checked_in_today"]:
        return home, True, "今日已签到"
    if not state["enabled"]:
        return home, False, "站点未开放签到"

    before = home["points"]["balance"]
    response = await client.post("/api/v1/points/checkin")
    if response.status_code == 428 and response.json().get("Code") == "action_required":
        response, message = await _guarded_checkin(client, signer, website_url)
        if response is None:
            return home, False, message
    response.raise_for_status()
    # 以重新查询的签到状态和实际到账积分为准。
    home = await _home(client)
    after = home["points"]["balance"]
    if not home["checkin"]["checked_in_today"] or after <= before:
        return home, False, f"未确认签到到账，余额 {before} → {after}"
    return home, True, f"签到成功: +{after - before} 分 → {after} 分"


async def _renew(client, home, plan, user_id):
    membership = home["membership"]
    days = {"month": 30, "quarter": 90}.get(plan)
    if not days or "points" not in membership["renew_with"]:
        raise ValueError("当前方案不支持积分续费")
    items = (await client.get(OFFERS)).raise_for_status().json()["items"]
    # 仅匹配同期限的播放权益，不切换套餐、不购买流量包。
    matches = [
        offer
        for offer in items
        if offer["active"]
        and offer["grant"].get("playback") is True
        and offer["grant"].get("duration_seconds") == days * 86400
        and not offer["grant"].get("group_id")
        and offer.get("stock") != 0
    ]
    if len(matches) != 1:
        raise ValueError(f"未找到唯一的 {days} 天积分续费商品，请在面板确认")
    offer = matches[0]
    points = home["points"]
    if not 0 < offer["points"] <= points["balance"] - points["reserved"]:
        raise ValueError("可用积分不足或商品价格异常")
    # 同一账号、商品和到期时间重试时复用幂等键，避免重复扣分。
    expires = membership["expires_at"]
    key = sha256(f"{user_id}:{expires}:{offer['id']}".encode()).hexdigest()
    response = await client.post(
        f"{OFFERS}/{quote(offer['id'], safe='')}/redeem",
        headers={"Idempotency-Key": key},
    )
    response.raise_for_status()
    return await _home(client)


async def run_nebula(
    signer,
    action,
    client: httpx.AsyncClient,
    init_data: str,
    website_url: str,
) -> bool:
    """会话只在本次请求中使用，签到需要人工验证时仍检查续费。"""
    response = await client.post(f"{APP}/session", json={"init_data": init_data})
    session = response.raise_for_status().json()
    if not session.get("linked") or not session.get("token"):
        raise ValueError("Nebula 账号未绑定或未取得当前站点会话")
    client.headers["X-Emby-Token"] = session["token"]
    home = session["home"]
    signer.log(f"当前余额: {home['points']['balance']}")
    home, ok, message = await _checkin(client, home, signer, website_url)
    signer.log(message, level="INFO" if ok else "WARNING")
    title = "成功" if ok else "待确认"
    await signer._send_bark_notification(
        action, f"WebView签到{title} - {action.bot_username}", message
    )

    threshold = action.auto_renew_threshold_days
    if threshold is None:
        return ok
    expires = home["membership"].get("expires_at")
    days = signer._get_emby_remaining_days({"expire_time": expires})
    if days is None or days > threshold:
        signer.log(f"Nebula 到期时间: {expires}，跳过续费")
        return ok
    try:
        latest = await _renew(client, home, action.renew_plan, session["user"]["id"])
        new_expiry = latest["membership"]["expires_at"]
        new_days = signer._get_emby_remaining_days({"expire_time": new_expiry})
        if new_days is None or new_days <= days:
            raise ValueError("未确认到期时间延长，请检查兑换记录")
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        signer.log(f"Nebula 续费失败: {exc}", level="WARNING")
        await signer._send_bark_notification(
            action, f"Emby自动续费失败 - {action.bot_username}", str(exc)
        )
        return False
    await signer._send_bark_notification(
        action, f"Emby自动续费成功 - {action.bot_username}", f"有效期至 {new_expiry}"
    )
    return ok
