import asyncio
import json
import pathlib
import sys
from datetime import datetime, timedelta, timezone
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from pyrogram import raw
from pyrogram.raw.types.messages.bot_callback_answer import BotCallbackAnswer
from pyrogram.types import (
    Chat,
    Folder,
    ForumTopic,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    Message,
    ReplyKeyboardMarkup,
    User,
    WebAppInfo,
)

from tests.telegram import make_dialog, make_photo, make_raw_topic
from tg_signer.config import (
    ChooseOptionByImageAction,
    ChooseOptionByTextAction,
    ClickKeyboardByTextAction,
    OpenWebAppByTextAction,
    ReplyByCalculationProblemAction,
    SendTextAction,
    SessionPanelCheckinAction,
    SignChatV3,
    SignConfigV3,
    WebAppApiCheckinAction,
    WebViewCheckinAction,
)
from tg_signer.core import (
    BaseUserWorker,
    ChatType,
    UserSigner,
    chat_has_forum_topics,
    get_client,
    readable_chat,
)


class TestBaseUserWorker:
    def test_initializes_defaults(self, signer_factory):
        worker = signer_factory(cls=BaseUserWorker, task_name=None)

        assert worker.task_name == "my_task"
        assert worker.context == {}
        assert pathlib.Path(worker.app.key).name == "acct"

    @pytest.mark.parametrize("closed_loop", [False, True])
    def test_creates_default_loop_when_needed(self, signer_factory, closed_loop):
        previous_loop = asyncio.get_event_loop()
        current_loop = None
        if closed_loop:
            current_loop = asyncio.new_event_loop()
            current_loop.close()
        asyncio.set_event_loop(current_loop)
        try:
            worker = signer_factory()
            assert worker.loop is asyncio.get_event_loop()
            assert not worker.loop.is_closed()
        finally:
            asyncio.get_event_loop().close()
            asyncio.set_event_loop(previous_loop)


def collect_outputs(monkeypatch, core):
    outputs = []

    def fake_print_to_user(message=""):
        outputs.append(message)

    monkeypatch.setattr(core, "print_to_user", fake_print_to_user)
    return outputs


def patch_client_methods(
    monkeypatch,
    core,
    *,
    start=None,
    stop=None,
    get_me=None,
    get_dialogs=None,
    get_folders=None,
    save_session_string=None,
):
    async def fake_start(self):
        await asyncio.sleep(0)

    async def fake_stop(self):
        await asyncio.sleep(0)

    async def fake_get_me(self):
        await asyncio.sleep(0)
        return User(id=123456)

    async def fake_get_dialogs(self, limit):
        del limit
        for _ in ():
            yield

    async def fake_get_folders(self):
        return []

    async def fake_save_session_string(self):
        await asyncio.sleep(0)

    monkeypatch.setattr(core.Client, "start", start or fake_start)
    monkeypatch.setattr(core.Client, "stop", stop or fake_stop)
    monkeypatch.setattr(core.Client, "get_me", get_me or fake_get_me)
    monkeypatch.setattr(core.Client, "get_dialogs", get_dialogs or fake_get_dialogs)
    monkeypatch.setattr(core.Client, "get_folders", get_folders or fake_get_folders)
    monkeypatch.setattr(
        core.Client,
        "save_session_string",
        save_session_string or fake_save_session_string,
    )


def setup_login_test(monkeypatch, core, dialogs):
    async def fake_get_dialogs(self, limit):
        del limit
        for chat in dialogs:
            yield make_dialog(chat=chat)

    patch_client_methods(monkeypatch, core, get_dialogs=fake_get_dialogs)
    return collect_outputs(monkeypatch, core)


def test_get_client_caching(tmp_path):
    """get_client should return the same instance for the same key and different
    instances for different keys.
    """
    import tg_signer.core as core

    name = "acct"
    client1 = get_client(name=name, workdir=tmp_path)
    client2 = get_client(name=name, workdir=tmp_path)
    assert client1 is client2

    # different name -> different key -> different instance
    client3 = get_client(name="other", workdir=tmp_path)
    assert client3 is not client1

    key = str(pathlib.Path(tmp_path).joinpath(name).resolve())
    assert key in core._CLIENT_INSTANCES


def test_get_client_isolated_by_workdir(tmp_path):
    client1 = get_client(name="acct", workdir=tmp_path / "one")
    client2 = get_client(name="acct", workdir=tmp_path / "two")

    assert client1 is not client2
    assert client1.key != client2.key


@pytest.mark.parametrize(
    ("chat_type", "expected"),
    [
        pytest.param(ChatType.FORUM, "论坛群组", id="forum"),
        pytest.param(ChatType.DIRECT, "频道私信", id="direct"),
    ],
)
def test_readable_chat_supports_new_chat_types(chat_type, expected):
    chat = Chat(
        id=-2001,
        title="test-chat",
        type=chat_type,
        username=None,
        first_name=None,
    )

    assert f"type: {expected}" in readable_chat(chat)


@pytest.mark.parametrize(
    ("chat", "expected"),
    [
        pytest.param(
            Chat(id=1, type="private", is_forum=False),
            False,
            id="private",
        ),
        pytest.param(
            Chat(id=1, type=None, is_forum=False),
            False,
            id="unknown",
        ),
    ],
)
def test_chat_has_forum_topics_returns_false_for_non_forum_chat(chat, expected):
    assert chat_has_forum_topics(chat) is expected


@pytest.mark.parametrize(
    "chat",
    [
        pytest.param(
            Chat(id=1, type=ChatType.SUPERGROUP, is_forum=True),
            id="forum-supergroup",
        ),
        pytest.param(
            Chat(id=1, type=ChatType.FORUM, is_forum=False),
            id="forum",
        ),
    ],
)
def test_chat_has_forum_topics_returns_true_for_forum_chat(chat):
    assert chat_has_forum_topics(chat) is True


def test_chat_has_forum_topics_returns_false_for_direct_chat():
    chat = Chat(id=1, type=ChatType.DIRECT, is_forum=False)

    assert chat_has_forum_topics(chat) is False


@pytest.mark.asyncio
async def test_client_context_manager_reference_counting_and_start_stop(
    monkeypatch, tmp_path
):
    """Test that entering/exiting the async context manager updates reference
    counts, calls start only once for nested entries, and calls stop after
    the final exit. We monkeypatch start/stop to avoid network operations.
    """
    import tg_signer.core as core

    start_stop_calls = []

    async def fake_start(self):
        # small yield to ensure proper async behavior
        await asyncio.sleep(0)
        start_stop_calls.append("start")
        self._fake_started = True

    async def fake_stop(self):
        await asyncio.sleep(0)
        start_stop_calls.append("stop")
        self._fake_started = False

    monkeypatch.setattr(core.Client, "start", fake_start)
    monkeypatch.setattr(core.Client, "stop", fake_stop)

    name = "acct"
    client = get_client(
        name=name,
        workdir=tmp_path,
    )
    key = client.key
    assert len(core._CLIENT_INSTANCES) == 1
    assert key in core._CLIENT_INSTANCES

    # enter outer context
    async with client as c1:
        assert c1 is client
        # refcount should be 1
        assert core._CLIENT_REFS[key] == 1
        assert getattr(client, "_fake_started", False) is True

        # nested enter should not call start again
        async with client as c2:
            assert c2 is client
            assert core._CLIENT_REFS[key] == 2
            assert getattr(client, "_fake_started", False) is True

        # after inner exit refcount back to 1 and still started
        assert core._CLIENT_REFS[key] == 1
        assert getattr(client, "_fake_started", False) is True

    # after outer exit refcount should be 0 and stop should have been called
    assert core._CLIENT_REFS[key] == 0
    assert getattr(client, "_fake_started", False) is False

    # ensure start and stop each called exactly once
    assert start_stop_calls.count("start") == 1
    assert start_stop_calls.count("stop") == 1

    # instance should be removed from cache after stop
    assert key not in core._CLIENT_INSTANCES


@pytest.mark.asyncio
async def test_client_context_manager_does_not_enter_when_start_fails(
    monkeypatch, tmp_path
):
    import tg_signer.core as core

    start_calls = 0

    async def fake_start(self):
        del self
        nonlocal start_calls
        start_calls += 1
        raise ConnectionError("temporary network issue")

    monkeypatch.setattr(core.Client, "start", fake_start)

    client = get_client(name="acct", workdir=tmp_path)
    key = client.key

    with pytest.raises(ConnectionError, match="temporary network issue"):
        async with client:
            pytest.fail("客户端启动失败后不应进入签到流程")

    assert start_calls == 1
    assert core._CLIENT_REFS[key] == 0
    assert core._CLIENT_INSTANCES[key] is client


@pytest.mark.asyncio
async def test_client_context_manager_ignores_connection_error_during_stop(
    monkeypatch, tmp_path
):
    import tg_signer.core as core

    stop_calls = 0

    async def fake_start(self):
        self._started = True

    async def fake_stop(self):
        del self
        nonlocal stop_calls
        stop_calls += 1
        raise ConnectionError("temporary network issue")

    monkeypatch.setattr(core.Client, "start", fake_start)
    monkeypatch.setattr(core.Client, "stop", fake_stop)

    client = get_client(name="acct", workdir=tmp_path)
    key = client.key

    async with client:
        assert core._CLIENT_REFS[key] == 1

    assert stop_calls == 1
    assert key not in core._CLIENT_INSTANCES


@pytest.mark.asyncio
async def test_login_bootstrap_is_shared_between_concurrent_workers(
    monkeypatch, signer_factory
):
    """Concurrent workers with the same account should only perform one
    get_me/get_dialogs login bootstrap.
    """
    import tg_signer.core as core

    calls = {"get_me": 0, "get_dialogs": 0, "save_session_string": 0}

    async def fake_get_me(self):
        calls["get_me"] += 1
        await asyncio.sleep(0)
        return User(id=123456)

    async def fake_get_dialogs(self, limit):
        del limit
        calls["get_dialogs"] += 1
        chat = Chat(
            id=10001,
            title="test-chat",
            type="private",
            username=None,
            first_name="test",
            last_name=None,
        )
        yield make_dialog(chat=chat)

    async def fake_save_session_string(self):
        calls["save_session_string"] += 1
        await asyncio.sleep(0)

    patch_client_methods(
        monkeypatch,
        core,
        get_me=fake_get_me,
        get_dialogs=fake_get_dialogs,
        save_session_string=fake_save_session_string,
    )

    signer1 = signer_factory(task_name="task_a")
    signer2 = signer_factory(
        task_name="task_b",
    )

    await asyncio.gather(
        signer1.login(num_of_dialogs=20, print_chat=False),
        signer2.login(num_of_dialogs=20, print_chat=False),
    )

    assert calls["get_me"] == 1
    assert calls["get_dialogs"] == 1
    assert calls["save_session_string"] == 1
    assert signer1.user.id == signer2.user.id == 123456


@pytest.mark.asyncio
@pytest.mark.parametrize("folder_selector", ["Sign", "7"])
async def test_login_loads_explicit_folder_chats(
    monkeypatch, signer_factory, folder_selector
):
    import tg_signer.core as core

    chat_a = Chat(
        id=1001,
        title="A",
        type="private",
        username="chat_a",
        first_name="A",
        last_name=None,
    )
    chat_b = Chat(
        id=1002,
        title="B",
        type="private",
        username="chat_b",
        first_name="B",
        last_name=None,
    )
    folder = Folder(
        id=7,
        name="Sign",
        pinned_chats=[chat_a, None],
        included_chats=[None, chat_a, chat_b],
        exclude_archived=True,
    )
    calls = {"get_dialogs": 0, "get_folders": 0}

    async def fake_get_dialogs(self, limit):
        del self, limit
        calls["get_dialogs"] += 1
        for _ in ():
            yield

    async def fake_get_folders(self):
        del self
        calls["get_folders"] += 1
        return [folder]

    patch_client_methods(
        monkeypatch,
        core,
        get_dialogs=fake_get_dialogs,
        get_folders=fake_get_folders,
    )
    outputs = collect_outputs(monkeypatch, core)
    signer = signer_factory()

    await signer.login(folder=folder_selector, print_chat=True)

    latest_chats_file = signer.get_user_dir(signer.user) / "latest_chats.json"
    latest_chats = json.loads(latest_chats_file.read_text(encoding="utf-8"))
    assert calls == {"get_dialogs": 0, "get_folders": 1}
    assert [chat["id"] for chat in latest_chats] == [1001, 1002]
    assert any("Folder: id: 7, name: Sign" in str(message) for message in outputs)


@pytest.mark.asyncio
async def test_login_rejects_folder_with_dynamic_rules(monkeypatch, signer_factory):
    import tg_signer.core as core

    folder = Folder(
        id=7,
        name="Personal",
        pinned_chats=[],
        included_chats=[],
        excluded_chats=[],
        include_contacts=True,
    )

    async def fake_get_folders(self):
        del self
        return [folder]

    patch_client_methods(monkeypatch, core, get_folders=fake_get_folders)
    signer = signer_factory()

    with pytest.raises(core.ChatFolderError, match="仅支持手动添加对话"):
        await signer.login(folder="Personal")


@pytest.mark.asyncio
async def test_login_reports_available_folders_when_selection_is_missing(
    monkeypatch, signer_factory
):
    import tg_signer.core as core

    folder = Folder(id=7, name="Sign")

    async def fake_get_folders(self):
        del self
        return [folder]

    patch_client_methods(monkeypatch, core, get_folders=fake_get_folders)
    signer = signer_factory()

    with pytest.raises(core.ChatFolderError, match="7:Sign"):
        await signer.login(folder="Missing")


def test_user_signer_load_sign_record_migrates_legacy_json(signer_factory):
    signer = signer_factory(task_name="linuxdo")
    signer.user = User(id=123456)
    legacy_record_file = signer.task_dir / "sign_record.json"
    legacy_record_file.write_text(
        json.dumps({"2026-03-17": "2026-03-17T06:00:00+08:00"}),
        encoding="utf-8",
    )

    records = signer.load_sign_record()

    assert records == {"2026-03-17": "2026-03-17T06:00:00+08:00"}
    assert signer.sign_record_store.load_records("linuxdo", "123456") == records


def test_user_signer_load_sign_record_logs_migration_hint(monkeypatch, signer_factory):
    signer = signer_factory(task_name="linuxdo")
    signer.user = User(id=123456)
    legacy_record_file = signer.task_dir / "sign_record.json"
    legacy_record_file.write_text(
        json.dumps({"2026-03-17": "2026-03-17T06:00:00+08:00"}),
        encoding="utf-8",
    )
    messages = []

    def fake_log(message, level="INFO", **kwargs):
        del kwargs
        messages.append((level, message))

    monkeypatch.setattr(signer, "log", fake_log)

    signer.load_sign_record()

    assert any(
        level == "WARNING" and "migrate-sign-records" in message
        for level, message in messages
    )


def test_user_signer_persist_sign_record_writes_sqlite_only_by_default(signer_factory):
    signer = signer_factory(task_name="linuxdo")
    signer.user = User(id=123456)
    sign_record = {}

    signer.persist_sign_record(
        sign_record,
        "2026-03-17",
        "2026-03-17T06:00:00+08:00",
    )

    assert sign_record == {"2026-03-17": "2026-03-17T06:00:00+08:00"}
    assert signer.sign_record_store.load_records("linuxdo", "123456") == sign_record
    assert not signer.sign_record_file.exists()


@pytest.mark.asyncio
async def test_login_skips_topics_for_non_forum_supergroup(monkeypatch, signer_factory):
    import tg_signer.core as core

    chat = Chat(
        id=-1001,
        title="plain-supergroup",
        type=core.ChatType.SUPERGROUP,
        username=None,
        first_name=None,
        last_name=None,
        is_forum=False,
    )
    outputs = setup_login_test(monkeypatch, core, [chat])

    signer = signer_factory()
    signer.get_forum_topics = AsyncMock(return_value=[])

    await signer.login(num_of_dialogs=20, print_chat=True)

    signer.get_forum_topics.assert_not_awaited()
    assert any("plain-supergroup" in str(message) for message in outputs)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chat_type", "is_forum"),
    [
        pytest.param(ChatType.SUPERGROUP, True, id="legacy-forum-supergroup"),
        pytest.param(ChatType.FORUM, False, id="forum"),
    ],
)
async def test_login_prints_topics_for_forum_chat(
    monkeypatch, signer_factory, chat_type, is_forum
):
    import tg_signer.core as core

    chat = Chat(
        id=-1002,
        title=f"{chat_type.name.lower()}-chat",
        type=chat_type,
        username=None,
        first_name=None,
        last_name=None,
        is_forum=is_forum,
    )
    outputs = setup_login_test(monkeypatch, core, [chat])

    signer = signer_factory()
    signer.get_forum_topics = AsyncMock(
        return_value=[
            ForumTopic(
                id=1,
                name="General",
                is_closed=False,
                is_pinned=False,
            )
        ]
    )

    await signer.login(num_of_dialogs=20, print_chat=True)

    signer.get_forum_topics.assert_awaited_once_with(chat.id, limit=20)
    assert any(
        "message_thread_id: 1, title: General" in str(message) for message in outputs
    )


@pytest.mark.asyncio
async def test_login_skips_topics_for_direct_chat(monkeypatch, signer_factory):
    import tg_signer.core as core

    chat = Chat(
        id=-1004,
        title="direct-chat",
        type=ChatType.DIRECT,
        username=None,
        first_name=None,
        last_name=None,
        is_forum=False,
    )
    outputs = setup_login_test(monkeypatch, core, [chat])

    signer = signer_factory()
    signer.get_forum_topics = AsyncMock(return_value=[])

    await signer.login(num_of_dialogs=20, print_chat=True)

    signer.get_forum_topics.assert_not_awaited()
    assert any("type: 频道私信" in str(message) for message in outputs)


@pytest.mark.asyncio
async def test_login_loads_forum_topics_after_dialog_fetch(monkeypatch, signer_factory):
    import tg_signer.core as core

    async def fake_get_dialogs(self, limit):
        del limit
        yield make_dialog(
            chat=Chat(
                id=-1005,
                title="forum-chat",
                type=core.ChatType.FORUM,
                username=None,
                first_name=None,
                last_name=None,
                is_forum=False,
            )
        )

    async def fake_get_forum_topics(self, chat_id, limit=20):
        del chat_id, limit
        yield ForumTopic(
            id=1,
            name="General",
            is_closed=False,
            is_pinned=False,
        )

    active_operation = None

    async def guarded_call(self, operation, call, **kwargs):
        del kwargs
        nonlocal active_operation
        assert active_operation is None, (
            f"nested api call detected: {active_operation} -> {operation}"
        )
        active_operation = operation
        try:
            return await call()
        finally:
            active_operation = None

    outputs = collect_outputs(monkeypatch, core)

    patch_client_methods(monkeypatch, core, get_dialogs=fake_get_dialogs)
    monkeypatch.setattr(core.Client, "get_forum_topics", fake_get_forum_topics)
    monkeypatch.setattr(core.BaseUserWorker, "_call_telegram_api", guarded_call)

    signer = signer_factory()

    await signer.login(num_of_dialogs=20, print_chat=True)

    assert any("message_thread_id: 1" in str(message) for message in outputs)


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["login", "list_topics"])
async def test_topic_output_uses_kurigram_parser(
    monkeypatch, signer_factory, entrypoint
):
    import tg_signer.core as core

    chat = Chat(id=-1005, title="forum-chat", type=ChatType.FORUM)
    outputs = setup_login_test(monkeypatch, core, [chat])
    signer = signer_factory()
    topic = raw.types.ForumTopic(
        id=7,
        date=0,
        peer=raw.types.PeerChannel(channel_id=5),
        title="Check-in",
        icon_color=0,
        top_message=10,
        read_inbox_max_id=0,
        read_outbox_max_id=0,
        unread_count=0,
        unread_mentions_count=0,
        unread_reactions_count=0,
        unread_poll_votes_count=0,
        from_id=raw.types.PeerUser(user_id=123456),
        notify_settings=raw.types.PeerNotifySettings(),
        closed=True,
        pinned=True,
    )
    response = raw.types.messages.ForumTopics(
        count=2,
        topics=[topic, raw.types.ForumTopicDeleted(id=8)],
        messages=[],
        chats=[],
        users=[],
        pts=0,
    )
    monkeypatch.setattr(signer.app, "resolve_peer", AsyncMock(return_value=topic.peer))
    monkeypatch.setattr(signer.app, "invoke", AsyncMock(return_value=response))

    if entrypoint == "login":
        await signer.login(num_of_dialogs=20, print_chat=True)
    else:
        topics = await signer.list_topics(chat.id)
        assert isinstance(topics[0], ForumTopic)
        assert topics[0].name == "Check-in"
        assert topics[1].is_deleted

    assert any(
        "message_thread_id: 7, title: Check-in, closed: True, pinned: True"
        in str(message)
        for message in outputs
    )
    assert any(
        "message_thread_id: 8, title: -, closed: False, pinned: False" in str(message)
        for message in outputs
    )


@pytest.mark.asyncio
async def test_client_get_forum_topics_handles_missing_top_message(
    monkeypatch, signer_factory
):
    signer = signer_factory()
    messages = [
        raw.types.Message(
            id=10,
            peer_id=raw.types.PeerChannel(channel_id=5),
            date=1767225600,
            message="latest",
        )
    ]
    response = raw.types.messages.ForumTopics(
        count=2,
        topics=[
            make_raw_topic(1, "A"),
            make_raw_topic(1, "A duplicate"),
            make_raw_topic(2, "B", top_message=99),
        ],
        messages=messages,
        users=[],
        chats=[
            raw.types.Channel(
                id=5,
                title="Topic test",
                photo=raw.types.ChatPhotoEmpty(),
                date=0,
                megagroup=True,
            )
        ],
        pts=0,
    )
    monkeypatch.setattr(
        signer.app,
        "resolve_peer",
        AsyncMock(return_value=raw.types.InputPeerChannel(channel_id=5, access_hash=1)),
    )
    invoke = AsyncMock(return_value=raw.core.TLObject.read(BytesIO(response.write())))
    monkeypatch.setattr(signer.app, "invoke", invoke)

    topics = await signer.get_forum_topics(-100123, limit=20)

    assert all(isinstance(topic, ForumTopic) for topic in topics)
    assert [topic.id for topic in topics] == [1, 2]
    assert isinstance(topics[0].top_message, Message)
    assert topics[1].top_message is None
    invoke.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("error_kind", ["timeout", "rpc"])
async def test_login_ignores_topic_lookup_failures(
    monkeypatch, signer_factory, error_kind
):
    import tg_signer.core as core

    chat = Chat(
        id=-1003,
        title="forum-supergroup",
        type=core.ChatType.SUPERGROUP,
        username=None,
        first_name=None,
        last_name=None,
        is_forum=True,
    )
    outputs = setup_login_test(monkeypatch, core, [chat])

    signer = signer_factory()
    if error_kind == "timeout":
        error = asyncio.TimeoutError()
    else:
        error = core.errors.RPCError("boom")
    signer.get_forum_topics = AsyncMock(side_effect=error)

    await signer.login(num_of_dialogs=20, print_chat=True)

    signer.get_forum_topics.assert_awaited_once_with(chat.id, limit=20)
    assert signer.user.id == 123456
    assert not any("message_thread_id:" in str(message) for message in outputs)


@pytest.mark.asyncio
async def test_call_telegram_api_retries_floodwait(monkeypatch, signer_factory):
    import tg_signer.core as core

    monkeypatch.setattr(core, "_API_MIN_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(core, "_API_FLOODWAIT_PADDING_SECONDS", 0.0)
    monkeypatch.setattr(core, "_API_MAX_FLOODWAIT_RETRIES", 2)

    waits = []
    real_sleep = core.asyncio.sleep

    async def fake_sleep(seconds):
        waits.append(seconds)
        await real_sleep(0)

    monkeypatch.setattr(core.asyncio, "sleep", fake_sleep)

    signer = signer_factory()

    called = 0

    async def flaky_api():
        nonlocal called
        called += 1
        if called == 1:
            raise core.errors.FloodWait(2)
        return "ok"

    result = await signer._call_telegram_api("test", flaky_api)

    assert result == "ok"
    assert called == 2
    assert waits == [2]


@pytest.mark.asyncio
async def test_call_telegram_api_raises_after_max_floodwait_retries(
    monkeypatch, signer_factory
):
    import tg_signer.core as core

    monkeypatch.setattr(core, "_API_MIN_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(core, "_API_FLOODWAIT_PADDING_SECONDS", 0.0)
    monkeypatch.setattr(core, "_API_MAX_FLOODWAIT_RETRIES", 1)

    waits = []
    real_sleep = core.asyncio.sleep

    async def fake_sleep(seconds):
        waits.append(seconds)
        await real_sleep(0)

    monkeypatch.setattr(core.asyncio, "sleep", fake_sleep)

    signer = signer_factory()
    called = 0

    async def always_floodwait():
        nonlocal called
        called += 1
        raise core.errors.FloodWait(2)

    with pytest.raises(core.errors.FloodWait):
        await signer._call_telegram_api("test", always_floodwait)

    assert called == 2
    assert waits == [2]
    assert signer.app.key in core._API_LAST_CALL_AT


@pytest.mark.asyncio
async def test_call_telegram_api_without_floodwait_retry_raises_immediately(
    monkeypatch, signer_factory
):
    import tg_signer.core as core

    monkeypatch.setattr(core, "_API_MIN_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(core, "_API_FLOODWAIT_PADDING_SECONDS", 0.0)

    waits = []
    real_sleep = core.asyncio.sleep

    async def fake_sleep(seconds):
        waits.append(seconds)
        await real_sleep(0)

    monkeypatch.setattr(core.asyncio, "sleep", fake_sleep)

    signer = signer_factory()

    async def floodwait_once():
        raise core.errors.FloodWait(3)

    with pytest.raises(core.errors.FloodWait):
        await signer._call_telegram_api(
            "test",
            floodwait_once,
            retry_on_floodwait=False,
        )

    assert waits == []
    assert signer.app.key in core._API_LAST_CALL_AT


@pytest.mark.asyncio
async def test_call_telegram_api_is_serialized_for_same_account(
    monkeypatch, signer_factory
):
    import tg_signer.core as core

    monkeypatch.setattr(core, "_API_MIN_INTERVAL_SECONDS", 0.0)

    signer1 = signer_factory(task_name="task_a")
    signer2 = signer_factory(task_name="task_b")

    active = 0
    max_active = 0

    async def critical_api():
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0)
        active -= 1
        return "done"

    await asyncio.gather(
        signer1._call_telegram_api("critical", critical_api),
        signer2._call_telegram_api("critical", critical_api),
    )

    assert max_active == 1


@pytest.mark.asyncio
async def test_click_keyboard_by_text_ignores_webapp_button(monkeypatch, tmp_path):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )

    called = False

    async def fake_request_callback_answer(*args, **kwargs):
        nonlocal called
        del args, kwargs
        called = True

    monkeypatch.setattr(signer, "request_callback_answer", fake_request_callback_answer)

    message = SimpleNamespace(
        chat=SimpleNamespace(id=123),
        id=456,
        reply_markup=InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton(
                        "🎯 签到", web_app=WebAppInfo(url="https://example.com")
                    )
                ]
            ]
        ),
    )

    ok = await signer._click_keyboard_by_text(
        ClickKeyboardByTextAction(text="🎯 签到"), message
    )

    assert ok is False
    assert called is False


@pytest.mark.asyncio
async def test_click_keyboard_by_text_sends_reply_keyboard_button(tmp_path):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )
    sent = []

    async def fake_send_message(
        chat_id, text, delete_after=None, message_thread_id=None
    ):
        sent.append((chat_id, text, delete_after, message_thread_id))

    signer.send_message = fake_send_message
    message = SimpleNamespace(
        chat=SimpleNamespace(id=123),
        id=456,
        message_thread_id=None,
        reply_markup=ReplyKeyboardMarkup(
            [[KeyboardButton("🛡️ 开始验证")]],
            resize_keyboard=True,
        ),
    )

    ok = await signer._click_keyboard_by_text(
        ClickKeyboardByTextAction(text="开始验证"),
        message,
    )

    assert ok is True
    assert sent == [(123, "🛡️ 开始验证", None, None)]


@pytest.mark.asyncio
async def test_click_keyboard_by_text_does_not_send_webapp_button(tmp_path):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )
    sent = []

    async def fake_send_message(*args, **kwargs):
        sent.append((args, kwargs))

    signer.send_message = fake_send_message
    message = SimpleNamespace(
        chat=SimpleNamespace(id=123),
        id=456,
        message_thread_id=None,
        reply_markup=ReplyKeyboardMarkup(
            [
                [
                    KeyboardButton(
                        "🛡️ 开始验证",
                        web_app=WebAppInfo(url="https://verify.example"),
                    )
                ]
            ],
            resize_keyboard=True,
        ),
    )

    ok = await signer._click_keyboard_by_text(
        ClickKeyboardByTextAction(text="开始验证"),
        message,
    )

    assert ok is False
    assert sent == []


@pytest.mark.asyncio
async def test_click_keyboard_by_text_repeats_until_button_disappears(
    monkeypatch, tmp_path
):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )
    signer.context = signer.ensure_ctx()

    route_key = signer.get_route_key(123, None)
    click_count = 0

    message = SimpleNamespace(
        chat=SimpleNamespace(id=123),
        id=456,
        message_thread_id=None,
        reply_markup=InlineKeyboardMarkup(
            [[InlineKeyboardButton("🎯 签到", callback_data="sign")]]
        ),
    )
    signer.context.chat_messages[route_key][message.id] = message

    async def fake_request_callback_answer(*args, **kwargs):
        nonlocal click_count
        del args, kwargs
        click_count += 1
        if click_count >= 3:
            signer.context.chat_messages[route_key][message.id] = SimpleNamespace(
                chat=SimpleNamespace(id=123),
                id=456,
                message_thread_id=None,
                reply_markup=None,
            )
        return True

    monkeypatch.setattr(signer, "request_callback_answer", fake_request_callback_answer)

    ok = await signer._click_keyboard_by_text(
        ClickKeyboardByTextAction(
            text="🎯 签到",
            repeat_until_complete=True,
            repeat_interval=0,
            repeat_timeout=0.2,
        ),
        message,
    )

    assert ok is True
    assert click_count == 3


@pytest.mark.asyncio
async def test_click_keyboard_by_text_stops_on_already_done_popup(tmp_path):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )
    signer.context = signer.ensure_ctx()
    route_key = signer.get_route_key(123, None)

    message = SimpleNamespace(
        chat=SimpleNamespace(id=123),
        id=456,
        message_thread_id=None,
        reply_markup=InlineKeyboardMarkup(
            [[InlineKeyboardButton("🎯 留下记录", callback_data="sign")]]
        ),
    )
    signer.context.chat_messages[route_key][message.id] = message

    async def fake_request_callback_answer(*args, **kwargs):
        del args, kwargs
        return BotCallbackAnswer(
            cache_time=0,
            alert=True,
            message="您今天已经签过到了！签到是无聊的活动哦。",
        )

    signer.request_callback_answer = fake_request_callback_answer

    ok = await signer._click_keyboard_by_text(
        ClickKeyboardByTextAction(
            text="🎯",
            repeat_until_complete=True,
            repeat_interval=0,
            repeat_timeout=0.2,
        ),
        message,
    )

    assert ok is True


@pytest.mark.asyncio
async def test_click_keyboard_by_text_stops_on_success_message(tmp_path):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )
    signer.context = signer.ensure_ctx()

    route_key = signer.get_route_key(123, None)
    click_count = 0

    message = SimpleNamespace(
        chat=SimpleNamespace(id=123),
        id=456,
        message_thread_id=None,
        text=None,
        caption=None,
        reply_markup=InlineKeyboardMarkup(
            [[InlineKeyboardButton("🎯 留下记录", callback_data="sign")]]
        ),
    )
    signer.context.chat_messages[route_key][message.id] = message

    async def fake_request_callback_answer(*args, **kwargs):
        nonlocal click_count
        del args, kwargs
        click_count += 1
        signer.context.chat_messages[route_key][789] = SimpleNamespace(
            chat=SimpleNamespace(id=123),
            id=789,
            message_thread_id=None,
            text="🎉 签​到​成​功 | 3 问币\n💴 当前持有 | 250 问币\n⏳ 签到日期 | 2026-03-31",
            caption=None,
            reply_markup=None,
        )
        return BotCallbackAnswer(cache_time=0, alert=False, message=None)

    signer.request_callback_answer = fake_request_callback_answer

    ok = await signer._click_keyboard_by_text(
        ClickKeyboardByTextAction(
            text="🎯",
            repeat_until_complete=True,
            repeat_interval=0.2,
            repeat_timeout=0.5,
        ),
        message,
    )

    assert ok is True
    assert click_count == 1


@pytest.mark.asyncio
async def test_click_keyboard_by_text_non_repeat_handles_timeout_with_success_message(
    monkeypatch, tmp_path
):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )
    signer.context = signer.ensure_ctx()

    route_key = signer.get_route_key(123, None)
    message = SimpleNamespace(
        chat=SimpleNamespace(id=123),
        id=456,
        message_thread_id=None,
        text=None,
        caption=None,
        reply_markup=InlineKeyboardMarkup(
            [[InlineKeyboardButton("🎯 签到", callback_data="sign")]]
        ),
    )
    signer.context.chat_messages[route_key][message.id] = message

    async def fake_request_callback_answer(*args, **kwargs):
        del args, kwargs
        signer.context.chat_messages[route_key][789] = SimpleNamespace(
            chat=SimpleNamespace(id=123),
            id=789,
            message_thread_id=None,
            text="🎉 签到成功 | 11 OK币\n💴 当前持有 | 657 OK币\n⏳ 签到日期 | 2026-05-18",
            caption=None,
            reply_markup=None,
        )
        return None

    async def fake_sleep(_seconds):
        return None

    monkeypatch.setattr(signer, "request_callback_answer", fake_request_callback_answer)
    monkeypatch.setattr("tg_signer.core.asyncio.sleep", fake_sleep)

    ok = await signer._click_keyboard_by_text(
        ClickKeyboardByTextAction(text="🎯 签到"),
        message,
    )

    assert ok is True


@pytest.mark.asyncio
async def test_click_keyboard_by_text_non_repeat_handles_timeout_with_message_edit(
    monkeypatch, tmp_path
):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )
    signer.context = signer.ensure_ctx()

    route_key = signer.get_route_key(123, None)
    message = SimpleNamespace(
        chat=SimpleNamespace(id=123),
        id=456,
        message_thread_id=None,
        text=None,
        caption=None,
        reply_markup=InlineKeyboardMarkup(
            [[InlineKeyboardButton("👥个人信息", callback_data="profile")]]
        ),
    )
    signer.context.chat_messages[route_key][message.id] = message

    async def fake_request_callback_answer(*args, **kwargs):
        del args, kwargs
        signer.context.chat_messages[route_key][456] = SimpleNamespace(
            chat=SimpleNamespace(id=123),
            id=456,
            message_thread_id=None,
            text="用户信息",
            caption=None,
            reply_markup=InlineKeyboardMarkup(
                [[InlineKeyboardButton("🎊签到", callback_data="sign")]]
            ),
        )
        return None

    async def fake_sleep(_seconds):
        return None

    monkeypatch.setattr(signer, "request_callback_answer", fake_request_callback_answer)
    monkeypatch.setattr("tg_signer.core.asyncio.sleep", fake_sleep)

    ok = await signer._click_keyboard_by_text(
        ClickKeyboardByTextAction(text="👥个人信息"),
        message,
    )

    assert ok is True


@pytest.mark.asyncio
async def test_choose_option_by_text_clicks_selected_button(monkeypatch, tmp_path):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )

    class DummyAiTools:
        async def choose_option_by_text(self, query, options):
            assert "请依次点击下方按钮补全全诗句" in query
            assert [text for _, text in options] == ["闲", "僧", "贫", "半"]
            return 1

    callback_calls = []

    async def fake_request_callback_answer(app, chat_id, message_id, callback_data):
        del app
        callback_calls.append((chat_id, message_id, callback_data))
        return True

    monkeypatch.setattr(signer, "get_ai_tools", lambda: DummyAiTools())
    monkeypatch.setattr(signer, "request_callback_answer", fake_request_callback_answer)

    message = SimpleNamespace(
        chat=SimpleNamespace(id=123),
        id=456,
        text="请依次点击下方按钮补全全诗句：\n诚知此恨人人有，贫贱夫妻百事哀。",
        caption=None,
        reply_markup=InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("闲", callback_data="a"),
                    InlineKeyboardButton("僧", callback_data="b"),
                    InlineKeyboardButton("贫", callback_data="c"),
                    InlineKeyboardButton("半", callback_data="d"),
                ]
            ]
        ),
    )

    ok = await signer._choose_option_by_text(ChooseOptionByTextAction(), message)

    assert ok is True
    assert callback_calls == [(123, 456, "b")]


@pytest.mark.asyncio
async def test_choose_option_by_text_clicks_emoji_target_sequence(
    monkeypatch, tmp_path
):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )

    buttons = [
        InlineKeyboardButton("⚪️", callback_data="egg"),
        InlineKeyboardButton("😼", callback_data="cat"),
        InlineKeyboardButton("🤫", callback_data="quiet"),
        InlineKeyboardButton("☑️", callback_data="check"),
        InlineKeyboardButton("🎾", callback_data="ball"),
        InlineKeyboardButton("🔒", callback_data="lock"),
        InlineKeyboardButton("😢", callback_data="cry"),
        InlineKeyboardButton("🥶", callback_data="cold"),
        InlineKeyboardButton("🍑", callback_data="peach"),
    ]
    message = SimpleNamespace(
        chat=SimpleNamespace(id=123),
        id=456,
        message_thread_id=None,
        text=(
            "🤖 人机验证\n"
            "请在 180 秒内按照下面目标序列从左往右依次点击：\n\n"
            "🤫 😢 🍑 ⚪ 🔒"
        ),
        caption=None,
        reply_markup=InlineKeyboardMarkup([buttons[0:3], buttons[3:6], buttons[6:9]]),
    )
    callback_calls = []

    async def fake_request_callback_answer(app, chat_id, message_id, callback_data):
        del app
        callback_calls.append((chat_id, message_id, callback_data))
        return None

    async def fake_latest_message(_message):
        return message

    def fail_if_ai_is_used():
        raise AssertionError("Emoji 目标序列不应调用大模型")

    async def fake_sleep(_seconds):
        return None

    monkeypatch.setattr(signer, "get_ai_tools", fail_if_ai_is_used)
    monkeypatch.setattr(signer, "request_callback_answer", fake_request_callback_answer)
    monkeypatch.setattr(signer, "_get_latest_text_choice_message", fake_latest_message)
    monkeypatch.setattr("tg_signer.core.asyncio.sleep", fake_sleep)

    ok = await signer._choose_option_by_text(ChooseOptionByTextAction(), message)

    assert ok is True
    assert callback_calls == [
        (123, 456, "quiet"),
        (123, 456, "cry"),
        (123, 456, "peach"),
        (123, 456, "egg"),
        (123, 456, "lock"),
    ]


def test_extract_ordered_button_sequence_reverses_right_to_left(tmp_path):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )

    sequence = signer._extract_ordered_button_sequence(
        "请按照下面目标序列从 右往左 依次点击：\n\n🚗 🍹 🗺️ 🍍 🤫",
        ["🍍", "7", "🗺️", "Y", "🍹", "B", "🚗", "🤫", "🪜"],
    )

    assert sequence == ["🤫", "🍍", "🗺️", "🍹", "🚗"]


def test_extract_ordered_button_sequence_supports_direct_click_prompt(tmp_path):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )

    sequence = signer._extract_ordered_button_sequence(
        "🛡️ 签到安全验证\n请在 60 秒内按顺序点击：🐙 → 🐼",
        ["🦁", "🐙", "🐸", "🐼"],
    )

    assert sequence == ["🐙", "🐼"]


@pytest.mark.asyncio
async def test_choose_option_by_text_handles_multi_blank_prompt(monkeypatch, tmp_path):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )
    signer.context = signer.ensure_ctx()
    route_key = signer.get_route_key(123, None)

    first_message = SimpleNamespace(
        chat=SimpleNamespace(id=123),
        id=456,
        message_thread_id=None,
        text=(
            "请依次点击下方按钮补全诗句：\n"
            "离恨远萦杨柳，梦魂░绕░花。\n"
            "出自：刘迎《乌夜啼·离恨远萦杨柳》"
        ),
        caption=None,
        reply_markup=InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("长", callback_data="a"),
                    InlineKeyboardButton("梨", callback_data="b"),
                ]
            ]
        ),
    )
    second_message = SimpleNamespace(
        chat=SimpleNamespace(id=123),
        id=456,
        message_thread_id=None,
        text="请继续点击补全诗句：\n离恨远萦杨柳，梦魂长绕░花。",
        caption=None,
        reply_markup=InlineKeyboardMarkup(
            [[InlineKeyboardButton("梨", callback_data="b")]]
        ),
    )
    final_message = SimpleNamespace(
        chat=SimpleNamespace(id=123),
        id=456,
        message_thread_id=None,
        text="✅ 验证通过：离恨远萦杨柳，梦魂长绕梨花。\n🎉 签到成功 | 3 牛币",
        caption=None,
        reply_markup=None,
    )
    signer.context.chat_messages[route_key][456] = first_message

    class DummyAiTools:
        def __init__(self):
            self.calls = 0

        async def choose_option_by_text(self, query, options):
            self.calls += 1
            if self.calls == 1:
                assert "梦魂░绕░花" in query
                assert [text for _, text in options] == ["长", "梨"]
                return 0
            assert "梦魂长绕░花" in query
            assert [text for _, text in options] == ["梨"]
            return 0

    ai_tools = DummyAiTools()
    callback_calls = []

    async def fake_request_callback_answer(app, chat_id, message_id, callback_data):
        del app
        callback_calls.append((chat_id, message_id, callback_data))
        if len(callback_calls) == 1:
            signer.context.chat_messages[route_key][456] = second_message
            return BotCallbackAnswer(
                cache_time=0,
                alert=False,
                message="已选：长，请继续",
            )
        signer.context.chat_messages[route_key][456] = final_message
        return BotCallbackAnswer(
            cache_time=0,
            alert=False,
            message="签到成功！获得 3 牛币",
        )

    async def fake_sleep(_seconds):
        return None

    monkeypatch.setattr(signer, "get_ai_tools", lambda: ai_tools)
    monkeypatch.setattr(signer, "request_callback_answer", fake_request_callback_answer)
    monkeypatch.setattr("tg_signer.core.asyncio.sleep", fake_sleep)

    ok = await signer._choose_option_by_text(ChooseOptionByTextAction(), first_message)

    assert ok is True
    assert callback_calls == [(123, 456, "a"), (123, 456, "b")]


@pytest.mark.asyncio
async def test_click_keyboard_by_text_uses_default_done_keywords_as_fallback(
    monkeypatch, tmp_path
):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )
    signer.context = signer.ensure_ctx()
    route_key = signer.get_route_key(123, None)

    message = SimpleNamespace(
        chat=SimpleNamespace(id=123),
        id=456,
        message_thread_id=None,
        text="用户面板",
        caption=None,
        reply_markup=InlineKeyboardMarkup(
            [[InlineKeyboardButton("🎯 数据存档", callback_data="sign")]]
        ),
    )
    signer.context.chat_messages[route_key][456] = message
    callback_calls = []

    async def fake_request_callback_answer(app, chat_id, message_id, callback_data):
        del app
        callback_calls.append((chat_id, message_id, callback_data))
        signer.context.chat_messages[route_key][456] = SimpleNamespace(
            chat=SimpleNamespace(id=123),
            id=456,
            message_thread_id=None,
            text="用户面板",
            caption=None,
            reply_markup=InlineKeyboardMarkup(
                [[InlineKeyboardButton("🎯 数据存档", callback_data="sign")]]
            ),
        )
        return BotCallbackAnswer(
            cache_time=0,
            alert=False,
            message="⭕ 您今天已经签过到了！签到是无聊的活动哦。",
        )

    async def fake_sleep(_seconds):
        return None

    monkeypatch.setattr(signer, "request_callback_answer", fake_request_callback_answer)
    monkeypatch.setattr("tg_signer.core.asyncio.sleep", fake_sleep)

    ok = await signer._click_keyboard_by_text(
        ClickKeyboardByTextAction(
            text="🎯",
            repeat_until_complete=True,
            repeat_interval=0.8,
            repeat_timeout=8.0,
            success_text="签到成功",
            already_done_text="今天已经签到过了",
        ),
        message,
    )

    assert ok is True
    assert callback_calls == [(123, 456, "sign")]


@pytest.mark.asyncio
async def test_choose_option_by_text_fetches_latest_edited_message(
    monkeypatch, tmp_path
):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )
    signer.context = signer.ensure_ctx()
    route_key = signer.get_route_key(123, None)

    first_message = SimpleNamespace(
        chat=SimpleNamespace(id=123),
        id=456,
        message_thread_id=None,
        text=(
            "请依次点击下方按钮补全诗句：\n"
            "草木也知░，韶░竟白头。\n"
            "出自：曹雪芹《唐多令·柳絮》"
        ),
        caption=None,
        reply_markup=InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("映", callback_data="a"),
                    InlineKeyboardButton("华", callback_data="b"),
                    InlineKeyboardButton("愁", callback_data="c"),
                ]
            ]
        ),
    )
    second_message = SimpleNamespace(
        chat=SimpleNamespace(id=123),
        id=456,
        message_thread_id=None,
        text="请继续点击补全诗句：\n草木也知愁，韶░竟白头。",
        caption=None,
        reply_markup=InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("映", callback_data="a"),
                    InlineKeyboardButton("华", callback_data="b"),
                ]
            ]
        ),
    )
    final_message = SimpleNamespace(
        chat=SimpleNamespace(id=123),
        id=456,
        message_thread_id=None,
        text="✅ 验证通过：草木也知愁，韶华竟白头。\n🎉 签到成功 | 3 牛币",
        caption=None,
        reply_markup=None,
    )
    signer.context.chat_messages[route_key][456] = first_message

    class DummyAiTools:
        def __init__(self):
            self.calls = 0

        async def choose_option_by_text(self, query, options):
            self.calls += 1
            if self.calls == 1:
                assert "草木也知░，韶░竟白头" in query
                assert [text for _, text in options] == ["映", "华", "愁"]
                return 2
            assert "草木也知愁，韶░竟白头" in query
            assert [text for _, text in options] == ["映", "华"]
            return 1

    ai_tools = DummyAiTools()
    callback_calls = []
    latest_message = first_message

    async def fake_request_callback_answer(app, chat_id, message_id, callback_data):
        nonlocal latest_message
        del app
        callback_calls.append((chat_id, message_id, callback_data))
        if len(callback_calls) == 1:
            latest_message = second_message
            return BotCallbackAnswer(
                cache_time=0,
                alert=False,
                message="已选：愁，请继续",
            )
        latest_message = final_message
        return BotCallbackAnswer(
            cache_time=0,
            alert=False,
            message="已选：华，验证中",
        )

    async def fake_get_messages(chat_id, message_id):
        assert chat_id == 123
        assert message_id == 456
        return latest_message

    async def fake_sleep(_seconds):
        return None

    async def fake_call_telegram_api(_name, func):
        return await func()

    monkeypatch.setattr(signer, "get_ai_tools", lambda: ai_tools)
    monkeypatch.setattr(signer, "request_callback_answer", fake_request_callback_answer)
    monkeypatch.setattr(signer.app, "get_messages", fake_get_messages)
    monkeypatch.setattr(signer, "_call_telegram_api", fake_call_telegram_api)
    monkeypatch.setattr("tg_signer.core.asyncio.sleep", fake_sleep)

    ok = await signer._choose_option_by_text(ChooseOptionByTextAction(), first_message)

    assert ok is True
    assert ai_tools.calls == 2
    assert callback_calls == [(123, 456, "c"), (123, 456, "b")]
    assert signer.context.chat_messages[route_key][456] is not first_message


@pytest.mark.asyncio
async def test_choose_option_by_text_sends_reply_keyboard_text(monkeypatch, tmp_path):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )
    signer.context = signer.ensure_ctx()
    route_key = signer.get_route_key(123, None)

    first_message = SimpleNamespace(
        chat=SimpleNamespace(id=123),
        id=456,
        message_thread_id=None,
        text="请继续点击补全全诗句：\n草木也知愁，韶华竟白头。",
        caption=None,
        reply_markup=ReplyKeyboardMarkup(
            keyboard=[
                [KeyboardButton("映"), KeyboardButton("华")],
                [KeyboardButton("尘"), KeyboardButton("从")],
            ],
            resize_keyboard=True,
        ),
    )
    final_message = SimpleNamespace(
        chat=SimpleNamespace(id=123),
        id=789,
        message_thread_id=None,
        text="✅ 验证通过\n🎉 签到成功 | 3 牛币",
        caption=None,
        reply_markup=None,
    )
    signer.context.chat_messages[route_key][456] = first_message

    class DummyAiTools:
        async def choose_option_by_text(self, query, options):
            assert "草木也知愁" in query
            assert [text for _, text in options] == ["映", "华", "尘", "从"]
            return 1

    send_calls = []

    async def fake_send_message(
        chat_id, text, delete_after=None, message_thread_id=None, **kwargs
    ):
        del delete_after, kwargs
        send_calls.append((chat_id, text, message_thread_id))
        signer.context.chat_messages[route_key][789] = final_message
        return None

    async def fake_sleep(_seconds):
        return None

    monkeypatch.setattr(signer, "get_ai_tools", lambda: DummyAiTools())
    monkeypatch.setattr(signer, "send_message", fake_send_message)
    monkeypatch.setattr("tg_signer.core.asyncio.sleep", fake_sleep)

    ok = await signer._choose_option_by_text(ChooseOptionByTextAction(), first_message)

    assert ok is True
    assert send_calls == [(123, "华", None)]


@pytest.mark.asyncio
async def test_open_webapp_by_text_uses_button_and_runs_page_action(
    monkeypatch, tmp_path
):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )

    seen = {}

    async def fake_get_webview_url(message, button):
        seen["message"] = message
        seen["button"] = button
        return "https://example.com/auth"

    async def fake_run_webapp(action, webview_url, route_key=None, **kwargs):
        del kwargs
        seen["action"] = action
        seen["webview_url"] = webview_url
        seen["route_key"] = route_key
        return True

    monkeypatch.setattr(signer, "_get_webview_url_from_button", fake_get_webview_url)
    monkeypatch.setattr(signer, "_run_webapp_page_action", fake_run_webapp)

    message = SimpleNamespace(
        chat=SimpleNamespace(id=123),
        id=456,
        reply_markup=InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton(
                        "🎯 签到", web_app=WebAppInfo(url="https://example.com")
                    )
                ]
            ]
        ),
    )
    action = OpenWebAppByTextAction(
        text="🎯 签到",
        page_button_text="验证并签到",
        response_url_contains="/auth/checkin/submit",
        success_text="签到成功",
    )

    ok = await signer._open_webapp_by_text(action, message)

    assert ok is True
    assert seen["message"] is message
    assert seen["button"].text == "🎯 签到"
    assert seen["action"] == action
    assert seen["webview_url"] == "https://example.com/auth"
    assert seen["route_key"] == signer.get_route_key(123, None)


@pytest.mark.asyncio
async def test_open_webapp_by_text_clicks_callback_button(monkeypatch, tmp_path):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )

    seen = {}

    async def fake_request_callback_answer(app, chat_id, message_id, callback_data):
        seen["app"] = app
        assert chat_id == 123
        assert message_id == 456
        assert callback_data == "sign"
        return BotCallbackAnswer(cache_time=0, alert=False, message=None)

    monkeypatch.setattr(signer, "request_callback_answer", fake_request_callback_answer)

    message = SimpleNamespace(
        chat=SimpleNamespace(id=123),
        id=456,
        reply_markup=InlineKeyboardMarkup(
            [[InlineKeyboardButton("🎯 签到", callback_data="sign")]]
        ),
    )
    action = OpenWebAppByTextAction(
        text="🎯 签到",
        page_button_text="验证并签到",
        response_url_contains="/auth/checkin/submit",
        success_text="签到成功",
    )

    ok = await signer._open_webapp_by_text(action, message)

    assert ok is True
    assert seen["app"] is signer.app


@pytest.mark.asyncio
async def test_open_webapp_by_text_uses_reply_webapp_button(monkeypatch, tmp_path):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )

    seen = {}

    async def fake_get_webview_url(message, button):
        seen["message"] = message
        seen["button"] = button
        return "https://verify.example/auth"

    async def fake_run_webapp(action, webview_url, route_key=None, **kwargs):
        del kwargs
        seen["action"] = action
        seen["webview_url"] = webview_url
        seen["route_key"] = route_key
        return True

    monkeypatch.setattr(signer, "_get_webview_url_from_button", fake_get_webview_url)
    monkeypatch.setattr(signer, "_run_webapp_page_action", fake_run_webapp)

    message = SimpleNamespace(
        chat=SimpleNamespace(id=123),
        id=456,
        reply_markup=ReplyKeyboardMarkup(
            [
                [
                    KeyboardButton(
                        "🛡️ 开始验证",
                        web_app=WebAppInfo(url="https://verify.example"),
                    )
                ]
            ],
            resize_keyboard=True,
        ),
    )
    action = OpenWebAppByTextAction(
        text="开始验证",
        telegram_success_text="签到成功",
    )

    ok = await signer._open_webapp_by_text(action, message)

    assert ok is True
    assert seen["message"] is message
    assert seen["button"].text == "🛡️ 开始验证"
    assert seen["action"] is action
    assert seen["webview_url"] == "https://verify.example/auth"
    assert seen["route_key"] == signer.get_route_key(123, None)


@pytest.mark.asyncio
async def test_wait_for_webapp_telegram_success_matches_chat_message(tmp_path):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )
    signer.context = signer.ensure_ctx()
    route_key = signer.get_route_key(123, None)
    signer.context.chat_messages[route_key][1] = SimpleNamespace(
        text="🎉 签到成功 | 5 金币\n💴 当前持有 | 13 金币\n⏳ 签到日期 | 2026-04-02",
        caption=None,
        reply_markup=None,
    )

    action = OpenWebAppByTextAction(
        text="🎯 签到",
        page_button_text="验证并签到",
        telegram_success_text="签到成功",
        telegram_success_timeout=1,
    )

    ok = await signer._wait_for_webapp_telegram_success(route_key, action)

    assert ok is True


@pytest.mark.asyncio
async def test_run_webapp_page_action_waits_for_telegram_success(monkeypatch, tmp_path):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )
    signer.context = signer.ensure_ctx()
    route_key = signer.get_route_key(123, None)

    action = OpenWebAppByTextAction(
        text="🎯 签到",
        page_button_text="验证并签到",
        success_text="签到成功，奖励已发放。",
        telegram_success_text="签到成功",
        telegram_success_timeout=1,
        turnstile_enabled=False,
    )

    class FakeButton:
        def __init__(self):
            self.first = self

        async def wait_for(self, **kwargs):
            return None

        async def click(self, **kwargs):
            signer.context.chat_messages[route_key][1] = SimpleNamespace(
                text="🎉 签到成功 | 5 金币",
                caption=None,
                reply_markup=None,
            )
            return None

    class FakeTextLocator:
        def __init__(self, action_text):
            self.action_text = action_text
            self.first = self

        async def wait_for(self, **kwargs):
            return None

    class FakePage:
        def on(self, *args, **kwargs):
            return None

        async def add_init_script(self, *args, **kwargs):
            return None

        async def goto(self, *args, **kwargs):
            return None

        def get_by_role(self, *args, **kwargs):
            return FakeButton()

        def get_by_text(self, text, exact=False):
            del exact
            return FakeTextLocator(text)

    class FakeBrowser:
        async def new_page(self):
            return FakePage()

        async def close(self):
            return None

    class FakeChromium:
        async def launch(self, headless=True):
            return FakeBrowser()

    class FakePlaywright:
        chromium = FakeChromium()

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    import sys
    import types

    fake_async_api = types.SimpleNamespace(
        TimeoutError=TimeoutError,
        async_playwright=lambda: FakePlaywright(),
    )
    monkeypatch.setitem(sys.modules, "playwright.async_api", fake_async_api)
    monkeypatch.setattr(
        signer, "_maybe_solve_webapp_captcha", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(
        signer, "_handle_turnstile_after_button_click", AsyncMock(return_value=None)
    )

    ok = await signer._run_webapp_page_action(
        action,
        "https://example.com/auth",
        route_key=route_key,
    )

    assert ok is True


@pytest.mark.asyncio
@pytest.mark.parametrize("return_bot", [False, True])
async def test_run_webapp_page_action_waits_without_page_button(
    monkeypatch, tmp_path, return_bot
):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )
    signer.context = signer.ensure_ctx()
    route_key = signer.get_route_key(123, None)
    signer.context.chat_messages[route_key][1] = SimpleNamespace(
        text="🎉 签到成功",
        caption=None,
        reply_markup=None,
    )

    action = OpenWebAppByTextAction(
        text="开始验证",
        telegram_success_text="签到成功",
        telegram_success_timeout=1,
        turnstile_enabled=True,
        page_button_text=None,
    )

    class FakePage:
        def on(self, *args, **kwargs):
            return None

        async def add_init_script(self, *args, **kwargs):
            return None

        async def goto(self, *args, **kwargs):
            return None

    class FakeBrowser:
        async def new_page(self):
            return FakePage()

        async def close(self):
            return None

    class FakeChromium:
        async def launch(self, headless=True):
            return FakeBrowser()

    class FakePlaywright:
        chromium = FakeChromium()

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    import sys
    import types

    fake_async_api = types.SimpleNamespace(
        TimeoutError=TimeoutError,
        async_playwright=lambda: FakePlaywright(),
    )
    monkeypatch.setitem(sys.modules, "playwright.async_api", fake_async_api)
    monkeypatch.setattr(
        signer, "_maybe_solve_webapp_captcha", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(signer, "_is_turnstile_visible", AsyncMock(return_value=True))
    monkeypatch.setattr(
        signer, "_wait_for_turnstile_passed", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(
        signer, "_handle_turnstile_after_button_click", AsyncMock(return_value="done")
    )
    forward_data = AsyncMock(return_value=True)
    complete_return = AsyncMock(return_value=True)
    monkeypatch.setattr(signer, "_forward_webapp_data", forward_data)
    monkeypatch.setattr(signer, "_complete_webapp_return", complete_return)
    verify_return = AsyncMock(return_value=True)
    monkeypatch.setattr(signer, "_verify_webapp_return", verify_return)

    ok = await signer._run_webapp_page_action(
        action,
        "https://verify.example/auth" + ("?return_bot=test_bot" if return_bot else ""),
        route_key=route_key,
        webapp_bot_id=123,
        webapp_button_text="开始验证",
    )

    assert ok is True
    assert complete_return.await_count == int(return_bot)
    assert verify_return.await_count == int(return_bot)
    assert forward_data.await_count == int(not return_bot)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "states,expected,attempts",
    [
        (["ready"], True, 1),
        (["error", "ready"], True, 2),
        ([TimeoutError(), "ready"], True, 2),
        (["error", "error", "error"], False, 3),
    ],
)
async def test_verify_webapp_return_retries_failed_page(
    monkeypatch, tmp_path, states, expected, attempts
):
    signer = UserSigner(
        task_name="task", account="acct", session_dir=tmp_path, workdir=tmp_path
    )
    handles = [
        state
        if isinstance(state, Exception)
        else SimpleNamespace(
            json_value=AsyncMock(return_value=state), dispose=AsyncMock()
        )
        for state in states
    ]
    page = SimpleNamespace(
        reload=AsyncMock(return_value=SimpleNamespace(status=200)),
        wait_for_function=AsyncMock(side_effect=handles),
    )
    solve = AsyncMock(return_value="done")
    monkeypatch.setattr(signer, "_handle_turnstile_after_button_click", solve)

    assert (
        await signer._verify_webapp_return(
            OpenWebAppByTextAction(text="开始验证"), page
        )
        is expected
    )
    assert solve.await_count == attempts
    assert page.reload.await_count == attempts - 1
    assert page.wait_for_function.await_args.kwargs["timeout"] == 25000
    for handle in handles:
        if not isinstance(handle, Exception):
            handle.dispose.assert_awaited_once()


@pytest.mark.asyncio
async def test_verify_webapp_return_stops_on_expired_link(monkeypatch, tmp_path):
    signer = UserSigner(
        task_name="task", account="acct", session_dir=tmp_path, workdir=tmp_path
    )
    handle = SimpleNamespace(
        json_value=AsyncMock(return_value="error"), dispose=AsyncMock()
    )
    page = SimpleNamespace(
        reload=AsyncMock(return_value=SimpleNamespace(status=400)),
        wait_for_function=AsyncMock(return_value=handle),
    )
    solve = AsyncMock(return_value="done")
    monkeypatch.setattr(signer, "_handle_turnstile_after_button_click", solve)
    assert not await signer._verify_webapp_return(
        OpenWebAppByTextAction(text="开始验证"), page
    )
    solve.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url,peer_id,expected",
    [
        ("https://t.me/test_bot?start=receipt_123", 123, True),
        ("tg://resolve?domain=test_bot&start=receipt_123", 123, True),
        ("https://t.me/test_bot?start=receipt_123", 456, False),
        ("https://example.com/test_bot?start=receipt_123", 123, False),
        ("https://t.me/test_bot", 123, False),
    ],
)
async def test_complete_webapp_return(monkeypatch, tmp_path, url, peer_id, expected):
    from pyrogram.raw.types import InputPeerUser

    signer = UserSigner(
        task_name="task", account="acct", session_dir=tmp_path, workdir=tmp_path
    )
    button = SimpleNamespace(
        wait_for=AsyncMock(), get_attribute=AsyncMock(return_value=url)
    )
    page = SimpleNamespace(locator=MagicMock(return_value=button))
    invoke = AsyncMock()
    monkeypatch.setattr(signer.app, "invoke", invoke)
    monkeypatch.setattr(
        signer.app,
        "resolve_peer",
        AsyncMock(return_value=InputPeerUser(user_id=peer_id, access_hash=7)),
    )

    assert await signer._complete_webapp_return(page, 123) is expected
    if expected:
        request = invoke.await_args.args[0]
        assert request.QUALNAME == "functions.messages.StartBot"
        assert request.start_param == "receipt_123"
        assert request.bot.user_id == 123
    else:
        invoke.assert_not_awaited()


@pytest.mark.asyncio
async def test_forward_webapp_data_uses_send_webview_data(monkeypatch, tmp_path):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )
    calls = {}

    class FakePage:
        async def evaluate(self, script):
            assert "__tgSignerWebAppData" in script
            return '{"type":"checkin_turnstile","proof":"opaque"}'

    async def fake_resolve_peer(bot_id):
        calls["bot_id"] = bot_id
        return "bot-peer"

    async def fake_invoke(request):
        calls["request"] = request

    monkeypatch.setattr(signer.app, "resolve_peer", fake_resolve_peer)
    monkeypatch.setattr(signer.app, "invoke", fake_invoke)

    ok = await signer._forward_webapp_data(
        FakePage(),
        8667225225,
        "🛡️ 开始验证",
    )

    assert ok is True
    assert calls["bot_id"] == 8667225225
    assert calls["request"].QUALNAME == "functions.messages.SendWebViewData"
    assert calls["request"].button_text == "🛡️ 开始验证"
    assert calls["request"].data == '{"type":"checkin_turnstile","proof":"opaque"}'


def test_get_twocaptcha_api_key_prefers_action_value(monkeypatch, tmp_path):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )
    monkeypatch.setenv("TWOCAPTCHA_API_KEY", "env-key")

    action = OpenWebAppByTextAction(
        text="🎯 签到",
        page_button_text="验证并签到",
        two_captcha_api_key="action-key",
    )

    assert signer._get_twocaptcha_api_key(action) == "action-key"


def test_get_twocaptcha_api_key_uses_environment(monkeypatch, tmp_path):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )
    monkeypatch.delenv("TWOCAPTCHA_API_KEY", raising=False)
    monkeypatch.setenv("TWO_CAPTCHA_API_KEY", "fallback-key")

    action = OpenWebAppByTextAction(
        text="🎯 签到",
        page_button_text="验证并签到",
    )

    assert signer._get_twocaptcha_api_key(action) == "fallback-key"


@pytest.mark.asyncio
async def test_solve_twocaptcha_image(monkeypatch, tmp_path):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )
    calls = {"post": None, "poll": 0}

    class FakeResponse:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self.payload

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, data):
            calls["post"] = (url, data)
            return FakeResponse({"status": 1, "request": "captcha-id"})

        async def get(self, url, params):
            calls["poll"] += 1
            if calls["poll"] == 1:
                return FakeResponse({"status": 0, "request": "CAPCHA_NOT_READY"})
            return FakeResponse({"status": 1, "request": "ABCD"})

    async def fake_sleep(_):
        return None

    import tg_signer.core as core

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)
    monkeypatch.setattr(core.asyncio, "sleep", fake_sleep)

    result = await signer._solve_twocaptcha_image(
        api_key="test-key",
        image_bytes=b"image-bytes",
        timeout_seconds=10,
        poll_interval_seconds=1,
    )

    assert result == "ABCD"
    assert calls["post"][0] == "https://2captcha.com/in.php"
    assert calls["post"][1]["key"] == "test-key"
    assert calls["post"][1]["method"] == "base64"
    assert calls["poll"] == 2


@pytest.mark.asyncio
async def test_wait_for_send_text_passes_message_thread_id(signer_factory):
    signer = signer_factory()
    signer.send_message = AsyncMock(return_value=None)
    chat = SignChatV3(
        chat_id=-1003763902761,
        message_thread_id=1,
        delete_after=10,
        actions=[SendTextAction(text="checkin")],
    )

    await signer.wait_for(chat, chat.actions[0])

    signer.send_message.assert_awaited_once_with(
        -1003763902761,
        "checkin",
        10,
        message_thread_id=1,
    )


@pytest.mark.asyncio
async def test_resolve_chat_route_key_supports_username(monkeypatch, signer_factory):
    signer = signer_factory()
    signer.context = signer.ensure_ctx()
    chat = SignChatV3(
        chat_id="@neo",
        actions=[SendTextAction(text="checkin")],
    )

    async def fake_get_chat(chat_id):
        assert chat_id == "@neo"
        return Chat(id=-1003763902761)

    monkeypatch.setattr(signer.app, "get_chat", fake_get_chat)

    route_key = await signer.resolve_chat_route_key(chat)

    assert route_key == (-1003763902761, None)
    assert signer.context.resolved_route_keys[("@neo", None)] == route_key


@pytest.mark.asyncio
async def test_wait_for_uses_resolved_route_key_for_username(signer_factory):
    signer = signer_factory()
    signer.context = signer.ensure_ctx()
    chat = SignChatV3(
        chat_id="@neo",
        actions=[ClickKeyboardByTextAction(text="签到")],
    )
    raw_key = signer.get_route_key("@neo", None)
    resolved_key = signer.get_route_key(-1003763902761, None)
    message = Message(id=99, text="签到", photo=None, reply_markup=None)
    signer.context.resolved_route_keys[raw_key] = resolved_key
    signer.context.chat_messages[resolved_key][99] = message
    signer._click_keyboard_by_text = AsyncMock(return_value=True)

    await signer.wait_for(chat, chat.actions[0], timeout=0.5)

    signer._click_keyboard_by_text.assert_awaited_once_with(chat.actions[0], message)
    assert signer.context.chat_messages[resolved_key][99] is None


@pytest.mark.asyncio
async def test_wait_for_skips_consumed_message_placeholders(signer_factory):
    signer = signer_factory()
    signer.context = signer.ensure_ctx()
    chat = SignChatV3(
        chat_id=123,
        actions=[ClickKeyboardByTextAction(text="签到")],
    )
    route_key = signer.get_route_key(123, None)
    message = Message(
        id=100,
        text="签到",
        photo=None,
        reply_markup=None,
    )
    signer.context.chat_messages[route_key][99] = None
    signer.context.chat_messages[route_key][100] = message
    signer._click_keyboard_by_text = AsyncMock(return_value=True)

    await signer.wait_for(chat, chat.actions[0], timeout=0.5)

    signer._click_keyboard_by_text.assert_awaited_once_with(chat.actions[0], message)
    assert signer.context.chat_messages[route_key][99] is None
    assert signer.context.chat_messages[route_key][100] is None


@pytest.mark.parametrize(
    "answer", ["8", '"8"', "'8'", "“8”", "‘8’", "`8`", '  " 8 "  ']
)
@pytest.mark.asyncio
async def test_reply_by_calculation_problem_clicks_caption_inline_answer(
    signer_factory,
    answer,
):
    signer = signer_factory()
    ai_tools = SimpleNamespace(calculate_problem=AsyncMock(return_value=answer))
    signer.get_ai_tools = lambda: ai_tools
    signer.request_callback_answer = AsyncMock(return_value=None)
    signer.send_message = AsyncMock(return_value=None)
    message = Message(
        id=99,
        text=None,
        caption="17 - 9 = ?",
        chat=Chat(id=123),
        message_thread_id=1,
        reply_markup=InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("8", callback_data="answer:8"),
                    InlineKeyboardButton("17", callback_data="answer:17"),
                ]
            ]
        ),
    )

    ok = await signer._reply_by_calculation_problem(
        ReplyByCalculationProblemAction(),
        message,
    )

    assert ok is True
    ai_tools.calculate_problem.assert_awaited_once()
    query = ai_tools.calculate_problem.await_args.args[0]
    assert "17 - 9 = ?" in query
    assert "可选答案" in query
    assert '"8"' in query
    assert '"17"' in query
    signer.request_callback_answer.assert_awaited_once_with(
        signer.app,
        123,
        99,
        "answer:8",
    )
    signer.send_message.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answer", "options", "expected"),
    [
        ('"28"', ["26", "31", "28", "27"], "28"),
        ('"28"', ["28", '"28"'], '"28"'),
        ('"99"', ["26", "31", "28", "27"], None),
        ('"28', ["26", "31", "28", "27"], None),
        ("答案是28", ["26", "31", "28", "27"], None),
    ],
)
async def test_reply_by_calculation_problem_matches_quoted_answer(
    signer_factory, answer, options, expected
):
    signer = signer_factory()
    signer.get_ai_tools = lambda: SimpleNamespace(
        calculate_problem=AsyncMock(return_value=answer)
    )
    signer.request_callback_answer = AsyncMock()
    signer.send_message = AsyncMock()
    message = Message(
        id=99,
        text="请在60秒内点击正确答案：7 * 4 = ?",
        chat=Chat(id=123),
        reply_markup=InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton(text, callback_data=f"answer:{text}")
                    for text in row
                ]
                for row in [options[:2], options[2:]]
                if row
            ]
        ),
    )

    ok = await signer._reply_by_calculation_problem(
        ReplyByCalculationProblemAction(), message
    )

    assert ok is (expected is not None)
    if expected is None:
        signer.request_callback_answer.assert_not_awaited()
    else:
        signer.request_callback_answer.assert_awaited_once_with(
            signer.app, 123, 99, f"answer:{expected}"
        )
    signer.send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_reply_by_calculation_problem_clicks_non_numeric_inline_answer(
    signer_factory,
):
    signer = signer_factory()
    ai_tools = SimpleNamespace(calculate_problem=AsyncMock(return_value="选项B"))
    signer.get_ai_tools = lambda: ai_tools
    signer.request_callback_answer = AsyncMock(return_value=None)
    signer.send_message = AsyncMock(return_value=None)
    message = Message(
        id=99,
        text=None,
        caption="请选择正确答案",
        chat=Chat(id=123),
        message_thread_id=1,
        reply_markup=InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("选项A", callback_data="answer:a"),
                    InlineKeyboardButton("选项B", callback_data="answer:b"),
                ]
            ]
        ),
    )

    ok = await signer._reply_by_calculation_problem(
        ReplyByCalculationProblemAction(),
        message,
    )

    assert ok is True
    query = ai_tools.calculate_problem.await_args.args[0]
    assert '"选项A"' in query
    assert '"选项B"' in query
    signer.request_callback_answer.assert_awaited_once_with(
        signer.app,
        123,
        99,
        "answer:b",
    )
    signer.send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_reply_by_calculation_problem_sends_caption_answer_without_keyboard(
    signer_factory,
):
    signer = signer_factory()
    ai_tools = SimpleNamespace(calculate_problem=AsyncMock(return_value="8"))
    signer.get_ai_tools = lambda: ai_tools
    signer.request_callback_answer = AsyncMock(return_value=None)
    signer.send_message = AsyncMock(return_value=None)
    message = Message(
        id=99,
        text=None,
        caption="17 - 9 = ?",
        chat=Chat(id=123),
        message_thread_id=1,
        reply_markup=None,
    )

    ok = await signer._reply_by_calculation_problem(
        ReplyByCalculationProblemAction(),
        message,
    )

    assert ok is True
    ai_tools.calculate_problem.assert_awaited_once_with("17 - 9 = ?")
    signer.send_message.assert_awaited_once_with(123, "8", message_thread_id=1)
    signer.request_callback_answer.assert_not_awaited()


@pytest.mark.asyncio
async def test_choose_option_by_image_uses_caption_and_option_index(signer_factory):
    signer = signer_factory()
    ai_tools = SimpleNamespace(choose_option_by_image=AsyncMock(return_value=1))
    signer.get_ai_tools = lambda: ai_tools
    signer.app.download_media = AsyncMock(return_value=BytesIO(b"image-bytes"))
    signer.request_callback_answer = AsyncMock(return_value=None)
    message = Message(
        id=99,
        text=None,
        caption="请点击图中的物品",
        chat=Chat(id=123),
        photo=make_photo(file_id="photo-id"),
        reply_markup=InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("手机", callback_data="answer:phone"),
                    InlineKeyboardButton("电视盒子", callback_data="answer:tv"),
                ]
            ]
        ),
    )

    ok = await signer._choose_option_by_image(ChooseOptionByImageAction(), message)

    assert ok is True
    signer.app.download_media.assert_awaited_once_with("photo-id", in_memory=True)
    ai_tools.choose_option_by_image.assert_awaited_once_with(
        b"image-bytes",
        "请点击图中的物品",
        [(0, "手机"), (1, "电视盒子")],
    )
    signer.request_callback_answer.assert_awaited_once_with(
        signer.app,
        123,
        99,
        "answer:tv",
    )


@pytest.mark.asyncio
async def test_choose_option_by_image_uses_previous_photo_for_split_keyboard(
    signer_factory,
):
    signer = signer_factory()
    ai_tools = SimpleNamespace(choose_option_by_image=AsyncMock(return_value=1))
    signer.get_ai_tools = lambda: ai_tools
    signer.app.download_media = AsyncMock(return_value=BytesIO(b"image-bytes"))
    signer.request_callback_answer = AsyncMock(return_value=None)
    photo_message = Message(
        id=98,
        text=None,
        caption=None,
        chat=Chat(id=123),
        photo=make_photo(file_id="photo-id"),
        reply_markup=None,
    )
    button_message = Message(
        id=99,
        text="请选择图中的物品",
        caption=None,
        chat=Chat(id=123),
        photo=None,
        reply_markup=InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("手机", callback_data="answer:phone"),
                    InlineKeyboardButton("电视盒子", callback_data="answer:tv"),
                ]
            ]
        ),
    )

    ok = await signer._choose_option_by_image(
        ChooseOptionByImageAction(),
        button_message,
        [photo_message, button_message],
    )

    assert ok is True
    signer.app.download_media.assert_awaited_once_with("photo-id", in_memory=True)
    ai_tools.choose_option_by_image.assert_awaited_once_with(
        b"image-bytes",
        "请选择图中的物品",
        [(0, "手机"), (1, "电视盒子")],
    )
    signer.request_callback_answer.assert_awaited_once_with(
        signer.app,
        123,
        99,
        "answer:tv",
    )


@pytest.mark.asyncio
async def test_choose_option_by_image_rejects_invalid_option_index(signer_factory):
    signer = signer_factory()
    ai_tools = SimpleNamespace(choose_option_by_image=AsyncMock(return_value=9))
    signer.get_ai_tools = lambda: ai_tools
    signer.app.download_media = AsyncMock(return_value=BytesIO(b"image-bytes"))
    signer.request_callback_answer = AsyncMock(return_value=None)
    message = Message(
        id=99,
        text=None,
        caption="请点击图中的物品",
        chat=Chat(id=123),
        photo=make_photo(file_id="photo-id"),
        reply_markup=InlineKeyboardMarkup(
            [[InlineKeyboardButton("手机", callback_data="answer:phone")]]
        ),
    )

    ok = await signer._choose_option_by_image(ChooseOptionByImageAction(), message)

    assert ok is False
    signer.request_callback_answer.assert_not_awaited()


@pytest.mark.asyncio
async def test_on_message_routes_by_chat_id_and_message_thread_id(signer_factory):
    signer = signer_factory()
    signer.context = signer.ensure_ctx()
    route_key = signer.get_route_key(-1003763902761, 11)
    signer.context.sign_chats[route_key].append(
        SignChatV3(
            chat_id=-1003763902761,
            message_thread_id=11,
            actions=[SendTextAction(text="checkin")],
        )
    )
    message = Message(
        chat=Chat(id=-1003763902761),
        message_thread_id=11,
        id=99,
    )

    await signer._on_message(signer.app, message)

    assert signer.context.chat_messages[route_key][99] is message


@pytest.mark.asyncio
async def test_on_message_falls_back_to_non_thread_route(signer_factory):
    signer = signer_factory()
    signer.context = signer.ensure_ctx()
    fallback_key = signer.get_route_key(-1003763902761, None)
    signer.context.sign_chats[fallback_key].append(
        SignChatV3(
            chat_id=-1003763902761,
            actions=[SendTextAction(text="checkin")],
        )
    )
    message = Message(
        chat=Chat(id=-1003763902761),
        message_thread_id=22,
        id=100,
    )

    await signer._on_message(signer.app, message)

    assert signer.context.chat_messages[fallback_key][100] is message


@pytest.mark.asyncio
async def test_on_message_routes_username_chat_by_resolved_chat_id(signer_factory):
    signer = signer_factory()
    signer.context = signer.ensure_ctx()
    resolved_key = signer.get_route_key(-1003763902761, None)
    signer.context.sign_chats[resolved_key].append(
        SignChatV3(
            chat_id="@neo",
            actions=[SendTextAction(text="checkin")],
        )
    )
    message = Message(
        chat=Chat(id=-1003763902761),
        message_thread_id=None,
        id=101,
    )

    await signer._on_message(signer.app, message)

    assert signer.context.chat_messages[resolved_key][101] is message


@pytest.mark.asyncio
async def test_on_message_ignores_unexpected_chat(signer_factory):
    signer = signer_factory()
    signer.context = signer.ensure_ctx()
    message = Message(
        chat=Chat(id=-1003763902761),
        message_thread_id=22,
        id=100,
    )

    await signer._on_message(signer.app, message)

    assert signer.context.chat_messages == {}


def test_normal_run_skips_username_resolution_errors_per_chat(
    signer_factory, telegram_server
):
    import tg_signer.core as core

    signer = signer_factory(session_string=telegram_server.session_string)
    signer.user = User(id=1)
    signer.context = signer.ensure_ctx()
    signer._validate_sign_at = lambda *_: "0 0 * * *"
    signer.load_sign_record = lambda: {}
    signer.persist_sign_record = lambda *_args, **_kwargs: None

    config = SignConfigV3(
        chats=[
            SignChatV3(chat_id="@bad", actions=[SendTextAction(text="bad")]),
            SignChatV3(chat_id=123456, actions=[SendTextAction(text="good")]),
        ],
        sign_at="0 0 * * *",
        sign_interval=0,
    )
    signer.load_config = lambda _cls: config

    signed_chats = []

    async def fake_sign_a_chat(chat):
        signed_chats.append(chat.chat_id)

    signer.sign_a_chat = fake_sign_a_chat

    telegram_server.responses[raw.functions.contacts.ResolveUsername] = (
        core.errors.UsernameNotOccupied("bad")
    )

    asyncio.run(signer.normal_run(only_once=True))

    assert signed_chats == [123456]


def test_normal_run_continues_after_unexpected_chat_error(signer_factory):
    signer = signer_factory()
    signer.user = SimpleNamespace(id=1)
    signer.context = signer.ensure_ctx()
    signer._validate_sign_at = lambda *_: "0 0 * * *"
    signer.load_sign_record = lambda: {}

    persisted = []

    def fake_persist(sign_record, sign_date, signed_at):
        persisted.append((sign_date, signed_at))
        sign_record[sign_date] = signed_at

    signer.persist_sign_record = fake_persist

    config = SignConfigV3(
        chats=[
            SignChatV3(chat_id=111, actions=[SendTextAction(text="first")]),
            SignChatV3(chat_id=222, actions=[SendTextAction(text="second")]),
        ],
        sign_at="0 0 * * *",
        sign_interval=0,
    )
    signer.load_config = lambda _cls: config

    signed_chats = []

    async def fake_sign_a_chat(chat):
        signed_chats.append(chat.chat_id)
        if chat.chat_id == 222:
            raise ValueError("bad response")

    signer.sign_a_chat = fake_sign_a_chat
    signer.resolve_chat_route_key = AsyncMock(side_effect=lambda chat: chat.chat_id)

    class DummyApp:
        key = "dummy-app"

        def add_handler(self, *_args, **_kwargs):
            return None

        def remove_handler(self, *_args, **_kwargs):
            return None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

    signer.app = DummyApp()

    asyncio.run(signer.normal_run(only_once=True))

    assert signed_chats == [111, 222]
    assert len(persisted) == 1


@pytest.mark.asyncio
async def test_normal_run_restarts_dispatcher_after_get_me_timeout(
    monkeypatch, signer_factory, telegram_server
):
    from tg_signer.core import _CLIENT_REFS

    signer = signer_factory(session_string=telegram_server.session_string)
    signer.user = User(id=telegram_server.me.id)
    chat_id = -1000000000005
    config = SignConfigV3(
        chats=[SignChatV3(chat_id=chat_id, actions=[SendTextAction(text="/checkin")])],
        sign_at="0 0 * * *",
        sign_interval=0,
    )
    monkeypatch.setattr(signer, "load_config", lambda _cls: config)
    monkeypatch.setattr(signer, "load_sign_record", dict)
    monkeypatch.setattr(signer, "persist_sign_record", MagicMock())
    get_me = raw.functions.users.GetFullUser
    user_response = telegram_server.responses[get_me]
    get_me_calls = 0

    def fail_first_get_me(_request):
        nonlocal get_me_calls
        get_me_calls += 1
        if get_me_calls == 1:
            return TimeoutError("GetFullUser timed out")
        return user_response

    telegram_server.responses[get_me] = fail_first_get_me
    original_sleep = asyncio.sleep

    async def skip_retry_delay(seconds):
        if seconds == 30:
            assert not signer.app.is_connected
            assert _CLIENT_REFS[signer.app.key] == 0
            seconds = 0
        await original_sleep(seconds)

    monkeypatch.setattr(asyncio, "sleep", skip_retry_delay)
    received = asyncio.Event()
    original_on_message = signer.on_message

    async def on_message(client, message):
        await original_on_message(client, message)
        received.set()

    async def sign_chat(_chat):
        update = raw.types.UpdateNewChannelMessage(
            message=telegram_server.message(text="签到题面"), pts=1, pts_count=1
        )
        update = raw.core.TLObject.read(BytesIO(update.write()))
        channel = raw.core.TLObject.read(BytesIO(telegram_server.channel.write()))
        signer.app.dispatcher.enqueue(
            update,
            users={telegram_server.me.id: telegram_server.me},
            chats={channel.id: channel},
        )
        await asyncio.wait_for(received.wait(), timeout=2)
        route_key = signer.get_route_key(chat_id, None)
        assert signer.context.chat_messages[route_key][10].text == "签到题面"

    monkeypatch.setattr(signer, "on_message", on_message)
    monkeypatch.setattr(signer, "sign_a_chat", sign_chat)

    await signer.normal_run(only_once=True)

    assert get_me_calls == 2
    assert received.is_set()
    assert not signer.app.dispatcher.groups
    assert _CLIENT_REFS[signer.app.key] == 0


class _WebAppApiClient:
    def __init__(self, responses):
        self._responses = responses
        self.calls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def post(self, path, **kwargs):
        self.calls.append(("POST", path, kwargs))
        return self._responses[path]

    async def get(self, path, **kwargs):
        self.calls.append(("GET", path, kwargs))
        return self._responses[path]


@pytest.mark.asyncio
async def test_webapp_api_checkin_returns_false_on_non_json_auth_response(
    monkeypatch, signer_factory
):
    signer = signer_factory()
    signer.user = SimpleNamespace(id=1)
    signer._send_bark_notification = AsyncMock()

    async def fake_get_me():
        return SimpleNamespace(id=299612983)

    signer.app = SimpleNamespace(
        get_me=fake_get_me,
        resolve_peer=AsyncMock(return_value="peer"),
        invoke=AsyncMock(
            return_value=SimpleNamespace(
                url=(
                    "https://mambo-hachimi.biliblili.uk/telegram-miniapp"
                    "#tgWebAppData=query_id%3Dabc%26user%3D%257B%257D%26hash%3Ddeadbeef"
                )
            )
        ),
    )

    client = _WebAppApiClient(
        {
            "https://mambo-hachimi.biliblili.uk/api/telegram-miniapp/auth": httpx.Response(
                200,
                text="<html>upstream error</html>",
            ),
        }
    )
    monkeypatch.setitem(
        sys.modules,
        "curl_cffi",
        SimpleNamespace(requests=SimpleNamespace(AsyncSession=lambda *a, **k: client)),
    )

    action = WebAppApiCheckinAction(
        webapp_url="https://mambo-hachimi.biliblili.uk/telegram-miniapp",
        two_captcha_api_key="dummy-key",
    )
    chat = SignChatV3(chat_id=8056401448, actions=[action])

    ok = await signer._webapp_api_checkin(chat, action)

    assert ok is False


@pytest.mark.asyncio
async def test_webapp_api_checkin_falls_back_to_playwright_on_non_json_auth_response(
    monkeypatch, signer_factory
):
    signer = signer_factory()
    signer.user = SimpleNamespace(id=1)
    signer._send_bark_notification = AsyncMock()

    async def fake_get_me():
        return SimpleNamespace(id=299612983)

    signer.app = SimpleNamespace(
        get_me=fake_get_me,
        resolve_peer=AsyncMock(return_value="peer"),
        invoke=AsyncMock(
            return_value=SimpleNamespace(
                url=(
                    "https://mambo-hachimi.biliblili.uk/telegram-miniapp"
                    "#tgWebAppData=query_id%3Dabc%26user%3D%257B%257D%26hash%3Ddeadbeef"
                )
            )
        ),
    )

    client = _WebAppApiClient(
        {
            "https://mambo-hachimi.biliblili.uk/api/telegram-miniapp/auth": httpx.Response(
                403,
                text="<html>cloudflare</html>",
            ),
        }
    )
    monkeypatch.setitem(
        sys.modules,
        "curl_cffi",
        SimpleNamespace(requests=SimpleNamespace(AsyncSession=lambda *a, **k: client)),
    )
    signer._webapp_api_checkin_via_playwright = AsyncMock(return_value=True)

    action = WebAppApiCheckinAction(
        webapp_url="https://mambo-hachimi.biliblili.uk/telegram-miniapp",
        two_captcha_api_key="dummy-key",
    )
    chat = SignChatV3(chat_id=8056401448, actions=[action])

    ok = await signer._webapp_api_checkin(chat, action)

    assert ok is True
    signer._webapp_api_checkin_via_playwright.assert_awaited_once()


@pytest.mark.asyncio
async def test_launch_playwright_chromium_prefers_real_chromium_channel(
    signer_factory,
):
    signer = signer_factory()

    class _FakeChromium:
        def __init__(self):
            self.calls = []

        async def launch(self, **kwargs):
            self.calls.append(kwargs)
            return "browser"

    fake_chromium = _FakeChromium()
    fake_playwright = SimpleNamespace(chromium=fake_chromium)

    browser = await signer._launch_playwright_chromium(
        fake_playwright,
        headless=True,
    )

    assert browser == "browser"
    assert fake_chromium.calls == [{"headless": True, "channel": "chromium"}]


@pytest.mark.asyncio
async def test_launch_playwright_chromium_falls_back_when_channel_fails(
    monkeypatch, signer_factory
):
    signer = signer_factory()

    class _FakeChromium:
        def __init__(self):
            self.calls = []

        async def launch(self, **kwargs):
            self.calls.append(kwargs)
            if "channel" in kwargs:
                raise RuntimeError("channel missing")
            return "browser"

    fake_chromium = _FakeChromium()
    fake_playwright = SimpleNamespace(chromium=fake_chromium)
    signer.log = MagicMock()

    browser = await signer._launch_playwright_chromium(
        fake_playwright,
        headless=True,
    )

    assert browser == "browser"
    assert fake_chromium.calls == [
        {"headless": True, "channel": "chromium"},
        {"headless": True},
    ]
    signer.log.assert_called()


@pytest.mark.asyncio
async def test_webapp_api_checkin_via_playwright_active_auth_fallback(
    monkeypatch, signer_factory
):
    signer = signer_factory()
    signer._send_bark_notification = AsyncMock()
    signer._ensure_playwright_turnstile_ready = AsyncMock(return_value=True)
    signer._warmup_playwright_cloudflare = AsyncMock(return_value=True)

    class _FakeContext:
        async def cookies(self, _url):
            return [{"name": "cf_clearance", "value": "ok"}]

    class _FakePage:
        def __init__(self):
            self.context = _FakeContext()
            self.url = "https://mambo-hachimi.biliblili.uk/telegram-miniapp"
            self.init_scripts = []
            self.handlers = {}
            self.fetch_calls = []

        async def add_init_script(self, script):
            self.init_scripts.append(script)

        def on(self, name, handler):
            self.handlers[name] = handler

        async def goto(self, *args, **kwargs):
            return None

        async def wait_for_load_state(self, *args, **kwargs):
            return None

        async def evaluate(self, _script, data):
            self.fetch_calls.append(data)
            url = data["url"]
            if url.endswith("/api/telegram-miniapp/auth"):
                return {
                    "status": 200,
                    "url": url,
                    "text": '{"success":true,"token":"jwt"}',
                    "json": {"success": True, "token": "jwt"},
                }
            if url.endswith("/api/checkin/status"):
                return {
                    "status": 200,
                    "url": url,
                    "text": '{"hasCheckedInToday":true}',
                    "json": {"hasCheckedInToday": True},
                }
            raise AssertionError(f"unexpected fetch url: {url}")

    class _FakeBrowser:
        def __init__(self, page):
            self._page = page
            self.closed = False

        async def new_page(self):
            return self._page

        async def close(self):
            self.closed = True

    class _FakeChromium:
        def __init__(self, browser):
            self._browser = browser

        async def launch(self, headless=True):
            return self._browser

    class _FakePlaywright:
        def __init__(self, browser):
            self.chromium = _FakeChromium(browser)

    class _FakePlaywrightContext:
        def __init__(self, browser):
            self._playwright = _FakePlaywright(browser)

        async def __aenter__(self):
            return self._playwright

        async def __aexit__(self, *args):
            return False

    fake_page = _FakePage()
    fake_browser = _FakeBrowser(fake_page)
    monkeypatch.setitem(
        sys.modules,
        "playwright.async_api",
        SimpleNamespace(async_playwright=lambda: _FakePlaywrightContext(fake_browser)),
    )

    async def fake_wait_for(awaitable, timeout):
        raise TimeoutError

    monkeypatch.setattr(asyncio, "wait_for", fake_wait_for)

    action = WebAppApiCheckinAction(
        webapp_url="https://mambo-hachimi.biliblili.uk/telegram-miniapp",
        two_captcha_api_key="dummy-key",
    )

    ok = await signer._webapp_api_checkin_via_playwright(
        action=action,
        browser_url=(
            "https://mambo-hachimi.biliblili.uk/telegram-miniapp"
            "#tgWebAppData=query_id%3Dabc%26user%3D%257B%257D%26hash%3Ddeadbeef"
        ),
        api_base="https://mambo-hachimi.biliblili.uk",
        init_data="query_id=abc&user=%7B%7D&hash=deadbeef",
        telegram_id=299612983,
        headers={
            "Content-Type": "application/json",
            "Origin": "https://mambo-hachimi.biliblili.uk",
            "Referer": "https://mambo-hachimi.biliblili.uk/",
        },
    )

    assert ok is True
    assert any("window.Telegram" in script for script in fake_page.init_scripts)
    assert any(
        call["url"].endswith("/api/telegram-miniapp/auth")
        for call in fake_page.fetch_calls
    )


@pytest.mark.asyncio
async def test_auto_renew_emby_skips_when_above_threshold(tmp_path):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )
    action = WebViewCheckinAction(
        bot_username="Nebula_Account_bot",
        auto_renew_threshold_days=10,
    )
    info_data = {
        "expire_time": (datetime.now(timezone.utc) + timedelta(days=12)).isoformat()
    }

    result = await signer._auto_renew_emby_if_needed(
        action,
        client=SimpleNamespace(),
        info_data=info_data,
        url_info="https://example.com/api/v1/tg/info",
        url_renew="https://example.com/api/v1/tg/renew",
        webview_url="https://example.com",
    )

    assert result["attempted"] is False
    assert result["success"] is False


@pytest.mark.asyncio
async def test_auto_renew_emby_prefers_api(monkeypatch, tmp_path):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )
    action = WebViewCheckinAction(
        bot_username="Nebula_Account_bot",
        auto_renew_threshold_days=10,
        renew_plan="month",
    )
    post_calls = []

    class DummyClient:
        async def post(self, url, json):
            post_calls.append((url, json))
            return SimpleNamespace(
                is_success=True,
                status_code=200,
                json=lambda: {"message": "Success", "data": {"months": 1}},
            )

    async def fake_fetch_info(_client, _url):
        return {
            "message": "Success",
            "data": {
                "expire_time": (
                    datetime.now(timezone.utc) + timedelta(days=40)
                ).isoformat()
            },
        }

    page_mock = AsyncMock(return_value=True)
    monkeypatch.setattr(signer, "_fetch_webview_info", fake_fetch_info)
    monkeypatch.setattr(signer, "_renew_emby_via_page", page_mock)

    result = await signer._auto_renew_emby_if_needed(
        action,
        client=DummyClient(),
        info_data={
            "expire_time": (datetime.now(timezone.utc) + timedelta(days=3)).isoformat()
        },
        url_info="https://example.com/api/v1/tg/info",
        url_renew="https://example.com/api/v1/tg/renew",
        webview_url="https://example.com",
    )

    assert result["attempted"] is True
    assert result["success"] is True
    assert result["method"] == "api"
    assert post_calls == [
        ("https://example.com/api/v1/tg/renew", {"months": 1, "gambol": 0})
    ]
    page_mock.assert_not_called()


@pytest.mark.asyncio
async def test_auto_renew_emby_falls_back_to_page_on_retryable_api_failure(
    monkeypatch, tmp_path
):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )
    action = WebViewCheckinAction(
        bot_username="Nebula_Account_bot",
        auto_renew_threshold_days=10,
    )

    class DummyClient:
        async def post(self, url, json):
            raise httpx.ConnectError("network down")

    async def fake_fetch_info(_client, _url):
        return {
            "message": "Success",
            "data": {
                "expire_time": (
                    datetime.now(timezone.utc) + timedelta(days=35)
                ).isoformat()
            },
        }

    page_mock = AsyncMock(return_value=True)
    monkeypatch.setattr(signer, "_fetch_webview_info", fake_fetch_info)
    monkeypatch.setattr(signer, "_renew_emby_via_page", page_mock)

    result = await signer._auto_renew_emby_if_needed(
        action,
        client=DummyClient(),
        info_data={
            "expire_time": (datetime.now(timezone.utc) + timedelta(days=2)).isoformat()
        },
        url_info="https://example.com/api/v1/tg/info",
        url_renew="https://example.com/api/v1/tg/renew",
        webview_url="https://example.com",
    )

    assert result["attempted"] is True
    assert result["success"] is True
    assert result["method"] == "page"
    page_mock.assert_awaited_once()


def _make_session_panel_signer(tmp_path, monkeypatch):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )

    async def fake_init_data(bot_username, webapp_short_name=None, *, use_main=False):
        return "https://panel.example.com/", "query_id=abc&user=%7B%7D&hash=deadbeef"

    monkeypatch.setattr(signer, "_get_webapp_init_data", fake_init_data)
    return signer


class _SessionPanelClient:
    """记录调用并按端点返回预设响应的假 httpx 客户端。"""

    def __init__(self, responses):
        self._responses = responses
        self.calls = []
        self.cookies = {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    def _resp(self, path):
        payload = self._responses[path]
        status_code = 200
        if isinstance(payload, tuple):
            payload, status_code = payload

        def _json():
            if isinstance(payload, Exception):
                raise payload
            return payload

        return SimpleNamespace(status_code=status_code, json=_json)

    async def post(self, path, **kwargs):
        self.calls.append(("POST", path, kwargs.get("json")))
        if path == "/api/auth/telegram":
            auth_payload = self._responses[path]
            if isinstance(auth_payload, tuple):
                auth_payload = auth_payload[0]
            if auth_payload == "__set_session_cookie__":
                self.cookies["session"] = "mock-session"
        return self._resp(path)

    async def get(self, path, **kwargs):
        self.calls.append(("GET", path, None))
        return self._resp(path)


@pytest.mark.asyncio
async def test_session_panel_checkin_success(monkeypatch, tmp_path):
    signer = _make_session_panel_signer(tmp_path, monkeypatch)
    action = SessionPanelCheckinAction(bot_username="zzmeb_bot")

    client = _SessionPanelClient(
        {
            "/api/auth/telegram": {"ok": True, "message": "授权成功"},
            "/api/user/profile": {
                "ok": True,
                "data": {"profile": {"checkedInToday": False, "score": 63}},
            },
            "/api/user/checkin": {"ok": True, "message": "签到成功，+16 积分"},
        }
    )
    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: client)

    ok = await signer._session_panel_checkin(action)

    assert ok is True
    paths = [(m, p) for m, p, _ in client.calls]
    assert ("POST", "/api/auth/telegram") in paths
    assert ("GET", "/api/user/profile") in paths
    assert ("POST", "/api/user/checkin") in paths
    # initData 应放入请求体的 initData 字段
    auth_call = next(c for c in client.calls if c[1] == "/api/auth/telegram")
    assert "initData" in auth_call[2]


@pytest.mark.asyncio
async def test_session_panel_checkin_skips_when_already_signed(monkeypatch, tmp_path):
    signer = _make_session_panel_signer(tmp_path, monkeypatch)
    action = SessionPanelCheckinAction(bot_username="zzmeb_bot")

    client = _SessionPanelClient(
        {
            "/api/auth/telegram": {"ok": True, "message": "授权成功"},
            "/api/user/profile": {
                "ok": True,
                "data": {"profile": {"checkedInToday": True, "score": 79}},
            },
        }
    )
    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: client)

    ok = await signer._session_panel_checkin(action)

    assert ok is True
    # 已签到时不应再调用 checkin 接口
    assert all(p != "/api/user/checkin" for _, p, _ in client.calls)


@pytest.mark.asyncio
async def test_session_panel_checkin_fails_on_auth_error(monkeypatch, tmp_path):
    signer = _make_session_panel_signer(tmp_path, monkeypatch)
    action = SessionPanelCheckinAction(bot_username="zzmeb_bot")

    client = _SessionPanelClient(
        {"/api/auth/telegram": {"ok": False, "message": "请求来源无效"}}
    )
    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: client)

    ok = await signer._session_panel_checkin(action)

    assert ok is False
    # 鉴权失败后不应继续请求 profile/checkin
    assert [p for _, p, _ in client.calls] == ["/api/auth/telegram"]


@pytest.mark.asyncio
async def test_session_panel_checkin_fails_on_connection_error(monkeypatch, tmp_path):
    signer = _make_session_panel_signer(tmp_path, monkeypatch)
    action = SessionPanelCheckinAction(bot_username="zzmeb_bot")
    client = _SessionPanelClient({})
    error = "[Errno -2] Name or service not known"
    client.post = AsyncMock(side_effect=httpx.ConnectError(error))
    log = MagicMock()
    monkeypatch.setattr(signer, "log", log)
    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: client)

    assert await signer._session_panel_checkin(action) is False
    log.assert_called_once_with(f"面板鉴权请求失败: {error}", level="ERROR")
    assert client.post.await_count == 1
    assert not client.calls


@pytest.mark.asyncio
async def test_session_panel_checkin_accepts_cookie_only_auth(monkeypatch, tmp_path):
    signer = _make_session_panel_signer(tmp_path, monkeypatch)
    action = SessionPanelCheckinAction(bot_username="zzmeb_bot")

    client = _SessionPanelClient(
        {
            "/api/auth/telegram": "__set_session_cookie__",
            "/api/user/profile": {
                "ok": True,
                "data": {"profile": {"checkedInToday": False, "score": 63}},
            },
            "/api/user/checkin": {"ok": True, "message": "签到成功，+16 积分"},
        }
    )
    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: client)

    ok = await signer._session_panel_checkin(action)

    assert ok is True
    paths = [(m, p) for m, p, _ in client.calls]
    assert ("POST", "/api/auth/telegram") in paths
    assert ("GET", "/api/user/profile") in paths
    assert ("POST", "/api/user/checkin") in paths


@pytest.mark.asyncio
async def test_get_webapp_init_data_supports_bot_app_short_name(monkeypatch, tmp_path):
    signer = UserSigner(
        task_name="task",
        account="acct",
        session_dir=tmp_path,
        workdir=tmp_path / ".signer",
    )

    captured = {}

    async def fake_invoke(query):
        name = type(query).__name__
        captured["query_name"] = name
        if name == "RequestAppWebView":
            captured["app_name"] = type(query.app).__name__
            captured["short_name"] = getattr(query.app, "short_name", None)
            return SimpleNamespace(
                url=(
                    "https://miniapp.example.com/"
                    "#tgWebAppData=query_id%3Dabc%26user%3D%257B%257D%26hash%3Ddeadbeef"
                )
            )
        raise AssertionError(f"unexpected invoke: {name}")

    signer.app = SimpleNamespace(
        resolve_peer=AsyncMock(return_value="bot-peer"),
        invoke=AsyncMock(side_effect=fake_invoke),
    )

    entry_url, init_data = await signer._get_webapp_init_data(
        "zzmeb_bot", webapp_short_name="miniapp"
    )

    assert entry_url == (
        "https://miniapp.example.com/"
        "#tgWebAppData=query_id%3Dabc%26user%3D%257B%257D%26hash%3Ddeadbeef"
    )
    assert init_data == "query_id=abc&user=%7B%7D&hash=deadbeef"
    assert captured["query_name"] == "RequestAppWebView"
    assert captured["app_name"] == "InputBotAppShortName"
    assert captured["short_name"] == "miniapp"


@pytest.mark.asyncio
async def test_session_panel_checkin_passes_short_name_to_init_data_loader(
    monkeypatch, tmp_path
):
    signer = _make_session_panel_signer(tmp_path, monkeypatch)
    signer._get_webapp_init_data = AsyncMock(
        return_value=("https://miniapp.example.com/", "query_id=abc")
    )
    action = SessionPanelCheckinAction(
        bot_username="zzmeb_bot",
        webapp_short_name="miniapp",
    )

    client = _SessionPanelClient(
        {
            "/api/auth/telegram": {"ok": True, "message": "授权成功"},
            "/api/user/profile": {
                "ok": True,
                "data": {"profile": {"checkedInToday": True, "score": 79}},
            },
        }
    )
    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: client)

    ok = await signer._session_panel_checkin(action)

    assert ok is True
    signer._get_webapp_init_data.assert_awaited_once_with(
        "zzmeb_bot", "miniapp", use_main=False
    )


@pytest.mark.asyncio
async def test_session_panel_checkin_uses_main_webapp(monkeypatch, signer_factory):
    signer = signer_factory()
    signer.app = SimpleNamespace(
        key="main-webapp-test",
        resolve_peer=AsyncMock(return_value="bot-peer"),
        invoke=AsyncMock(
            return_value=SimpleNamespace(
                url="https://panel.example.com/#tgWebAppData=user%3D%257B%257D"
            )
        ),
    )
    action = SessionPanelCheckinAction(
        bot_username="zzmeb_bot",
        webapp_short_name="miniapp",
        webapp_use_main=True,
        profile_endpoint="/api/miniapp/bootstrap",
    )
    client = _SessionPanelClient(
        {
            "/api/auth/telegram": {"ok": True},
            "/api/miniapp/bootstrap": {"data": {"profile": {"checkedInToday": True}}},
        }
    )
    client_factory = MagicMock(return_value=client)
    monkeypatch.setattr(httpx, "AsyncClient", client_factory)

    assert await signer._session_panel_checkin(action) is True

    signer.app.invoke.assert_awaited_once()
    request = signer.app.invoke.call_args.args[0]
    assert type(request).__name__ == "RequestMainWebView"
    assert request.peer == request.bot == "bot-peer"
    assert client_factory.call_args.kwargs["base_url"] == "https://panel.example.com"
    assert client.calls == [
        ("POST", "/api/auth/telegram", {"initData": "user=%7B%7D"}),
        ("GET", "/api/miniapp/bootstrap", None),
    ]


@pytest.mark.asyncio
async def test_wait_for_recovers_callback_button_from_history(
    monkeypatch,
    signer_factory,
):
    signer = signer_factory()
    signer.context = signer.ensure_ctx()
    chat = SignChatV3(
        chat_id=123,
        actions=[ClickKeyboardByTextAction(text="签到")],
    )
    route_key = signer.get_route_key(123, None)
    message = SimpleNamespace(
        id=101,
        date=datetime.now(),
        chat=SimpleNamespace(id=123),
        message_thread_id=None,
        reply_markup=InlineKeyboardMarkup(
            [[InlineKeyboardButton("🎯 签到", callback_data="sign")]]
        ),
    )
    callback_calls = []

    async def fake_get_chat_history(chat_id, limit):
        assert chat_id == 123
        assert limit == 20
        yield message

    async def fake_call_telegram_api(_name, func):
        return await func()

    async def fake_request_callback_answer(app, chat_id, message_id, callback_data):
        del app
        callback_calls.append((chat_id, message_id, callback_data))
        return BotCallbackAnswer(cache_time=0, alert=False, message=None)

    monkeypatch.setattr(signer.app, "get_chat_history", fake_get_chat_history)
    monkeypatch.setattr(signer, "_call_telegram_api", fake_call_telegram_api)
    monkeypatch.setattr(signer, "request_callback_answer", fake_request_callback_answer)

    await signer.wait_for(chat, chat.actions[0], timeout=0.5)

    assert callback_calls == [(123, 101, "sign")]
    assert signer.context.chat_messages[route_key][101] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("age", "should_answer"), [(2, True), (121, False)])
async def test_wait_for_recovers_fresh_arithmetic_challenge_from_history(
    monkeypatch, signer_factory, age, should_answer
):
    signer = signer_factory()
    action = ChooseOptionByTextAction()
    chat = SignChatV3(chat_id=123, actions=[action])
    message = SimpleNamespace(
        id=102,
        date=datetime.now(timezone.utc) - timedelta(seconds=age),
        chat=SimpleNamespace(id=123),
        text="🧮 签到验证\n6 + 3 = ?\n请选择正确答案，答对后完成签到。",
        reply_markup=InlineKeyboardMarkup(
            [[InlineKeyboardButton(n, callback_data=n) for n in ("3", "7", "9", "1")]]
        ),
    )

    async def fake_get_chat_history(chat_id, limit):
        yield message

    choose = AsyncMock(return_value=2)
    callback = AsyncMock(return_value=SimpleNamespace(message="🎉 签到成功"))
    monkeypatch.setattr(signer.app, "get_chat_history", fake_get_chat_history)
    monkeypatch.setattr(
        signer, "get_ai_tools", lambda: SimpleNamespace(choose_option_by_text=choose)
    )
    monkeypatch.setattr(signer, "request_callback_answer", callback)

    await signer.wait_for(chat, action, timeout=0)

    if should_answer:
        choose.assert_awaited_once()
        callback.assert_awaited_once_with(signer.app, 123, 102, "9")
    else:
        choose.assert_not_awaited()
        callback.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("age", "delayed", "should_answer"),
    [(2, False, True), (2, True, True), (31, False, False)],
)
async def test_wait_for_recovers_fresh_image_challenge_from_history(
    monkeypatch, signer_factory, age, delayed, should_answer
):
    signer = signer_factory()
    action = ChooseOptionByImageAction()
    chat = SignChatV3(chat_id=123, actions=[SendTextAction(text="/checkin"), action])
    message = SimpleNamespace(
        id=102,
        date=datetime.now(timezone.utc) - timedelta(seconds=age),
        chat=SimpleNamespace(id=123),
        photo=SimpleNamespace(file_id="test-photo"),
        caption="请在 30 秒内点击图中事物的按钮以完成签到",
        reply_markup=InlineKeyboardMarkup(
            [[InlineKeyboardButton(n, callback_data=n) for n in ("选项一", "选项二")]]
        ),
    )

    history_reads = 0

    async def fake_get_chat_history(chat_id, limit):
        nonlocal history_reads
        history_reads += 1
        if not delayed or history_reads > 1:
            yield message

    choose = AsyncMock(return_value=1)
    callback = AsyncMock()
    download = AsyncMock(return_value=BytesIO(b"photo"))
    monkeypatch.setattr(signer.app, "get_chat_history", fake_get_chat_history)
    monkeypatch.setattr(signer.app, "download_media", download)
    monkeypatch.setattr(
        signer, "get_ai_tools", lambda: SimpleNamespace(choose_option_by_image=choose)
    )
    monkeypatch.setattr(signer, "request_callback_answer", callback)

    await signer.wait_for(chat, action, timeout=0)

    if should_answer:
        download.assert_awaited_once_with("test-photo", in_memory=True)
        choose.assert_awaited_once()
        callback.assert_awaited_once_with(signer.app, 123, 102, "选项二")
    else:
        download.assert_not_awaited()
        choose.assert_not_awaited()
        callback.assert_not_awaited()


@pytest.mark.asyncio
async def test_wait_for_recovers_edited_poem_challenge_from_history(
    monkeypatch, signer_factory
):
    signer = signer_factory()
    action = ChooseOptionByTextAction()
    chat = SignChatV3(chat_id=123, actions=[action])
    menu_date = datetime.now(timezone.utc) - timedelta(minutes=3)
    markup = InlineKeyboardMarkup(
        [[InlineKeyboardButton(n, callback_data=n) for n in ("软", "梨", "桃")]]
    )
    message = SimpleNamespace(
        id=103,
        date=menu_date,
        edit_date=datetime.now(timezone.utc),
        chat=SimpleNamespace(id=123),
        caption="请依次点击下方按钮补全诗句：\n雨后寒轻，风前香░，春在░花。",
        reply_markup=markup,
    )
    updated = SimpleNamespace(
        id=message.id,
        chat=message.chat,
        caption="请依次点击下方按钮补全诗句：\n雨后寒轻，风前香软，春在░花。",
        reply_markup=markup,
    )

    async def fake_get_chat_history(chat_id, limit):
        yield message

    choose = AsyncMock(side_effect=[0, 1])
    callback = AsyncMock(
        side_effect=[
            SimpleNamespace(message="已选：软，请继续"),
            SimpleNamespace(message="签到成功！获得 3 牛币"),
        ]
    )
    monkeypatch.setattr(signer.app, "get_chat_history", fake_get_chat_history)
    monkeypatch.setattr(signer.app, "get_messages", AsyncMock(return_value=updated))
    monkeypatch.setattr(
        signer, "get_ai_tools", lambda: SimpleNamespace(choose_option_by_text=choose)
    )
    monkeypatch.setattr(signer, "request_callback_answer", callback)

    await signer.wait_for(chat, action, timeout=0)

    assert [call.args[-1] for call in callback.await_args_list] == ["软", "梨"]
    assert signer.context.chat_messages[signer.get_route_key(123, None)][103] is None


@pytest.mark.asyncio
async def test_wait_for_recovers_pending_ordered_challenge_from_history(
    monkeypatch,
    signer_factory,
):
    signer = signer_factory()
    signer.context = signer.ensure_ctx()
    chat = SignChatV3(
        chat_id=123,
        actions=[ChooseOptionByTextAction()],
    )
    route_key = signer.get_route_key(123, None)
    message = SimpleNamespace(
        id=101,
        chat=SimpleNamespace(id=123),
        message_thread_id=None,
        text=(
            "🤖人机验证\n请在180秒内按照下面目标序列从左往右依次点击：\n\n👐 🛤️ 🤎 🖍️ 🙂"
        ),
        caption=None,
        reply_markup=InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("🖍️", callback_data="crayon"),
                    InlineKeyboardButton("🤛", callback_data="fist"),
                    InlineKeyboardButton("🛤️", callback_data="railway"),
                ],
                [
                    InlineKeyboardButton("🍋", callback_data="lemon"),
                    InlineKeyboardButton("🎙️", callback_data="microphone"),
                    InlineKeyboardButton("🙂", callback_data="smile"),
                ],
                [
                    InlineKeyboardButton("🤎", callback_data="heart"),
                    InlineKeyboardButton("😜", callback_data="wink"),
                    InlineKeyboardButton("👐", callback_data="hands"),
                ],
            ]
        ),
    )
    callback_calls = []

    async def fake_get_chat_history(chat_id, limit):
        assert chat_id == 123
        assert limit == 20
        yield message

    async def fake_call_telegram_api(_name, func):
        return await func()

    async def fake_request_callback_answer(app, chat_id, message_id, callback_data):
        del app
        callback_calls.append((chat_id, message_id, callback_data))
        return None

    async def fake_latest_message(_message):
        return message

    async def fake_sleep(_seconds):
        return None

    def fail_if_ai_is_used():
        raise AssertionError("显式目标序列不应调用大模型")

    monkeypatch.setattr(signer.app, "get_chat_history", fake_get_chat_history)
    monkeypatch.setattr(signer, "_call_telegram_api", fake_call_telegram_api)
    monkeypatch.setattr(signer, "request_callback_answer", fake_request_callback_answer)
    monkeypatch.setattr(signer, "_get_latest_text_choice_message", fake_latest_message)
    monkeypatch.setattr(signer, "get_ai_tools", fail_if_ai_is_used)
    monkeypatch.setattr("tg_signer.core.asyncio.sleep", fake_sleep)

    await signer.wait_for(chat, chat.actions[0], timeout=0.5)

    assert callback_calls == [
        (123, 101, "hands"),
        (123, 101, "railway"),
        (123, 101, "heart"),
        (123, 101, "crayon"),
        (123, 101, "smile"),
    ]
    assert signer.context.chat_messages[route_key][101] is None
