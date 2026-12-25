import asyncio
import base64
import json
import logging
import os
import pathlib
import random
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from datetime import time as dt_time
from typing import (
    Annotated,
    Any,
    Awaitable,
    BinaryIO,
    Callable,
    Generic,
    List,
    Optional,
    Type,
    TypeVar,
    Union,
)
from urllib import parse

import httpx
from croniter import CroniterBadCronError, croniter
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pyrogram import Client as BaseClient
from pyrogram import errors, filters
from pyrogram.enums import ChatMembersFilter, ChatType
from pyrogram.handlers import EditedMessageHandler, MessageHandler
from pyrogram.methods.utilities.idle import idle
from pyrogram.session import Session
from pyrogram.storage import SQLiteStorage
from pyrogram.types import (
    Chat,
    Folder,
    ForumTopic,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    Message,
    Object,
    ReplyKeyboardMarkup,
    User,
)

from tg_signer.config import (
    ActionT,
    BaseJSONConfig,
    ChatId,
    ChooseOptionByGifAction,
    ChooseOptionByImageAction,
    ChooseOptionByTextAction,
    ClickKeyboardByTextAction,
    HttpCallback,
    MatchConfig,
    MonitorConfig,
    OpenWebAppByTextAction,
    ReplyByCalculationProblemAction,
    SendDiceAction,
    SendTextAction,
    SessionPanelCheckinAction,
    SignChatV3,
    SignConfigV3,
    SupportAction,
    TgBotCheckinWithRenewAction,
    UDPForward,
    WebAppApiCheckinAction,
    WebViewCheckinAction,
    parse_chat_id_or_username,
)

from ._kurigram import SafeGetForumTopics
from .ai_tools import AITools, OpenAIConfigManager
from .notification.bark import bark_send
from .notification.server_chan import sc_send
from .sign_record_store import SignRecordStore
from .utils import UserInput, get_now, print_to_user
from .utils import get_timezone as _get_timezone

logger = logging.getLogger("tg-signer")

DICE_EMOJIS = ("🎲", "🎯", "🏀", "⚽", "🎳", "🎰")
_PROXY_DEFAULT_PORTS = {"socks4": 1080, "socks5": 1080, "http": 8080}
TURNSTILE_HOOK_SCRIPT = """
(() => {
  if (window.__tgSignerTurnstileHookInstalled) {
    return;
  }
  window.__tgSignerTurnstileHookInstalled = true;
  window.__tgSignerTurnstile = {
    renders: [],
    lastToken: null,
    callback: null,
  };

  const wrapCallback = (cb) => {
    if (typeof cb !== "function") {
      return cb;
    }
    return function(token) {
      window.__tgSignerTurnstile.lastToken = token || null;
      window.__tgSignerTurnstile.callback = cb;
      return cb(token);
    };
  };

  const install = () => {
    if (!window.turnstile || window.turnstile.__tgSignerWrapped) {
      return;
    }

    const originalRender = window.turnstile.render.bind(window.turnstile);
    window.turnstile.render = function(container, params) {
      try {
        const recorded = {
          sitekey: params?.sitekey || null,
          action: params?.action || null,
          data: params?.cData || null,
          pagedata: params?.chlPageData || null,
        };
        window.__tgSignerTurnstile.renders.push(recorded);
        if (typeof params?.callback === "function") {
          window.__tgSignerTurnstile.callback = params.callback;
          params = { ...params, callback: wrapCallback(params.callback) };
        }
      } catch (e) {
        console.debug("tg-signer turnstile hook failed", e);
      }
      return originalRender(container, params);
    };

    window.turnstile.__tgSignerWrapped = true;
  };

  install();
  const timer = window.setInterval(install, 50);
  window.setTimeout(() => window.clearInterval(timer), 10000);
})();
"""
WEBAPP_SEND_DATA_HOOK_SCRIPT = """
(() => {
  if (window.__tgSignerWebAppData) {
    return;
  }
  window.__tgSignerWebAppData = [];

  const install = () => {
    const app = window.Telegram && window.Telegram.WebApp;
    if (!app || typeof app.sendData !== "function" || app.__tgSignerWrapped) {
      return;
    }
    try {
      const original = app.sendData.bind(app);
      app.sendData = function(data) {
        try {
          window.__tgSignerWebAppData.push(String(data));
        } catch (error) {
          console.debug("tg-signer WebApp data hook failed", error);
        }
        return original(data);
      };
      app.__tgSignerWrapped = true;
    } catch (error) {
      console.debug("tg-signer WebApp sendData wrap failed", error);
    }
  };

  const recordWebViewData = (args) => {
    for (const arg of args) {
      if (arg && typeof arg === "object" && "data" in arg) {
        window.__tgSignerWebAppData.push(String(arg.data));
        return;
      }
      if (typeof arg === "string") {
        window.__tgSignerWebAppData.push(arg);
        return;
      }
    }
  };

  const installWebViewHook = () => {
    const webView = window.Telegram && window.Telegram.WebView;
    if (
      webView &&
      typeof webView.postEvent === "function" &&
      !webView.__tgSignerWrapped
    ) {
      const original = webView.postEvent;
      webView.postEvent = function(eventName) {
        if (eventName === "web_app_data_send") {
          recordWebViewData(Array.prototype.slice.call(arguments, 1));
        }
        return original.apply(this, arguments);
      };
      webView.__tgSignerWrapped = true;
    }

    if (!window.__tgSignerPostMessageWrapped) {
      const originalPostMessage = window.postMessage.bind(window);
      window.postMessage = function(message) {
        try {
          const payload =
            typeof message === "string" ? JSON.parse(message) : message;
          if (payload && payload.eventType === "web_app_data_send") {
            recordWebViewData([payload.eventData]);
          }
        } catch (error) {
          // 不是 JSON 的普通 postMessage 不需要处理。
        }
        return originalPostMessage.apply(window, arguments);
      };
      window.__tgSignerPostMessageWrapped = true;
    }
  };

  installWebViewHook();
  const webViewTimer = window.setInterval(installWebViewHook, 50);
  window.setTimeout(() => window.clearInterval(webViewTimer), 60000);

  install();
  const timer = window.setInterval(install, 50);
  window.setTimeout(() => window.clearInterval(timer), 10000);
})()
"""

Session.START_TIMEOUT = 5  # 原始超时时间为2秒，但一些代理访问会超时，所以这里调大一点

OPENAI_USE_PROMPT = "当前任务需要配置大模型，请确保运行前正确设置`OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`等环境变量，或通过`tg-signer llm-config`持久化配置。"

CHAT_TYPE_LABELS = {
    ChatType.BOT: "BOT",
    ChatType.GROUP: "群组",
    ChatType.SUPERGROUP: "超级群组",
    ChatType.CHANNEL: "频道",
    ChatType.FORUM: "论坛群组",
    ChatType.DIRECT: "频道私信",
}


class ChatFolderError(RuntimeError):
    """Raised when an explicit Telegram chat folder cannot be used."""


def readable_message(message: Message):
    s = "\nMessage: "
    s += f"\n  text: {message.text or ''}"
    if message.photo:
        s += f"\n  图片: [({message.photo.width}x{message.photo.height}) {message.caption}]"
    if message.reply_markup:
        if isinstance(message.reply_markup, InlineKeyboardMarkup):
            s += "\n  InlineKeyboard: "
            for row in message.reply_markup.inline_keyboard:
                s += "\n   "
                for button in row:
                    s += f"{button.text} | "
    return s


def _get_message_text(message: Message) -> str:
    return getattr(message, "text", None) or getattr(message, "caption", None) or ""


def _normalize_option_text(text: str) -> str:
    return "".join(text.split())


def _get_inline_keyboard_buttons(message: Message) -> list[InlineKeyboardButton]:
    if not isinstance(getattr(message, "reply_markup", None), InlineKeyboardMarkup):
        return []
    return [
        button
        for row in message.reply_markup.inline_keyboard
        for button in row
        if button.text
    ]


def readable_chat(chat: Chat):
    type_ = CHAT_TYPE_LABELS.get(chat.type, "个人")

    none_or_dash = lambda x: x or "-"  # noqa: E731

    return f"id: {chat.id}, username: {none_or_dash(chat.username)}, title: {none_or_dash(chat.title)}, type: {type_}, name: {none_or_dash(chat.first_name)}"


def _folder_dynamic_rules(folder: Folder) -> list[str]:
    return [
        label
        for enabled, label in (
            (folder.include_contacts, "联系人"),
            (folder.include_non_contacts, "非联系人"),
            (folder.include_bots, "机器人"),
            (folder.include_groups, "群组"),
            (folder.include_channels, "频道"),
        )
        if enabled
    ]


def _explicit_folder_chats(folder: Folder) -> list[Chat]:
    dynamic_rules = _folder_dynamic_rules(folder)
    if dynamic_rules:
        rules = "、".join(dynamic_rules)
        raise ChatFolderError(
            f"Folder「{folder.name}」包含动态规则（{rules}），当前仅支持手动添加对话的普通 Folder。"
        )

    seen_chat_ids = set()
    chats = []
    for chat in [
        *(folder.pinned_chats or []),
        *(folder.included_chats or []),
    ]:
        if chat is None or chat.id in seen_chat_ids:
            continue
        seen_chat_ids.add(chat.id)
        chats.append(chat)
    return chats


def _select_chat_folder(folders: list[Folder], selector: str) -> Folder:
    selector = selector.strip()
    if selector.isdecimal():
        folder_id = int(selector)
        for folder in folders:
            if folder.id == folder_id:
                return folder

    matches = [folder for folder in folders if folder.name == selector]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        ids = "、".join(str(folder.id) for folder in matches)
        raise ChatFolderError(
            f"存在多个名为「{selector}」的 Folder，请改用 ID（{ids}）。"
        )

    available = "、".join(f"{folder.id}:{folder.name}" for folder in folders)
    if not available:
        available = "无"
    raise ChatFolderError(
        f"未找到 Folder「{selector}」。可用 Folder（ID:名称）：{available}"
    )


def chat_has_forum_topics(chat: Chat) -> bool:
    return chat.type == ChatType.FORUM or (
        chat.type == ChatType.SUPERGROUP and chat.is_forum
    )


def readable_topic(topic: ForumTopic) -> str:
    none_or_dash = lambda x: x or "-"  # noqa: E731
    return (
        f"message_thread_id: {topic.id}, title: {none_or_dash(topic.name)}, "
        f"closed: {bool(getattr(topic, 'is_closed', False))}, "
        f"pinned: {bool(getattr(topic, 'is_pinned', False))}"
    )


_CLIENT_INSTANCES: dict[str, "Client"] = {}

# reference counts and async locks for shared client lifecycle management
# Keyed by account name. Use asyncio locks to serialize start/stop operations
# so multiple coroutines in the same process can safely share one Client.
_CLIENT_REFS: defaultdict[str, int] = defaultdict(int)
_CLIENT_ASYNC_LOCKS: dict[str, asyncio.Lock] = {}

# login bootstrap state keyed by account key. This prevents concurrent tasks
# from repeatedly calling get_me/get_dialogs for the same account.
_LOGIN_ASYNC_LOCKS: dict[str, asyncio.Lock] = {}
_LOGIN_USERS: dict[str, User] = {}

_API_ASYNC_LOCKS: dict[str, asyncio.Lock] = {}
_API_LAST_CALL_AT: dict[str, float] = {}
_API_MIN_INTERVAL_SECONDS = 0.35
_API_FLOODWAIT_PADDING_SECONDS = 0.5
_API_MAX_FLOODWAIT_RETRIES = 2

RouteKey = tuple[ChatId, Optional[int]]
get_timezone = _get_timezone


class Client(SafeGetForumTopics, BaseClient):
    def __init__(self, name: str, *args, **kwargs):
        key = kwargs.pop("key", None)
        super().__init__(name, *args, **kwargs)
        self.key = key or str(pathlib.Path(self.workdir).joinpath(self.name).resolve())
        if self.in_memory and not self.session_string:
            self.load_session_string()
            self.storage = SQLiteStorage(
                name=self.name,
                workdir=self.workdir,
                session_string=self.session_string,
                in_memory=True,
            )

    async def __aenter__(self):
        lock = _CLIENT_ASYNC_LOCKS.get(self.key)
        if lock is None:
            lock = asyncio.Lock()
            _CLIENT_ASYNC_LOCKS[self.key] = lock
        async with lock:
            if not _CLIENT_REFS[self.key] and not self.is_initialized:
                try:
                    await self.start()
                except (Exception, asyncio.CancelledError):
                    # get_me 可能在连接已建立、消息分发未初始化时失败。
                    if self.is_connected:
                        try:
                            await self.disconnect()
                        except Exception:
                            logger.warning(
                                "清理启动失败的 Telegram 连接时出错", exc_info=True
                            )
                    raise
            # 只记录成功进入的使用者，让启动失败后的下一次进入重新启动客户端。
            _CLIENT_REFS[self.key] += 1
            return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        lock = _CLIENT_ASYNC_LOCKS.get(self.key)
        if lock is None:
            return
        async with lock:
            _CLIENT_REFS[self.key] -= 1
            if _CLIENT_REFS[self.key] == 0:
                try:
                    await self.stop()
                except ConnectionError:
                    pass
                _CLIENT_INSTANCES.pop(self.key, None)

    @property
    def session_string_file(self):
        return self.workdir / (self.name + ".session_string")

    async def save_session_string(self):
        with open(self.session_string_file, "w") as fp:
            fp.write(await self.export_session_string())

    def load_session_string(self):
        logger.info("Loading session_string from local file.")
        if self.session_string_file.is_file():
            with open(self.session_string_file, "r") as fp:
                self.session_string = fp.read()
                logger.info("The session_string has been loaded.")
        return self.session_string

    async def log_out(self):
        result = await super().log_out()
        if self.session_string_file.is_file():
            os.remove(self.session_string_file)
        return result


def get_api_config():
    api_id = int(os.environ.get("TG_API_ID", 611335))
    api_hash = os.environ.get("TG_API_HASH", "d524b414d21f4d37f08684c1df41ac9c")
    return api_id, api_hash


def get_proxy(proxy: str = None):
    proxy = proxy or os.environ.get("TG_PROXY")
    if proxy:
        r = parse.urlparse(proxy)
        return {
            "scheme": r.scheme,
            "hostname": r.hostname,
            "port": r.port or _PROXY_DEFAULT_PORTS.get(r.scheme),
            "username": r.username,
            "password": r.password,
        }
    return None


def proxy_to_url(proxy: dict | None) -> Optional[str]:
    """将 Telegram 代理配置转换为 HTTP 客户端可复用的代理 URL。"""
    if not proxy:
        return None
    scheme = proxy.get("scheme")
    hostname = proxy.get("hostname")
    port = proxy.get("port")
    if not scheme or not hostname or not port:
        return None
    auth = ""
    if proxy.get("username"):
        username = parse.quote(str(proxy["username"]), safe="")
        password = parse.quote(str(proxy.get("password") or ""), safe="")
        auth = f"{username}:{password}@"
    return f"{scheme}://{auth}{hostname}:{port}"


def get_client(
    name: str = "my_account",
    proxy: dict = None,
    workdir: Union[str, pathlib.Path] = ".",
    session_string: str = None,
    in_memory: bool = False,
    **kwargs,
) -> Client:
    proxy = proxy or get_proxy()
    api_id, api_hash = get_api_config()
    key = str(pathlib.Path(workdir).joinpath(name).resolve())
    if key in _CLIENT_INSTANCES:
        return _CLIENT_INSTANCES[key]
    client = Client(
        name,
        api_id=api_id,
        api_hash=api_hash,
        proxy=proxy,
        workdir=workdir,
        session_string=session_string,
        in_memory=in_memory,
        key=key,
        **kwargs,
    )
    _CLIENT_INSTANCES[key] = client
    return client


def make_dirs(path: pathlib.Path, exist_ok=True):
    path = pathlib.Path(path)
    if not path.is_dir():
        os.makedirs(path, exist_ok=exist_ok)
    return path


def get_event_loop() -> asyncio.AbstractEventLoop:
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = None
    if loop is None or loop.is_closed():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop


ConfigT = TypeVar("ConfigT", bound=BaseJSONConfig)
ApiCallResultT = TypeVar("ApiCallResultT")


class BaseUserWorker(Generic[ConfigT]):
    _workdir = "."
    _tasks_dir = "tasks"
    cfg_cls: Type["ConfigT"] = BaseJSONConfig

    def __init__(
        self,
        task_name: str = None,
        session_dir: str = ".",
        account: str = "my_account",
        proxy=None,
        workdir=None,
        session_string: str = None,
        in_memory: bool = False,
        *,
        loop: Optional[asyncio.AbstractEventLoop] = None,
    ):
        self.task_name = task_name or "my_task"
        self._session_dir = pathlib.Path(session_dir)
        self._account = account
        self._proxy = proxy
        if workdir:
            self._workdir = pathlib.Path(workdir)
        self.loop = loop if loop is not None else get_event_loop()
        self.app = get_client(
            account,
            proxy,
            workdir=self._session_dir,
            session_string=session_string,
            in_memory=in_memory,
        )
        self.user: Optional[User] = None
        self._config = None
        self.context = self.ensure_ctx()

    def ensure_ctx(self):
        return {}

    def app_run(self, coroutine):
        self.loop.run_until_complete(coroutine)

    @property
    def workdir(self) -> pathlib.Path:
        workdir = self._workdir
        make_dirs(workdir)
        return pathlib.Path(workdir)

    @property
    def tasks_dir(self):
        tasks_dir = self.workdir / self._tasks_dir
        make_dirs(tasks_dir)
        return pathlib.Path(tasks_dir)

    @property
    def task_dir(self):
        task_dir = self.tasks_dir / self.task_name
        make_dirs(task_dir)
        return task_dir

    def get_user_dir(self, user: User):
        user_dir = self.workdir / "users" / str(user.id)
        make_dirs(user_dir)
        return user_dir

    @property
    def config_file(self):
        return self.task_dir.joinpath("config.json")

    @property
    def config(self) -> ConfigT:
        return self._config or self.load_config()

    @config.setter
    def config(self, value):
        self._config = value

    def log(self, msg, level: str = "INFO", **kwargs):
        msg = f"账户「{self._account}」- 任务「{self.task_name}」: {msg}"
        if level.upper() == "INFO":
            logger.info(msg, **kwargs)
        elif level.upper() == "WARNING":
            logger.warning(msg, **kwargs)
        elif level.upper() == "ERROR":
            logger.error(msg, **kwargs)
        elif level.upper() == "CRITICAL":
            logger.critical(msg, **kwargs)
        else:
            logger.debug(msg, **kwargs)

    async def _call_telegram_api(
        self,
        operation: str,
        call: Callable[[], Awaitable[ApiCallResultT]],
        *,
        retry_on_floodwait: bool = True,
    ) -> ApiCallResultT:
        key = self.app.key
        lock = _API_ASYNC_LOCKS.get(key)
        if lock is None:
            lock = asyncio.Lock()
            _API_ASYNC_LOCKS[key] = lock

        retries_left = _API_MAX_FLOODWAIT_RETRIES
        while True:
            async with lock:
                loop = asyncio.get_running_loop()
                last_called_at = _API_LAST_CALL_AT.get(key)
                if last_called_at is not None:
                    wait_for = _API_MIN_INTERVAL_SECONDS - (
                        loop.time() - last_called_at
                    )
                    if wait_for > 0:
                        await asyncio.sleep(wait_for)
                try:
                    result = await call()
                    _API_LAST_CALL_AT[key] = loop.time()
                    return result
                except errors.FloodWait as e:
                    _API_LAST_CALL_AT[key] = loop.time()
                    if not retry_on_floodwait or retries_left <= 0:
                        raise
                    retries_left -= 1
                    wait_seconds = (
                        max(float(getattr(e, "value", 0) or 0), 0)
                        + _API_FLOODWAIT_PADDING_SECONDS
                    )
                    self.log(
                        f"{operation} 触发 FloodWait，等待 {wait_seconds:.1f}s 后重试（剩余重试 {retries_left} 次）",
                        level="WARNING",
                    )
                    await asyncio.sleep(wait_seconds)

    def ask_for_config(self):
        raise NotImplementedError

    def write_config(self, config: BaseJSONConfig):
        with open(self.config_file, "w", encoding="utf-8") as fp:
            json.dump(config.to_jsonable(), fp, ensure_ascii=False)

    def reconfig(self):
        config = self.ask_for_config()
        self.write_config(config)
        return config

    def load_config(self, cfg_cls: Type[ConfigT] = None) -> ConfigT:
        cfg_cls = cfg_cls or self.cfg_cls
        if not self.config_file.exists():
            config = self.reconfig()
        else:
            with open(self.config_file, "r", encoding="utf-8") as fp:
                result = cfg_cls.load(json.load(fp))
                if result is None:
                    raise ValueError(
                        f"配置文件 {self.config_file} 格式不正确或版本不匹配。"
                        f"请检查配置文件格式是否符合要求。"
                    )
                config, from_old = result
                if from_old:
                    self.write_config(config)
        self.config = config
        return config

    def get_task_list(self):
        signs = []
        for d in os.listdir(self.tasks_dir):
            if self.tasks_dir.joinpath(d).is_dir():
                signs.append(d)
        return signs

    def list_(self):
        for d in self.get_task_list():
            print_to_user(d)

    async def list_folders(self):
        self.log("开始获取对话 Folder...")
        async with self.app:
            folders = await self._call_telegram_api(
                "messages.GetDialogFilters", self.app.get_folders
            )

        if not folders:
            print_to_user("未找到普通 Folder。")
            return folders

        for folder in folders:
            dynamic_rules = _folder_dynamic_rules(folder)
            if dynamic_rules:
                support = f"不支持动态规则: {'、'.join(dynamic_rules)}"
                chat_count = "-"
            else:
                support = "支持"
                chat_count = str(len(_explicit_folder_chats(folder)))
            print_to_user(
                f"id: {folder.id}, name: {folder.name}, "
                f"chats: {chat_count}, mode: {support}"
            )
        return folders

    def set_me(self, user: User):
        self.user = user
        with open(
            self.get_user_dir(user).joinpath("me.json"), "w", encoding="utf-8"
        ) as fp:
            fp.write(str(user))

    async def login(
        self,
        num_of_dialogs=20,
        print_chat=True,
        folder: Optional[str] = None,
    ):
        self.log("开始登录...")
        app = self.app
        key = app.key
        lock = _LOGIN_ASYNC_LOCKS.get(key)
        if lock is None:
            lock = asyncio.Lock()
            _LOGIN_ASYNC_LOCKS[key] = lock

        async with lock:
            me = _LOGIN_USERS.get(key)
            if me is None:
                async with app:
                    me = await self._call_telegram_api("users.GetFullUser", app.get_me)

                    async def load_latest_chats():
                        selected_folder = None
                        if folder is None:
                            chats = []
                            async for dialog in app.get_dialogs(limit=num_of_dialogs):
                                chats.append(dialog.chat)
                        else:
                            folders = await app.get_folders()
                            selected_folder = _select_chat_folder(folders, folder)
                            chats = _explicit_folder_chats(selected_folder)

                        latest_chats = [
                            {
                                "id": chat.id,
                                "title": chat.title,
                                "type": chat.type,
                                "username": chat.username,
                                "first_name": chat.first_name,
                                "last_name": chat.last_name,
                            }
                            for chat in chats
                        ]
                        return chats, latest_chats, selected_folder

                    (
                        chats,
                        latest_chats,
                        selected_folder,
                    ) = await self._call_telegram_api(
                        "messages.GetDialogFilters"
                        if folder is not None
                        else "messages.GetDialogs",
                        load_latest_chats,
                    )

                    if print_chat:
                        if selected_folder is not None:
                            print_to_user(
                                f"Folder: id: {selected_folder.id}, "
                                f"name: {selected_folder.name}"
                            )
                        for chat in chats:
                            print_to_user(readable_chat(chat))
                            if chat_has_forum_topics(chat):
                                try:
                                    topics = await asyncio.wait_for(
                                        self.get_forum_topics(chat.id, limit=20),
                                        timeout=5,
                                    )
                                    for topic in topics:
                                        print_to_user(f"  {readable_topic(topic)}")
                                except (asyncio.TimeoutError, errors.RPCError):
                                    # Keep login robust: many chats don't support
                                    # forum topics or the current account may not
                                    # have permissions to read them.
                                    pass

                    with open(
                        self.get_user_dir(me).joinpath("latest_chats.json"),
                        "w",
                        encoding="utf-8",
                    ) as fp:
                        json.dump(
                            latest_chats,
                            fp,
                            indent=4,
                            default=Object.default,
                            ensure_ascii=False,
                        )
                    await self._call_telegram_api(
                        "auth.ExportAuthorization", self.app.save_session_string
                    )
                _LOGIN_USERS[key] = me
            else:
                self.log("检测到同账号已完成登录初始化，复用已有会话信息")
            self.set_me(me)

    async def logout(self):
        self.log("开始登出...")
        is_authorized = await self.app.connect()
        if not is_authorized:
            await self.app.storage.delete()
            _LOGIN_USERS.pop(self.app.key, None)
            self.user = None
            return None
        await self.app.initialize()
        result = await self.app.log_out()
        _LOGIN_USERS.pop(self.app.key, None)
        self.user = None
        return result

    async def send_message(
        self,
        chat_id: Union[int, str],
        text: str,
        delete_after: int = None,
        message_thread_id: Optional[int] = None,
        **kwargs,
    ):
        """
        发送文本消息
        :param chat_id:
        :param text:
        :param delete_after: 秒, 发送消息后进行删除，``None`` 表示不删除, ``0`` 表示立即删除.
        :param message_thread_id: 群组内话题ID
        :param kwargs:
        :return:
        """
        send_kwargs = dict(kwargs)
        if message_thread_id is not None:
            send_kwargs["message_thread_id"] = message_thread_id
        message = await self._call_telegram_api(
            "messages.SendMessage",
            lambda: self.app.send_message(chat_id, text, **send_kwargs),
        )
        if delete_after is not None:
            self.log(
                f"Message「{text}」 to {chat_id} will be deleted after {delete_after} seconds."
            )
            self.log("Waiting...")
            await asyncio.sleep(delete_after)
            await self._call_telegram_api("messages.DeleteMessages", message.delete)
            self.log(f"Message「{text}」 to {chat_id} deleted!")
        return message

    async def send_dice(
        self,
        chat_id: Union[int, str],
        emoji: str = "🎲",
        delete_after: int = None,
        message_thread_id: Optional[int] = None,
        **kwargs,
    ):
        """
        发送DICE类型消息
        :param chat_id:
        :param emoji: Should be one of "🎲", "🎯", "🏀", "⚽", "🎳", or "🎰".
        :param delete_after:
        :param kwargs:
        :return:
        """
        emoji = emoji.strip()
        if emoji not in DICE_EMOJIS:
            self.log(
                f"Warning, emoji should be one of {', '.join(DICE_EMOJIS)}",
                level="WARNING",
            )
        send_kwargs = dict(kwargs)
        if message_thread_id is not None:
            send_kwargs["message_thread_id"] = message_thread_id
        message = await self._call_telegram_api(
            "messages.SendMedia",
            lambda: self.app.send_dice(chat_id, emoji, **send_kwargs),
        )
        if message and delete_after is not None:
            self.log(
                f"Dice「{emoji}」 to {chat_id} will be deleted after {delete_after} seconds."
            )
            self.log("Waiting...")
            await asyncio.sleep(delete_after)
            await self._call_telegram_api("messages.DeleteMessages", message.delete)
            self.log(f"Dice「{emoji}」 to {chat_id} deleted!")
        return message

    async def search_members(
        self, chat_id: Union[int, str], query: str, admin=False, limit=10
    ):
        filter_ = ChatMembersFilter.SEARCH
        if admin:
            filter_ = ChatMembersFilter.ADMINISTRATORS
            query = ""
        async for member in self.app.get_chat_members(
            chat_id, query, limit=limit, filter=filter_
        ):
            yield member

    async def list_members(
        self, chat_id: Union[int, str], query: str = "", admin=False, limit=10
    ):
        async with self.app:
            async for member in self.search_members(chat_id, query, admin, limit):
                print_to_user(
                    User(
                        id=member.user.id,
                        username=member.user.username,
                        first_name=member.user.first_name,
                        last_name=member.user.last_name,
                        is_bot=member.user.is_bot,
                    )
                )

    async def get_forum_topics(self, chat_id: Union[int, str], limit: int = 20):
        topics = []

        async def _collect_topics():
            async for topic in self.app.get_forum_topics(chat_id, limit=limit):
                topics.append(topic)
            return topics

        return await self._call_telegram_api("channels.GetForumTopics", _collect_topics)

    async def list_topics(self, chat_id: Union[int, str], limit: int = 20):
        if self.user is None:
            await self.login(print_chat=False)
        async with self.app:
            try:
                topics = await self.get_forum_topics(chat_id, limit=limit)
            except errors.RPCError as e:
                print_to_user(f"获取话题失败: {e}")
                return []
            if not topics:
                print_to_user("未获取到话题，可能该聊天未开启话题或无权限。")
                return []
            for topic in topics:
                print_to_user(readable_topic(topic))
            return topics

    def export(self):
        with open(self.config_file, "r", encoding="utf-8") as fp:
            data = fp.read()
        return data

    def import_(self, config_str: str):
        with open(self.config_file, "w", encoding="utf-8") as fp:
            fp.write(config_str)

    def ask_one(self):
        raise NotImplementedError

    def ensure_ai_cfg(self):
        cfg_manager = OpenAIConfigManager(self.workdir)
        cfg = cfg_manager.load_config()
        if not cfg:
            cfg = cfg_manager.ask_for_config()
        return cfg

    def get_ai_tools(self):
        return AITools(self.ensure_ai_cfg())


class Waiter:
    def __init__(self):
        self.waiting_ids = set()
        self.waiting_counter = Counter()

    def add(self, elm):
        self.waiting_ids.add(elm)
        self.waiting_counter[elm] += 1

    def discard(self, elm):
        self.waiting_ids.discard(elm)
        self.waiting_counter.pop(elm, None)

    def sub(self, elm):
        self.waiting_counter[elm] -= 1
        if self.waiting_counter[elm] <= 0:
            self.discard(elm)

    def clear(self):
        self.waiting_ids.clear()
        self.waiting_counter.clear()

    def __bool__(self):
        return bool(self.waiting_ids)

    def __repr__(self):
        return f"<{self.__class__.__name__}: {self.waiting_counter}>"


class UserSignerWorkerContext(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    waiter: Waiter
    sign_chats: defaultdict[RouteKey, list[SignChatV3]]  # 签到配置列表
    resolved_route_keys: dict[RouteKey, RouteKey]
    chat_messages: defaultdict[
        RouteKey,
        Annotated[
            dict[int, Optional[Message]],
            Field(default_factory=dict),
        ],
    ]  # 收到的消息，key为(chat id, message_thread_id)
    waiting_message: Optional[Message]  # 正在处理的消息


class UserSigner(BaseUserWorker[SignConfigV3]):
    _workdir = ".signer"
    _tasks_dir = "signs"
    cfg_cls = SignConfigV3
    context: UserSignerWorkerContext
    _DEFAULT_REPEAT_SUCCESS_KEYWORDS = ("签到成功", "签到日期", "当前持有")
    _DEFAULT_REPEAT_DONE_KEYWORDS = (
        "已经签过到了",
        "今天已经签过到了",
        "已经签到",
        "今日已签到",
        "签到是无聊的活动哦",
    )

    def ensure_ctx(self) -> UserSignerWorkerContext:
        return UserSignerWorkerContext(
            waiter=Waiter(),
            sign_chats=defaultdict(list),
            resolved_route_keys={},
            chat_messages=defaultdict(dict),
            waiting_message=None,
        )

    @property
    def sign_record_store(self) -> SignRecordStore:
        return SignRecordStore(self.workdir)

    @staticmethod
    def get_route_key(
        chat_id: ChatId, message_thread_id: Optional[int] = None
    ) -> RouteKey:
        return chat_id, message_thread_id

    async def resolve_chat_route_key(self, chat: SignChatV3) -> RouteKey:
        route_key = self.get_route_key(chat.chat_id, chat.message_thread_id)
        resolved_route_key = self.context.resolved_route_keys.get(route_key)
        if resolved_route_key is not None:
            return resolved_route_key
        if isinstance(chat.chat_id, int):
            resolved_route_key = route_key
        else:
            resolved_chat = await self._call_telegram_api(
                "contacts.ResolveUsername",
                lambda: self.app.get_chat(chat.chat_id),
            )
            resolved_route_key = self.get_route_key(
                resolved_chat.id, chat.message_thread_id
            )
        self.context.resolved_route_keys[route_key] = resolved_route_key
        return resolved_route_key

    def get_runtime_route_key(self, chat: SignChatV3) -> RouteKey:
        route_key = self.get_route_key(chat.chat_id, chat.message_thread_id)
        return self.context.resolved_route_keys.get(route_key, route_key)

    @property
    def sign_record_file(self):
        sign_record_dir = self.task_dir / str(self.user.id)
        make_dirs(sign_record_dir)
        return sign_record_dir / "sign_record.json"

    @property
    def legacy_sign_record_file(self):
        return self.task_dir / "sign_record.json"

    def _ask_actions(
        self, input_: UserInput, available_actions: List[SupportAction] = None
    ) -> List[ActionT]:
        print_to_user(f"{input_.index_str}开始配置<动作>，请按照实际签到顺序配置。")
        available_actions = available_actions or list(SupportAction)
        actions = []
        while True:
            try:
                local_input_ = UserInput()
                print_to_user(f"第{len(actions) + 1}个动作: ")
                for action in available_actions:
                    print_to_user(f"  {action.value}: {action.desc}")
                print_to_user()
                action_str = local_input_("输入对应的数字选择动作: ").strip()
                action = SupportAction(int(action_str))
                if action not in available_actions:
                    raise ValueError(f"不支持的动作: {action}")
                if len(actions) == 0 and action not in [
                    SupportAction.SEND_TEXT,
                    SupportAction.SEND_DICE,
                ]:
                    raise ValueError(
                        f"第一个动作必须为「{SupportAction.SEND_TEXT.desc}」或「{SupportAction.SEND_DICE.desc}」"
                    )
                if action == SupportAction.SEND_TEXT:
                    text = local_input_("输入要发送的文本: ")
                    actions.append(SendTextAction(text=text))
                elif action == SupportAction.SEND_DICE:
                    dice = local_input_("输入要发送的骰子（如 🎲, 🎯）: ")
                    actions.append(SendDiceAction(dice=dice))
                elif action == SupportAction.CLICK_KEYBOARD_BY_TEXT:
                    text_of_btn_to_click = local_input_("键盘中需要点击的按钮文本: ")
                    actions.append(ClickKeyboardByTextAction(text=text_of_btn_to_click))
                elif action == SupportAction.CHOOSE_OPTION_BY_IMAGE:
                    print_to_user(
                        "图片识别将使用大模型回答，请确保大模型支持图片识别。"
                    )
                    actions.append(ChooseOptionByImageAction())
                elif action == SupportAction.CHOOSE_OPTION_BY_TEXT:
                    print_to_user("文本题面选项将使用大模型回答。")
                    actions.append(ChooseOptionByTextAction())
                elif action == SupportAction.REPLY_BY_CALCULATION_PROBLEM:
                    print_to_user("计算题将使用大模型回答。")
                    actions.append(ReplyByCalculationProblemAction())
                elif action == SupportAction.CHOOSE_OPTION_BY_GIF:
                    print_to_user(
                        "GIF验证码识别将使用大模型回答。\n"
                        "此动作用于处理：Bot先发送带按钮的消息，再发送GIF验证码的场景。"
                    )
                    actions.append(ChooseOptionByGifAction())
                elif action == SupportAction.OPEN_WEBAPP_BY_TEXT:
                    text_of_btn_to_click = local_input_(
                        "Telegram消息中要点击的小程序按钮文本: "
                    )
                    page_button_text = local_input_(
                        "小程序页面中要点击的按钮文本（可选，留空则等待WebApp自动回传）: "
                    )
                    ready_text = local_input_(
                        "点击前需要等待出现的文本（如 验证成功，可选，直接回车跳过）: "
                    ).strip()
                    response_url_contains = local_input_(
                        "点击后需要监听的接口URL片段（如 /auth/checkin/submit，可选）: "
                    ).strip()
                    success_text = local_input_(
                        "点击后期望出现的成功文本（可选，直接回车跳过）: "
                    ).strip()
                    turnstile_enabled = (
                        local_input_("是否处理 Cloudflare Turnstile 验证？(y/N): ")
                        .strip()
                        .lower()
                        == "y"
                    )
                    turnstile_use_2captcha = False
                    if turnstile_enabled:
                        turnstile_use_2captcha = (
                            local_input_(
                                "Turnstile 自动点击失败后是否使用 2captcha？(y/N): "
                            )
                            .strip()
                            .lower()
                            == "y"
                        )
                    captcha_image_selector = local_input_(
                        "验证码图片选择器（可选，留空则不启用TwoCaptcha）: "
                    ).strip()
                    captcha_input_selector = None
                    captcha_submit_selector = None
                    captcha_success_text = None
                    two_captcha_api_key = None
                    if captcha_image_selector:
                        captcha_input_selector = local_input_(
                            "验证码输入框选择器: "
                        ).strip()
                        captcha_submit_selector = (
                            local_input_(
                                "验证码提交按钮选择器（可选，直接回车跳过）: "
                            ).strip()
                            or None
                        )
                        captcha_success_text = (
                            local_input_(
                                "验证码成功文本（可选，直接回车跳过）: "
                            ).strip()
                            or None
                        )
                        two_captcha_api_key = (
                            local_input_(
                                "2captcha API Key（可选，直接回车则改用环境变量TWOCAPTCHA_API_KEY）: "
                            ).strip()
                            or None
                        )
                    actions.append(
                        OpenWebAppByTextAction(
                            text=text_of_btn_to_click,
                            page_button_text=page_button_text,
                            ready_text=ready_text or None,
                            response_url_contains=response_url_contains or None,
                            success_text=success_text or None,
                            turnstile_enabled=turnstile_enabled,
                            turnstile_use_2captcha=turnstile_use_2captcha,
                            captcha_image_selector=captcha_image_selector or None,
                            captcha_input_selector=captcha_input_selector or None,
                            captcha_submit_selector=captcha_submit_selector,
                            captcha_success_text=captcha_success_text,
                            two_captcha_api_key=two_captcha_api_key,
                        )
                    )
                else:
                    raise ValueError(f"不支持的动作: {action}")
                if local_input_("是否继续添加动作？(y/N)：").strip().lower() != "y":
                    break
            except (ValueError, ValidationError) as e:
                print_to_user("错误: ")
                print_to_user(e)
        input_.incr()
        return actions

    def ask_one(self) -> SignChatV3:
        input_ = UserInput(numbering_lang="chinese_simple")
        chat_id = parse_chat_id_or_username(
            input_("Chat ID（登录时最近对话输出中的ID或@username）: ")
        )
        name = input_("Chat名称（可选）: ")
        use_message_thread = (
            input_("是否发送到话题（message_thread_id）？(y/N)：").strip().lower()
            == "y"
        )
        message_thread_id = None
        if use_message_thread:
            message_thread_id = int(input_("message_thread_id: "))
        actions = self._ask_actions(input_)
        delete_after = (
            input_(
                "等待N秒后删除消息（发送消息后等待进行删除, '0'表示立即删除, 不需要删除直接回车）, N: "
            )
            or None
        )
        if delete_after:
            delete_after = int(delete_after)
        cfgs = {
            "chat_id": chat_id,
            "message_thread_id": message_thread_id,
            "name": name,
            "delete_after": delete_after,
            "actions": actions,
        }
        return SignChatV3.model_validate(cfgs)

    def ask_for_config(self) -> "SignConfigV3":
        chats = []
        i = 1
        print_to_user(f"开始配置任务<{self.task_name}>\n")
        while True:
            print_to_user(f"第{i}个任务: ")
            try:
                chat = self.ask_one()
                print_to_user(chat)
                print_to_user(f"第{i}个任务配置成功\n")
                chats.append(chat)
            except Exception as e:
                print_to_user(e)
                print_to_user("配置失败")
                i -= 1
            continue_ = input("继续配置任务？(y/N)：")
            if continue_.strip().lower() != "y":
                break
            i += 1
        sign_at_prompt = "签到时间（time或crontab表达式，如'06:00:00'或'0 6 * * *'）: "
        sign_at_str = input(sign_at_prompt) or "06:00:00"
        while not (sign_at := self._validate_sign_at(sign_at_str)):
            print_to_user("请输入正确的时间格式")
            sign_at_str = input(sign_at_prompt) or "06:00:00"

        random_seconds_str = input("签到时间误差随机秒数（默认为0）: ") or "0"
        random_seconds = int(float(random_seconds_str))
        config = SignConfigV3.model_validate(
            {
                "chats": chats,
                "sign_at": sign_at,
                "random_seconds": random_seconds,
            }
        )
        if config.requires_ai:
            print_to_user(OPENAI_USE_PROMPT)
        return config

    def _validate_sign_at(
        self,
        sign_at_str: str,
    ) -> Optional[str]:
        sign_at_str = sign_at_str.replace("：", ":").strip()

        try:
            sign_at = dt_time.fromisoformat(sign_at_str)
            crontab_expr = self._time_to_crontab(sign_at)
        except ValueError:
            try:
                croniter(sign_at_str)
                crontab_expr = sign_at_str
            except CroniterBadCronError:
                self.log(f"时间格式错误: {sign_at_str}", level="error")
                return None
        return crontab_expr

    @staticmethod
    def _time_to_crontab(sign_at: dt_time) -> str:
        return f"{sign_at.minute} {sign_at.hour} * * *"

    def load_sign_record(self):
        user_id = str(self.user.id)
        store = self.sign_record_store
        if not store.has_records(self.task_name, user_id):
            # Import legacy JSON lazily so existing workdirs keep working
            # without requiring an explicit migration step first.
            imported_paths = []
            if store.import_json_file(
                self.task_name,
                user_id,
                self.sign_record_file,
                account=self._account,
            ):
                imported_paths.append(self.sign_record_file)
            if store.import_json_file(
                self.task_name,
                user_id,
                self.legacy_sign_record_file,
                account=self._account,
            ):
                imported_paths.append(self.legacy_sign_record_file)
            if imported_paths:
                joined_paths = ", ".join(str(path) for path in imported_paths)
                self.log(
                    f"检测到旧版签到记录文件，已自动导入 SQLite: {joined_paths}。建议执行 `tg-signer migrate-sign-records` 统一迁移历史记录。",
                    level="WARNING",
                )
        return store.load_records(self.task_name, user_id)

    def persist_sign_record(
        self, sign_record: dict[str, str], sign_date: str, signed_at: str
    ) -> None:
        sign_record[sign_date] = signed_at
        self.sign_record_store.upsert_record(
            self.task_name,
            str(self.user.id),
            sign_date,
            signed_at,
            account=self._account,
        )

    async def sign_a_chat(
        self,
        chat: SignChatV3,
        max_flow_retries: int = 3,
    ):
        self.log(f"开始执行: \n{chat}")

        for flow_attempt in range(max_flow_retries):
            if flow_attempt > 0:
                self.log(f"第 {flow_attempt + 1} 次从头重新执行签到流程...")
                await asyncio.sleep(2)

            need_retry = False
            for action in chat.actions:
                self.log(f"等待处理动作: {action}")
                result = await self.wait_for(chat, action)
                if result == "RETRY_FLOW":
                    self.log("验证码失败，将从头重新执行签到流程", level="WARNING")
                    need_retry = True
                    break
                self.log(f"处理完成: {action}")
                self.context.waiting_message = None
                await asyncio.sleep(chat.action_interval)

            if not need_retry:
                return  # 成功完成

        self.log(f"签到流程重试 {max_flow_retries} 次后仍失败", level="ERROR")

    async def run(
        self,
        num_of_dialogs=20,
        only_once: bool = False,
        force_rerun: bool = False,
        folder: Optional[str] = None,
    ):
        if self.app.in_memory or self.app.session_string:
            return await self.in_memory_run(
                num_of_dialogs,
                only_once=only_once,
                force_rerun=force_rerun,
                folder=folder,
            )
        return await self.normal_run(
            num_of_dialogs,
            only_once=only_once,
            force_rerun=force_rerun,
            folder=folder,
        )

    async def in_memory_run(
        self,
        num_of_dialogs=20,
        only_once: bool = False,
        force_rerun: bool = False,
        folder: Optional[str] = None,
    ):
        async with self.app:
            await self.normal_run(
                num_of_dialogs,
                only_once=only_once,
                force_rerun=force_rerun,
                folder=folder,
            )

    async def normal_run(
        self,
        num_of_dialogs=20,
        only_once: bool = False,
        force_rerun: bool = False,
        folder: Optional[str] = None,
    ):
        if self.user is None:
            await self.login(num_of_dialogs, print_chat=True, folder=folder)

        config = self.load_config(self.cfg_cls)
        if config.requires_ai:
            self.ensure_ai_cfg()

        sign_record = self.load_sign_record()
        chat_ids = [c.chat_id for c in config.chats]

        async def sign_once():
            for chat in config.chats:
                route_key = None
                try:
                    route_key = await self.resolve_chat_route_key(chat)
                    self.context.sign_chats[route_key].append(chat)
                    await self.sign_a_chat(chat)
                except errors.RPCError as _e:
                    self.log(f"签到失败: {_e} \nchat: \n{chat}")
                    logger.warning(_e, exc_info=True)
                    continue
                except Exception as exc:
                    # 单个 chat 的异常不应拖垮整轮签到，否则外层重启后会重复执行前序任务。
                    self.log(f"签到异常: {exc} \nchat: \n{chat}", level="ERROR")
                    logger.exception(exc)
                    continue

                if route_key is not None:
                    self.context.chat_messages[route_key].clear()
                await asyncio.sleep(config.sign_interval)
            self.persist_sign_record(sign_record, str(now.date()), now.isoformat())

        def need_sign(last_date_str):
            if force_rerun:
                return True
            if last_date_str not in sign_record:
                return True
            _last_sign_at = datetime.fromisoformat(sign_record[last_date_str])
            self.log(f"上次执行时间: {_last_sign_at}")
            _cron_it = croniter(self._validate_sign_at(config.sign_at), _last_sign_at)
            _next_run: datetime = _cron_it.next(datetime)
            if _next_run > now:
                self.log("当前未到下次执行时间，无需执行")
                return False
            return True

        while True:
            try:
                async with self.app:
                    now = get_now()
                    self.log(f"当前时间: {now}")
                    now_date_str = str(now.date())
                    self.context = self.ensure_ctx()
                    if need_sign(now_date_str):
                        self.log(f"为以下Chat添加消息回调处理函数：{chat_ids}")
                        chat_filter = filters.chat(chat_ids)
                        handlers = (
                            MessageHandler(self.on_message, chat_filter),
                            EditedMessageHandler(self.on_edited_message, chat_filter),
                        )
                        for handler in handlers:
                            self.app.add_handler(handler)
                        try:
                            await sign_once()
                        finally:
                            self.context.waiting_message = None
                            for handler in handlers:
                                self.app.remove_handler(handler)

            except (OSError, errors.Unauthorized) as e:
                logger.exception(e)
                await asyncio.sleep(30)
                continue

            if only_once:
                break
            cron_it = croniter(self._validate_sign_at(config.sign_at), now)
            next_run: datetime = cron_it.next(datetime) + timedelta(
                seconds=random.randint(0, int(config.random_seconds))
            )
            self.log(f"下次运行时间: {next_run}")
            await asyncio.sleep((next_run - now).total_seconds())

    async def run_once(self, num_of_dialogs, folder: Optional[str] = None):
        return await self.run(
            num_of_dialogs,
            only_once=True,
            force_rerun=True,
            folder=folder,
        )

    async def send_text(
        self,
        chat_id: Union[int, str],
        text: str,
        delete_after: int = None,
        message_thread_id: Optional[int] = None,
        **kwargs,
    ):
        if self.user is None:
            await self.login(print_chat=False)
        async with self.app:
            await self.send_message(
                chat_id,
                text,
                delete_after,
                message_thread_id=message_thread_id,
                **kwargs,
            )

    async def send_dice_cli(
        self,
        chat_id: Union[str, int],
        emoji: str = "🎲",
        delete_after: int = None,
        message_thread_id: Optional[int] = None,
        **kwargs,
    ):
        if self.user is None:
            await self.login(print_chat=False)
        async with self.app:
            await self.send_dice(
                chat_id,
                emoji,
                delete_after,
                message_thread_id=message_thread_id,
                **kwargs,
            )

    async def _on_message(self, client: Client, message: Message):
        message_thread_id = getattr(message, "message_thread_id", None)
        route_key = self.get_route_key(message.chat.id, message_thread_id)
        chats = self.context.sign_chats.get(route_key)
        if not chats and message_thread_id is not None:
            route_key = self.get_route_key(message.chat.id, None)
            chats = self.context.sign_chats.get(route_key)
        if not chats:
            self.log("忽略意料之外的聊天", level="WARNING")
            return
        self.context.chat_messages[route_key][message.id] = message

    async def on_message(self, client: Client, message: Message):
        self.log(
            f"收到来自「{message.from_user.username or message.from_user.id}」的消息: {readable_message(message)}"
        )
        await self._on_message(client, message)

    async def on_edited_message(self, client, message: Message):
        self.log(
            f"收到来自「{message.from_user.username or message.from_user.id}」对消息的更新，消息: {readable_message(message)}"
        )
        # 避免更新正在处理的消息，等待处理完成
        while (
            self.context.waiting_message
            and self.context.waiting_message.id == message.id
        ):
            await asyncio.sleep(0.3)
        await self._on_message(client, message)

    async def _click_keyboard_by_text(
        self, action: ClickKeyboardByTextAction, message: Message
    ):
        found = self._find_callback_button(message, action.text)
        if not found:
            reply_found = self._find_reply_keyboard_button(message, action.text)
            if not reply_found:
                return False
            btn = reply_found[1]
            if btn.web_app:
                self.log(
                    f"回复键盘按钮「{btn.text}」是 WebApp，请使用 action=8 打开，"
                    "不能通过发送同名文本完成验证。",
                    level="WARNING",
                )
                return False
            self.log(f"点击回复键盘按钮: {btn.text}")
            await self.send_message(
                message.chat.id,
                btn.text,
                message_thread_id=getattr(message, "message_thread_id", None),
            )
            return True

        route_key = self.get_route_key(
            message.chat.id,
            getattr(message, "message_thread_id", None),
        )

        if not action.repeat_until_complete:
            btn = found[1]
            self.log(f"点击按钮: {btn.text}")
            answer = await self.request_callback_answer(
                self.app,
                message.chat.id,
                message.id,
                btn.callback_data,
            )
            if answer is not None:
                return True
            terminal = await self._wait_for_click_completion_state(
                route_key, action, 1.0
            )
            return bool(terminal)

        clicked = False
        start = time.perf_counter()

        while time.perf_counter() - start < action.repeat_timeout:
            latest_found = self._find_latest_callback_button(route_key, action.text)
            if latest_found is None:
                if clicked:
                    self.log(f"按钮「{action.text}」已消失，结束连续点击")
                return clicked

            target_message, btn = latest_found
            self.log(f"连续点击按钮: {btn.text}")
            answer = await self.request_callback_answer(
                self.app,
                target_message.chat.id,
                target_message.id,
                btn.callback_data,
            )
            if answer and self._callback_answer_matches_terminal_state(action, answer):
                return True
            if answer is None:
                return clicked

            clicked = True
            terminal = await self._wait_for_click_completion_state(
                route_key, action, action.repeat_interval
            )
            if terminal is not None:
                return terminal

        self.log(
            f"按钮「{action.text}」连续点击达到超时上限 {action.repeat_timeout} 秒",
            level="WARNING",
        )
        return clicked

    async def _wait_for_click_completion_state(
        self, route_key: RouteKey, action: ClickKeyboardByTextAction, timeout: float
    ) -> Optional[bool]:
        start = time.perf_counter()
        while time.perf_counter() - start < timeout:
            state = self._get_click_completion_state(route_key, action)
            if state is not None:
                return state
            await asyncio.sleep(0.2)
        return None

    def _get_click_completion_state(
        self, route_key: RouteKey, action: ClickKeyboardByTextAction
    ) -> Optional[bool]:
        # 只检查按钮是否还存在，弹窗文本由 _callback_answer_matches_terminal_state 处理。
        # 消息体包含键盘按钮文字，扫描消息体会导致按钮名与默认关键词误匹配。
        latest_found = self._find_latest_callback_button(route_key, action.text)
        if latest_found is None:
            return True
        return None

    def _find_callback_button(
        self, message: Optional[Message], text: str
    ) -> Optional[tuple[Message, InlineKeyboardButton]]:
        if not message:
            return None
        reply_markup = getattr(message, "reply_markup", None)
        if not isinstance(reply_markup, InlineKeyboardMarkup):
            return None
        for btn in (b for row in reply_markup.inline_keyboard for b in row if b.text):
            if text in btn.text and btn.callback_data:
                return message, btn
        return None

    def _find_reply_keyboard_button(
        self, message: Optional[Message], text: str
    ) -> Optional[tuple[Message, KeyboardButton]]:
        """查找普通回复键盘按钮，并由发送同名文本模拟点击。"""
        if not message:
            return None
        reply_markup = getattr(message, "reply_markup", None)
        if not isinstance(reply_markup, ReplyKeyboardMarkup):
            return None
        for btn in (b for row in reply_markup.keyboard for b in row if b.text):
            if text in btn.text:
                return message, btn
        return None

    async def _find_recent_keyboard_message(
        self,
        chat: SignChatV3,
        text: str,
        *,
        limit: int = 20,
    ) -> Optional[Message]:
        """恢复最近消息中的按钮，支持机器人要求重复点击同一菜单。"""
        route_key = self.get_runtime_route_key(chat)
        cached_messages = self.context.chat_messages.get(route_key, {})
        for message in reversed(list(cached_messages.values())):
            if message and (
                self._find_callback_button(message, text)
                or self._find_reply_keyboard_button(message, text)
            ):
                return message

        async def load_history() -> list[Message]:
            return [
                message
                async for message in self.app.get_chat_history(
                    chat.chat_id,
                    limit=limit,
                )
            ]

        try:
            messages = await self._call_telegram_api(
                "messages.GetHistory",
                load_history,
            )
        except Exception as exc:
            self.log(f"读取最近按钮消息失败，继续等待新消息: {exc}", level="WARNING")
            return None

        for message in messages:
            message_date = getattr(message, "date", None)
            if isinstance(message_date, datetime):
                current_time = (
                    datetime.now(message_date.tzinfo)
                    if message_date.tzinfo
                    else datetime.now()
                )
                if (current_time - message_date).total_seconds() > 180:
                    continue
            if (
                chat.message_thread_id is not None
                and getattr(message, "message_thread_id", None)
                != chat.message_thread_id
            ):
                continue
            if not (
                self._find_callback_button(message, text)
                or self._find_reply_keyboard_button(message, text)
            ):
                continue
            self.context.chat_messages[route_key][message.id] = message
            self.log(f"检测到历史消息中的按钮「{text}」，继续处理")
            return message
        return None

    def _find_latest_callback_button(
        self, route_key: RouteKey, text: str
    ) -> Optional[tuple[Message, InlineKeyboardButton]]:
        messages_dict = self.context.chat_messages.get(route_key, {})
        for message in reversed(list(messages_dict.values())):
            found = self._find_callback_button(message, text)
            if found:
                return found
        return None

    def _message_match_text(self, message: Message) -> str:
        parts = []
        for attr in ("text", "caption"):
            value = getattr(message, attr, None)
            if value:
                parts.append(str(value))

        reply_markup = getattr(message, "reply_markup", None)
        if isinstance(reply_markup, InlineKeyboardMarkup):
            for btn in (
                b for row in reply_markup.inline_keyboard for b in row if b.text
            ):
                parts.append(btn.text)

        return "\n".join(parts)

    def _normalize_match_text(self, text: Optional[str]) -> str:
        if not text:
            return ""
        for ch in ("\u200b", "\u200c", "\u200d", "\u2060", "\ufeff", " "):
            text = text.replace(ch, "")
        return "".join(text.split()).lower()

    def _normalized_text_contains_any(
        self, normalized_text: str, keywords: tuple[str, ...] | list[str]
    ) -> bool:
        return any(
            self._normalize_match_text(keyword) in normalized_text
            for keyword in keywords
            if keyword
        )

    def _matches_success_text(
        self, action: ClickKeyboardByTextAction, normalized_text: str
    ) -> bool:
        keywords = [action.success_text] if action.success_text else []
        if not keywords:
            keywords = list(self._DEFAULT_REPEAT_SUCCESS_KEYWORDS)
        return self._normalized_text_contains_any(normalized_text, keywords)

    def _matches_done_text(
        self, action: ClickKeyboardByTextAction, normalized_text: str
    ) -> bool:
        # 作者: le.yang
        # 保留自定义“已完成”关键词，同时追加内置兜底词，避免配置文案与真实弹窗
        # 存在细微差异时触发重复点击。
        keywords = []
        if action.already_done_text:
            keywords.append(action.already_done_text)
        keywords.extend(self._DEFAULT_REPEAT_DONE_KEYWORDS)
        return self._normalized_text_contains_any(normalized_text, keywords)

    def _count_text_choice_placeholders(self, text: str) -> int:
        return sum(text.count(ch) for ch in ("░", "□", "▢", "▁", "_"))

    @staticmethod
    def _normalize_sequence_button_text(text: str) -> str:
        return "".join(text.split()).replace("\ufe0e", "").replace("\ufe0f", "")

    def _extract_ordered_button_sequence(
        self, prompt_text: str, options: list[str]
    ) -> list[str]:
        """从明确标注的目标序列中按出现顺序提取按钮文本。"""
        normalized_prompt = prompt_text.lower()
        # 部分机器人直接使用“按顺序点击”描述验证，不使用“目标序列”字样。
        markers = (
            "目标序列",
            "目标顺序",
            "按顺序点击",
            "target sequence",
            "target order",
            "click in order",
        )
        marker_matches = [
            (normalized_prompt.find(marker), marker)
            for marker in markers
            if marker in normalized_prompt
        ]
        if not marker_matches:
            return []

        marker_index, marker = min(marker_matches, key=lambda item: item[0])
        sequence_text = prompt_text[marker_index + len(marker) :]
        delimiter_indexes = [
            sequence_text.find(delimiter)
            for delimiter in ("：", ":", "\n")
            if delimiter in sequence_text
        ]
        if delimiter_indexes:
            sequence_text = sequence_text[min(delimiter_indexes) + 1 :]
        normalized_sequence = self._normalize_sequence_button_text(sequence_text)
        option_by_token = {
            self._normalize_sequence_button_text(option): option
            for option in options
            if self._normalize_sequence_button_text(option)
        }

        result = []
        cursor = 0
        tokens = sorted(option_by_token, key=len, reverse=True)
        while cursor < len(normalized_sequence):
            token = next(
                (
                    candidate
                    for candidate in tokens
                    if normalized_sequence.startswith(candidate, cursor)
                ),
                None,
            )
            if token is None:
                cursor += 1
                continue
            result.append(option_by_token[token])
            cursor += len(token)
        normalized_direction = self._normalize_match_text(prompt_text)
        right_to_left_markers = (
            "从右往左",
            "自右向左",
            "righttoleft",
            "fromrighttoleft",
        )
        if self._normalized_text_contains_any(
            normalized_direction,
            right_to_left_markers,
        ):
            result.reverse()
        return result

    async def _click_ordered_button_sequence(
        self, message: Message, sequence: list[str]
    ) -> bool:
        """按目标序列连续点击同一验证消息中的内联按钮。"""
        current_message = message
        original_buttons = {
            self._normalize_sequence_button_text(btn.text): btn
            for btn in _get_inline_keyboard_buttons(message)
            if btn.callback_data
        }

        for index, target in enumerate(sequence, start=1):
            current_buttons = {
                self._normalize_sequence_button_text(btn.text): btn
                for btn in _get_inline_keyboard_buttons(current_message)
                if btn.callback_data
            }
            normalized_target = self._normalize_sequence_button_text(target)
            target_btn = current_buttons.get(normalized_target) or original_buttons.get(
                normalized_target
            )
            if not target_btn:
                self.log(f"目标序列中的按钮不存在: {target}", level="WARNING")
                return False

            self.log(f"按目标序列点击按钮 ({index}/{len(sequence)}): {target_btn.text}")
            answer = await self.request_callback_answer(
                self.app,
                current_message.chat.id,
                current_message.id,
                target_btn.callback_data,
            )
            if self._has_terminal_sign_text(getattr(answer, "message", None)):
                return True

            if index == len(sequence):
                continue

            await asyncio.sleep(0.5)
            latest_message = await self._get_latest_text_choice_message(current_message)
            if latest_message is not None:
                if self._has_terminal_sign_text(
                    self._message_match_text(latest_message)
                ):
                    return True
                current_message = latest_message

        return True

    def _has_terminal_sign_text(self, text: Optional[str]) -> bool:
        normalized_text = self._normalize_match_text(text)
        if not normalized_text:
            return False
        return self._normalized_text_contains_any(
            normalized_text,
            self._DEFAULT_REPEAT_SUCCESS_KEYWORDS + self._DEFAULT_REPEAT_DONE_KEYWORDS,
        )

    async def _get_latest_text_choice_message(
        self, message: Message
    ) -> Optional[Message]:
        route_key = self.get_route_key(
            message.chat.id,
            getattr(message, "message_thread_id", None),
        )
        try:
            refreshed = await self._call_telegram_api(
                "messages.GetMessages",
                lambda: self.app.get_messages(message.chat.id, message.id),
            )
        except Exception:
            refreshed = None

        if getattr(refreshed, "id", None) == message.id:
            self.context.chat_messages[route_key][message.id] = refreshed
            return refreshed

        cached = self.context.chat_messages.get(route_key, {}).get(message.id)
        if cached:
            return cached
        return None

    def _get_ordered_text_choice_sequence(self, message: Message) -> list[str]:
        """从消息中提取显式标注的按钮目标序列。"""
        reply_markup = getattr(message, "reply_markup", None)
        if not isinstance(reply_markup, InlineKeyboardMarkup):
            return []
        prompt_text = getattr(message, "text", None) or getattr(
            message, "caption", None
        )
        if not prompt_text:
            return []
        options = [
            btn.text
            for btn in _get_inline_keyboard_buttons(message)
            if btn.text and btn.callback_data
        ]
        return self._extract_ordered_button_sequence(prompt_text, options)

    @staticmethod
    def _is_arithmetic_text_choice_message(message: Message) -> bool:
        """识别带数字回调选项的算术题面。"""
        if not re.search(
            r"(?m)^[ \t]*\d+\s*[+\-−×xX*/÷]\s*\d+\s*=\s*[?？][ \t]*$",
            _get_message_text(message),
        ):
            return False
        buttons = _get_inline_keyboard_buttons(message)
        return len(buttons) >= 2 and all(
            button.callback_data and re.fullmatch(r"[+\-−]?\d+", button.text.strip())
            for button in buttons
        )

    async def _find_recent_choice_message(
        self,
        chat: SignChatV3,
        action: ChooseOptionByImageAction | ChooseOptionByTextAction,
        *,
        limit: int = 20,
    ) -> Optional[Message]:
        """回看最近消息，恢复未收到实时更新的选择题。"""
        route_key = self.get_runtime_route_key(chat)
        cached_messages = self.context.chat_messages.get(route_key, {})
        image_choice = isinstance(action, ChooseOptionByImageAction)
        if image_choice:
            # 实时收到带按钮的图片时，继续走原有处理路径。
            if any(
                message and message.photo and _get_inline_keyboard_buttons(message)
                for message in cached_messages.values()
            ):
                return None
        else:
            for message in reversed(list(cached_messages.values())):
                if message and self._get_ordered_text_choice_sequence(message):
                    return message

        async def load_history() -> list[Message]:
            return [
                message
                async for message in self.app.get_chat_history(
                    chat.chat_id,
                    limit=limit,
                )
            ]

        try:
            messages = await self._call_telegram_api(
                "messages.GetHistory",
                load_history,
            )
        except Exception as exc:
            self.log(f"读取最近消息失败，继续等待新题面: {exc}", level="WARNING")
            return None

        for index, message in enumerate(messages):
            message_date = getattr(message, "date", None)
            if not image_choice:
                message_date = getattr(message, "edit_date", None) or message_date
            age = None
            if isinstance(message_date, datetime):
                current_time = (
                    datetime.now(message_date.tzinfo)
                    if message_date.tzinfo
                    else datetime.now()
                )
                age = (current_time - message_date).total_seconds()
                if age > 180:
                    continue
            if (
                chat.message_thread_id is not None
                and getattr(message, "message_thread_id", None)
                != chat.message_thread_id
            ):
                continue
            if not image_choice and self._get_ordered_text_choice_sequence(message):
                question_kind = "未完成按钮目标序列"
            elif (
                index != 0
                or age is None
                or getattr(message, "outgoing", False)
                or cached_messages.get(message.id, message) is None
            ):
                # 图片、算术和填空只恢复最新且尚未处理的题面。
                continue
            else:
                question_kind = self._get_recent_choice_kind(message, age, image_choice)
                if question_kind is None:
                    continue
            self.context.chat_messages[route_key][message.id] = message
            self.log(f"检测到历史消息中的{question_kind}，继续处理")
            return message
        return None

    def _get_recent_choice_kind(
        self, message: Message, age: float, image_choice: bool
    ) -> Optional[str]:
        buttons = _get_inline_keyboard_buttons(message)
        if sum(bool(button.callback_data) for button in buttons) < 2:
            return None
        if image_choice:
            # 图片题可能在 30 秒后过期，按原消息时间判断。
            return "图片选择题" if age < 30 and message.photo else None
        if age >= 120:
            return None
        if self._is_arithmetic_text_choice_message(message):
            return "算术选择题"
        text = _get_message_text(message)
        if self._count_text_choice_placeholders(text) and any(
            marker in text for marker in ("补全诗句", "补全全诗句", "诗句填空")
        ):
            return "诗句填空题"
        return None

    async def _try_recent_choice(
        self,
        chat: SignChatV3,
        action: ChooseOptionByImageAction | ChooseOptionByTextAction,
    ) -> bool:
        message = await self._find_recent_choice_message(chat, action)
        if message is None:
            return False

        self.context.waiting_message = message
        try:
            if isinstance(action, ChooseOptionByImageAction):
                handled = await self._choose_option_by_image(action, message)
            else:
                handled = await self._choose_option_by_text(action, message)
        finally:
            self.context.waiting_message = None
        if handled:
            route_key = self.get_runtime_route_key(chat)
            self.context.chat_messages[route_key][message.id] = None
        return handled

    def _callback_answer_matches_terminal_state(
        self, action: ClickKeyboardByTextAction, answer
    ) -> bool:
        normalized_text = self._normalize_match_text(getattr(answer, "message", None))
        if not normalized_text:
            return False
        if self._matches_done_text(action, normalized_text):
            self.log(
                f"检测到已签到弹窗，结束连续点击: {getattr(answer, 'message', '')}"
            )
            return True
        if self._matches_success_text(action, normalized_text):
            self.log(
                f"检测到签到成功弹窗，结束连续点击: {getattr(answer, 'message', '')}"
            )
            return True
        return False

    async def _get_webview_url_from_button(
        self, message: Message, button: Any
    ) -> Optional[str]:
        from pyrogram.raw.functions.messages import RequestWebView

        raw_url = None
        web_app = getattr(button, "web_app", None)
        if web_app:
            raw_url = getattr(web_app, "url", None)
        elif getattr(button, "url", None):
            raw_url = button.url
        elif getattr(button, "login_url", None):
            raw_url = button.login_url.url

        if not raw_url:
            return None

        bot_id = None
        if message.from_user and message.from_user.is_bot:
            bot_id = message.from_user.id
        elif getattr(message.chat, "id", None):
            bot_id = message.chat.id

        if bot_id is None:
            self.log("无法识别 WebApp 对应的 Bot", level="WARNING")
            return raw_url

        try:
            chat_peer = await self.app.resolve_peer(message.chat.id)
            bot_peer = await self.app.resolve_peer(bot_id)
            return (
                await self.app.invoke(
                    RequestWebView(
                        peer=chat_peer,
                        bot=bot_peer,
                        platform="ios",
                        url=raw_url,
                    )
                )
            ).url
        except Exception as e:
            self.log(
                f"获取 WebApp 认证链接失败，将回退到原始链接: {e}",
                level="WARNING",
            )
            return raw_url

    async def _run_webapp_page_action(
        self,
        action: OpenWebAppByTextAction,
        webview_url: str,
        route_key: Optional[RouteKey] = None,
        webapp_bot_id: Optional[int] = None,
        webapp_button_text: Optional[str] = None,
    ) -> bool:
        try:
            from playwright.async_api import TimeoutError as PlaywrightTimeoutError
            from playwright.async_api import async_playwright
        except ImportError:
            self.log(
                "缺少 playwright 依赖，无法执行小程序页面自动点击。"
                "请安装 `playwright` 并执行 `playwright install chromium`。",
                level="ERROR",
            )
            return False

        try:
            async with async_playwright() as playwright:
                browser = await playwright.chromium.launch(headless=action.headless)
                page = await browser.new_page()
                try:
                    if action.turnstile_enabled:
                        await page.add_init_script(TURNSTILE_HOOK_SCRIPT)
                    if webapp_bot_id and webapp_button_text:
                        await page.add_init_script(WEBAPP_SEND_DATA_HOOK_SCRIPT)

                    response_future = None
                    if action.response_url_contains:
                        response_future = asyncio.get_running_loop().create_future()

                        async def on_response(resp):
                            if action.response_url_contains not in resp.url:
                                return
                            if response_future.done():
                                return
                            payload: dict[str, Any] | None = None
                            text = None
                            try:
                                payload = await resp.json()
                            except Exception:
                                try:
                                    text = await resp.text()
                                except Exception:
                                    text = None
                            response_future.set_result(
                                {
                                    "status": resp.status,
                                    "url": resp.url,
                                    "json": payload,
                                    "text": text,
                                }
                            )

                        page.on("response", on_response)

                    self.log("正在打开 WebApp 页面...")
                    await page.goto(
                        webview_url,
                        wait_until="domcontentloaded",
                        timeout=action.page_load_timeout * 1000,
                    )

                    if action.ready_text:
                        self.log(f"等待 WebApp 就绪文本: {action.ready_text}")
                        await page.get_by_text(
                            action.ready_text, exact=False
                        ).first.wait_for(
                            state="visible",
                            timeout=action.ready_timeout * 1000,
                        )
                        self.log(f"检测到 WebApp 就绪文本: {action.ready_text}")

                    if not await self._maybe_solve_webapp_captcha(action, page):
                        return False

                    if action.page_button_text:
                        click_attempts = 2 if action.turnstile_retry_after_solve else 1
                        for _click_attempt in range(click_attempts):
                            button = page.get_by_role(
                                "button", name=action.page_button_text, exact=False
                            ).first
                            try:
                                await button.wait_for(
                                    state="visible",
                                    timeout=action.button_timeout * 1000,
                                )
                            except PlaywrightTimeoutError:
                                button = page.get_by_text(
                                    action.page_button_text, exact=False
                                ).first
                                await button.wait_for(
                                    state="visible",
                                    timeout=action.button_timeout * 1000,
                                )

                            await button.click(timeout=action.button_timeout * 1000)
                            self.log(
                                f"已在 WebApp 中点击按钮: {action.page_button_text}"
                            )

                            turnstile_result = (
                                await self._handle_turnstile_after_button_click(
                                    action, page
                                )
                            )
                            if turnstile_result == "retry":
                                self.log(
                                    "Cloudflare Turnstile 已处理，准备重新点击业务按钮。"
                                )
                                continue
                            if turnstile_result == "blocked":
                                return False
                            break
                    elif action.turnstile_enabled:
                        return_bot = parse.parse_qs(
                            parse.urlsplit(webview_url).query
                        ).get("return_bot")
                        if return_bot and webapp_bot_id and webapp_button_text:
                            if not await self._verify_webapp_return(action, page):
                                return False
                            if not await self._complete_webapp_return(
                                page, webapp_bot_id, action.response_timeout
                            ):
                                return False
                        else:
                            turnstile_result = (
                                await self._handle_turnstile_after_button_click(
                                    action, page
                                )
                            )
                            if turnstile_result == "blocked":
                                return False
                            if not await self._is_turnstile_visible(page):
                                if not await self._has_turnstile_token(page):
                                    self.log(
                                        "WebApp 未找到 Turnstile 控件，无法完成自动验证。",
                                        level="WARNING",
                                    )
                                    return False
                            self.log("WebApp 无页面按钮，等待 Turnstile 自动回传。")
                            if not await self._wait_for_turnstile_passed(
                                page, action.turnstile_timeout
                            ):
                                self.log(
                                    "Turnstile 未在限定时间内通过。", level="WARNING"
                                )
                                return False
                            if webapp_bot_id and webapp_button_text:
                                forwarded = await self._forward_webapp_data(
                                    page, webapp_bot_id, webapp_button_text
                                )
                                if not forwarded:
                                    return False

                    if response_future is not None:
                        self.log(
                            f"等待 WebApp 接口响应: {action.response_url_contains}"
                        )
                        response_result = await asyncio.wait_for(
                            response_future,
                            timeout=action.response_timeout,
                        )
                        self.log(
                            f"检测到 WebApp 接口响应: {response_result['status']} "
                            f"{response_result['url']}"
                        )
                        payload = response_result.get("json")
                        if isinstance(payload, dict):
                            success_value = payload.get(action.response_success_key)
                            if success_value != action.response_success_value:
                                message = None
                                if action.response_message_key:
                                    message = payload.get(action.response_message_key)
                                self.log(
                                    f"WebApp 接口返回失败: {message or payload}",
                                    level="WARNING",
                                )
                                return False
                            self.log(
                                f"WebApp 接口返回成功: {payload.get(action.response_success_key)}"
                            )
                            if await self._wait_for_webapp_telegram_success(
                                route_key, action
                            ):
                                return True
                            return not bool(action.telegram_success_text)
                        self.log(
                            "WebApp 接口响应不是JSON，无法判定成功: "
                            f"{response_result.get('text') or response_result}",
                            level="WARNING",
                        )
                        return False

                    if action.success_text:
                        await page.get_by_text(
                            action.success_text, exact=False
                        ).first.wait_for(
                            state="visible",
                            timeout=action.success_timeout * 1000,
                        )
                        self.log(f"检测到 WebApp 成功提示文本: {action.success_text}")
                    if await self._wait_for_webapp_telegram_success(route_key, action):
                        return True
                    if action.telegram_success_text:
                        self.log(
                            f"等待 Telegram 成功消息超时: {action.telegram_success_text}",
                            level="WARNING",
                        )
                        return False
                    return True
                finally:
                    await browser.close()
        except Exception as e:
            self.log(f"WebApp 页面操作失败: {e}", level="ERROR")
            return False

    async def _verify_webapp_return(
        self, action: OpenWebAppByTextAction, page: Any
    ) -> bool:
        """以返回按钮判定业务验证成功，失败时刷新页面并获取新的验证码。"""
        for attempt in range(3):
            if attempt:
                self.log(f"重新加载 WebApp 验证页面，第 {attempt + 1}/3 次尝试。")
                response = await page.reload(
                    wait_until="domcontentloaded",
                    timeout=action.page_load_timeout * 1000,
                )
                if response is not None and response.status >= 400:
                    self.log(
                        f"验证页面返回 HTTP {response.status}，请重新发起签到。",
                        level="WARNING",
                    )
                    return False

            result = await self._handle_turnstile_after_button_click(action, page)
            if result == "blocked":
                continue
            try:
                # 页面可能在等待解题期间进入 failed 状态；有 token 不代表已提交。
                state_handle = await page.wait_for_function(
                    """() => {
                        const visible = (el) => el && !el.hidden &&
                            el.getBoundingClientRect().width > 0 &&
                            el.getBoundingClientRect().height > 0 &&
                            getComputedStyle(el).visibility !== 'hidden';
                        const button = document.querySelector('#return-bot');
                        if (visible(button) &&
                            button.getAttribute('href')) {
                            return 'ready';
                        }
                        const status = document.querySelector('#status');
                        const retry = document.querySelector('#retry');
                        if (status?.classList.contains('error') ||
                            visible(retry)) {
                            return 'error';
                        }
                        return false;
                    }""",
                    # 页面自身的验证请求允许等待 20 秒，不能在 15 秒提前关闭。
                    timeout=max(action.response_timeout, 25) * 1000,
                )
                try:
                    state = await state_handle.json_value()
                finally:
                    await state_handle.dispose()
            except Exception as exc:
                if (
                    not isinstance(exc, TimeoutError)
                    and type(exc).__name__ != "TimeoutError"
                ):
                    raise
                state = "timeout"
            if state == "ready":
                self.log("WebApp 服务端验证完成，已出现返回机器人按钮。")
                return True
            # 仅记录固定状态，避免页面提示夹带一次性凭据或验证链接。
            reason = "页面报告验证错误" if state == "error" else "等待验证结果超时"
            self.log(
                f"WebApp 第 {attempt + 1}/3 次验证失败：{reason}。", level="WARNING"
            )
        self.log("WebApp 验证连续失败 3 次，停止本次操作。", level="ERROR")
        return False

    async def _complete_webapp_return(
        self, page: Any, bot_id: int, timeout: float = 15.0
    ) -> bool:
        """读取验证成功后的返回链接，通过 Telegram 接口完成验证。"""
        from pyrogram.raw.functions.messages import StartBot
        from pyrogram.raw.types import InputUser

        try:
            button = page.locator("#return-bot")
            await button.wait_for(state="visible", timeout=timeout * 1000)
            return_url = await button.get_attribute("href")
            parts = parse.urlsplit(return_url or "")
            query = parse.parse_qs(parts.query)
            if parts.scheme == "https" and parts.netloc == "t.me":
                username = parts.path.strip("/")
            elif parts.scheme == "tg" and parts.netloc == "resolve":
                username = (query.get("domain") or [""])[0]
            else:
                self.log("验证返回链接不是受支持的 Telegram 链接。", level="ERROR")
                return False
            start_param = (query.get("start") or [""])[0]
            if not username or "/" in username or not start_param:
                self.log("验证返回链接缺少机器人或 start 参数。", level="ERROR")
                return False
            # 限定为当前机器人，避免网页将验证结果发送给其他账号。
            peer = await self._call_telegram_api(
                "contacts.ResolveUsername", lambda: self.app.resolve_peer(username)
            )
            if getattr(peer, "user_id", None) != bot_id:
                self.log("验证返回链接的机器人与当前任务不一致。", level="ERROR")
                return False
            await self._call_telegram_api(
                "messages.StartBot",
                lambda: self.app.invoke(
                    StartBot(
                        bot=InputUser(
                            user_id=peer.user_id, access_hash=peer.access_hash
                        ),
                        peer=peer,
                        random_id=random.randrange(1, 2**63),
                        start_param=start_param,
                    )
                ),
            )
            self.log("已通过 Telegram 返回链接完成验证，等待机器人签到结果。")
            return True
        except Exception as exc:
            # 异常可能含有一次性凭据，不将链接及请求参数写入日志。
            self.log(f"完成 WebApp 返回验证失败: {type(exc).__name__}", level="ERROR")
            return False

    async def _forward_webapp_data(
        self,
        page: Any,
        bot_id: int,
        button_text: str,
        timeout: float = 15.0,
    ) -> bool:
        """将独立浏览器捕获的 WebApp sendData 通过 Telegram 原生接口回传。"""
        from pyrogram.raw.functions.messages import SendWebViewData
        from pyrogram.raw.types import InputPeerUser, InputUser

        start = time.perf_counter()
        while time.perf_counter() - start < timeout:
            try:
                data = await page.evaluate(
                    """() => {
                        const values = window.__tgSignerWebAppData || [];
                        return values.length ? values[0] : null;
                    }"""
                )
            except Exception as exc:
                self.log(f"读取 WebApp sendData 失败: {exc}", level="WARNING")
                return False
            if data:
                try:
                    bot_peer = await self.app.resolve_peer(bot_id)
                    if isinstance(bot_peer, InputPeerUser):
                        bot_peer = InputUser(
                            user_id=bot_peer.user_id,
                            access_hash=bot_peer.access_hash,
                        )
                    await self.app.invoke(
                        SendWebViewData(
                            bot=bot_peer,
                            random_id=random.randrange(1, 2**63),
                            button_text=button_text,
                            data=str(data),
                        )
                    )
                    self.log("已将 WebApp sendData 回传 Telegram")
                    return True
                except Exception as exc:
                    self.log(f"回传 WebApp sendData 失败: {exc}", level="ERROR")
                    return False
            await asyncio.sleep(0.2)
        self.log("等待 WebApp sendData 超时", level="WARNING")
        return False

    async def _wait_for_webapp_telegram_success(
        self, route_key: Optional[RouteKey], action: OpenWebAppByTextAction
    ) -> bool:
        if not route_key or not action.telegram_success_text:
            return False

        self.log(f"等待 Telegram 成功消息: {action.telegram_success_text}")
        start = time.perf_counter()
        target = self._normalize_match_text(action.telegram_success_text)
        while time.perf_counter() - start < action.telegram_success_timeout:
            messages_dict = self.context.chat_messages.get(route_key, {})
            for message in reversed(list(messages_dict.values())):
                if not message:
                    continue
                text = self._normalize_match_text(self._message_match_text(message))
                if target in text:
                    self.log(
                        f"检测到 Telegram 成功消息: {action.telegram_success_text}"
                    )
                    return True
            await asyncio.sleep(0.3)
        return False

    def _get_twocaptcha_api_key(self, action: OpenWebAppByTextAction) -> Optional[str]:
        return (
            action.two_captcha_api_key
            or os.environ.get("TWOCAPTCHA_API_KEY")
            or os.environ.get("TWO_CAPTCHA_API_KEY")
        )

    async def _solve_twocaptcha_image(
        self,
        api_key: str,
        image_bytes: bytes,
        timeout_seconds: int,
        poll_interval_seconds: int,
    ) -> str:
        encoded_image = base64.b64encode(image_bytes).decode("ascii")
        async with httpx.AsyncClient(timeout=30.0) as client:
            submit_resp = await client.post(
                "https://2captcha.com/in.php",
                data={
                    "key": api_key,
                    "method": "base64",
                    "body": encoded_image,
                    "json": 1,
                },
            )
            submit_resp.raise_for_status()
            submit_payload = submit_resp.json()
            if submit_payload.get("status") != 1:
                raise ValueError(
                    f"2captcha 提交失败: {submit_payload.get('request') or submit_payload}"
                )

            captcha_id = str(submit_payload["request"])
            deadline = time.monotonic() + timeout_seconds
            while time.monotonic() < deadline:
                await asyncio.sleep(max(poll_interval_seconds, 1))
                result_resp = await client.get(
                    "https://2captcha.com/res.php",
                    params={
                        "key": api_key,
                        "action": "get",
                        "id": captcha_id,
                        "json": 1,
                    },
                )
                result_resp.raise_for_status()
                result_payload = result_resp.json()
                if result_payload.get("status") == 1:
                    result = str(result_payload["request"]).strip()
                    if not result:
                        raise ValueError("2captcha 返回了空验证码结果")
                    return result

                if result_payload.get("request") == "CAPCHA_NOT_READY":
                    continue

                raise ValueError(
                    f"2captcha 识别失败: {result_payload.get('request') or result_payload}"
                )

        raise TimeoutError(f"2captcha 在 {timeout_seconds} 秒内未返回识别结果")

    async def _solve_twocaptcha_turnstile(
        self,
        api_key: str,
        website_url: str,
        website_key: str,
        action: Optional[str],
        c_data: Optional[str],
        chl_page_data: Optional[str],
        timeout_seconds: int,
        poll_interval_seconds: int,
    ) -> dict[str, Any]:
        task: dict[str, Any] = {
            "type": "TurnstileTaskProxyless",
            "websiteURL": website_url,
            "websiteKey": website_key,
        }
        if action:
            task["action"] = action
        if c_data:
            task["data"] = c_data
        if chl_page_data:
            task["pagedata"] = chl_page_data

        async with httpx.AsyncClient(timeout=30.0) as client:
            create_resp = await client.post(
                "https://api.2captcha.com/createTask",
                json={
                    "clientKey": api_key,
                    "task": task,
                },
            )
            create_resp.raise_for_status()
            create_payload = create_resp.json()
            if create_payload.get("errorId") != 0:
                raise ValueError(
                    "2captcha Turnstile 提交失败: "
                    f"{create_payload.get('errorDescription') or create_payload}"
                )

            task_id = create_payload["taskId"]
            deadline = time.monotonic() + timeout_seconds
            while time.monotonic() < deadline:
                await asyncio.sleep(max(poll_interval_seconds, 1))
                result_resp = await client.post(
                    "https://api.2captcha.com/getTaskResult",
                    json={
                        "clientKey": api_key,
                        "taskId": task_id,
                    },
                )
                result_resp.raise_for_status()
                result_payload = result_resp.json()
                if result_payload.get("errorId") != 0:
                    raise ValueError(
                        "2captcha Turnstile 识别失败: "
                        f"{result_payload.get('errorDescription') or result_payload}"
                    )
                if result_payload.get("status") == "processing":
                    continue
                if result_payload.get("status") == "ready":
                    solution = result_payload.get("solution") or {}
                    token = solution.get("token")
                    if not token:
                        raise ValueError("2captcha Turnstile 返回结果缺少 token")
                    return solution

        raise TimeoutError(f"2captcha 在 {timeout_seconds} 秒内未返回 Turnstile 结果")

    async def _get_turnstile_params(self, page: Any) -> Optional[dict[str, Any]]:
        params = await page.evaluate(
            """() => {
                const state = window.__tgSignerTurnstile || {};
                const renders = Array.isArray(state.renders) ? state.renders : [];
                const last = renders.length ? renders[renders.length - 1] : null;
                const widget = document.querySelector('.cf-turnstile');
                const responseInput = document.querySelector(
                  'input[name="cf-turnstile-response"], textarea[name="cf-turnstile-response"]'
                );
                return {
                  sitekey: last?.sitekey || widget?.dataset?.sitekey || null,
                  action: last?.action || widget?.dataset?.action || null,
                  data: last?.data || widget?.dataset?.cData
                    || widget?.dataset?.cdata
                    || widget?.getAttribute('data-cdata') || null,
                  pagedata: last?.pagedata || widget?.dataset?.chlPageData
                    || widget?.dataset?.pagedata
                    || widget?.getAttribute('data-chl-page-data') || null,
                  hasResponseInput: Boolean(responseInput),
                  token: state.lastToken || responseInput?.value || null,
                };
            }"""
        )
        if not params:
            return None
        if not params.get("sitekey") and not params.get("hasResponseInput"):
            return None
        return params

    async def _has_turnstile_token(self, page: Any) -> bool:
        return bool(
            await page.evaluate(
                """() => {
                    const state = window.__tgSignerTurnstile || {};
                    const token = state.lastToken
                      || document.querySelector(
                        'input[name="cf-turnstile-response"], textarea[name="cf-turnstile-response"]'
                      )?.value;
                    return Boolean(token);
                }"""
            )
        )

    async def _is_turnstile_visible(self, page: Any) -> bool:
        try:
            return bool(
                await page.evaluate(
                    """() => {
                        const iframe = document.querySelector(
                          'iframe[src*="challenges.cloudflare.com"]'
                        );
                        if (iframe) {
                          return true;
                        }
                        const widget = document.querySelector('.cf-turnstile');
                        if (!widget) {
                          return false;
                        }
                        const style = window.getComputedStyle(widget);
                        return style.display !== 'none' && style.visibility !== 'hidden';
                    }"""
                )
            )
        except Exception:
            return False

    async def _click_turnstile_checkbox(self, page: Any, timeout_seconds: int) -> bool:
        try:
            widget = page.locator(".cf-turnstile").first
            await widget.wait_for(state="visible", timeout=timeout_seconds * 1000)
            box = await widget.bounding_box()
            if box:
                click_x = box["x"] + min(max(box["width"] * 0.12, 18), 35)
                click_y = box["y"] + box["height"] / 2
                await page.mouse.click(click_x, click_y)
                self.log("已尝试点击 Turnstile 容器中的复选框区域。")
                return True
        except Exception:
            pass

        iframe_locator = page.frame_locator(
            'iframe[src*="challenges.cloudflare.com"]'
        ).first
        for selector in (
            'input[type="checkbox"]',
            '[role="checkbox"]',
            "label.ctp-checkbox-label",
            ".ctp-checkbox-label",
        ):
            try:
                checkbox = iframe_locator.locator(selector).first
                await checkbox.wait_for(state="visible", timeout=timeout_seconds * 1000)
                await checkbox.click(timeout=timeout_seconds * 1000)
                self.log(f"已尝试点击 Turnstile 复选框: {selector}")
                return True
            except Exception:
                continue

        try:
            iframe = page.locator('iframe[src*="challenges.cloudflare.com"]').first
            box = await iframe.bounding_box(timeout=timeout_seconds * 1000)
            if box:
                click_x = box["x"] + min(max(box["width"] * 0.12, 18), 35)
                click_y = box["y"] + box["height"] / 2
                await page.mouse.click(click_x, click_y)
                self.log("已尝试按 Turnstile iframe 坐标点击复选框区域。")
                return True
        except Exception:
            pass

        return False

    async def _apply_turnstile_token(self, page: Any, token: str) -> bool:
        return bool(
            await page.evaluate(
                """(turnstileToken) => {
                    const state = window.__tgSignerTurnstile || {};
                    state.lastToken = turnstileToken;
                    let applied = false;
                    for (const el of document.querySelectorAll(
                      'input[name="cf-turnstile-response"], textarea[name="cf-turnstile-response"], '
                      + 'input[name="g-recaptcha-response"], textarea[name="g-recaptcha-response"]'
                    )) {
                      el.value = turnstileToken;
                      el.textContent = turnstileToken;
                      el.dispatchEvent(new Event('input', { bubbles: true }));
                      el.dispatchEvent(new Event('change', { bubbles: true }));
                      applied = true;
                    }
                    if (typeof state.callback === 'function') {
                      state.callback(turnstileToken);
                      applied = true;
                    }
                    const callbacks = [
                      window.onTurnstileSuccess,
                      window.onTurnstileSuccessCallback,
                    ];
                    for (const callback of callbacks) {
                      if (
                        typeof callback !== 'function' ||
                        callback === state.callback
                      ) {
                        continue;
                      }
                      try {
                        callback(turnstileToken);
                        applied = true;
                      } catch (error) {
                        console.debug("tg-signer Turnstile callback failed", error);
                      }
                    }
                    return applied;
                }""",
                token,
            )
        )

    async def _wait_for_turnstile_passed(self, page: Any, timeout_seconds: int) -> bool:
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            if await self._has_turnstile_token(page):
                return True
            if not await self._is_turnstile_visible(page):
                return True
            await asyncio.sleep(0.5)
        return False

    async def _solve_turnstile_with_2captcha(
        self, action: OpenWebAppByTextAction, page: Any
    ) -> bool:
        api_key = self._get_twocaptcha_api_key(action)
        if not api_key:
            self.log(
                "未配置 2captcha API Key，无法处理 Turnstile。",
                level="ERROR",
            )
            return False

        params = await self._get_turnstile_params(page)
        if not params or not params.get("sitekey"):
            self.log(
                "未能提取 Turnstile 的 sitekey，无法调用 2captcha。",
                level="WARNING",
            )
            return False

        self.log("检测到 Cloudflare Turnstile，开始调用 2captcha。")
        solution = await self._solve_twocaptcha_turnstile(
            api_key=api_key,
            website_url=page.url,
            website_key=params["sitekey"],
            action=params.get("action"),
            c_data=params.get("data"),
            chl_page_data=params.get("pagedata"),
            timeout_seconds=action.turnstile_timeout,
            poll_interval_seconds=action.captcha_poll_interval,
        )
        applied = await self._apply_turnstile_token(page, solution["token"])
        if not applied:
            self.log(
                "2captcha 已返回 Turnstile token，但页面未找到回填入口。",
                level="WARNING",
            )
            return False
        self.log("2captcha Turnstile token 已注入页面。")
        return await self._wait_for_turnstile_passed(page, action.turnstile_timeout)

    async def _handle_turnstile_after_button_click(
        self, action: OpenWebAppByTextAction, page: Any
    ) -> str:
        if not action.turnstile_enabled:
            return "done"

        await page.wait_for_timeout(1500)
        if not await self._is_turnstile_visible(page):
            return "done"

        self.log("检测到 Cloudflare Turnstile 验证。")

        if action.turnstile_auto_click:
            auto_clicked = await self._click_turnstile_checkbox(
                page, timeout_seconds=min(action.turnstile_timeout, 15)
            )
            if auto_clicked:
                if await self._wait_for_turnstile_passed(
                    page, action.turnstile_timeout
                ):
                    self.log("Cloudflare Turnstile 已自动通过。")
                    return "retry" if action.turnstile_retry_after_solve else "done"
                self.log(
                    "Turnstile 复选框已点击，但仍未通过验证。",
                    level="WARNING",
                )

        if action.turnstile_use_2captcha:
            solved = await self._solve_turnstile_with_2captcha(action, page)
            if solved:
                self.log("2captcha 已完成 Turnstile token 注入，继续确认业务验证结果。")
                return "retry" if action.turnstile_retry_after_solve else "done"

        self.log(
            "Cloudflare Turnstile 尚未通过，当前流程无法继续。",
            level="WARNING",
        )
        return "blocked"

    async def _playwright_fetch_json(
        self,
        page: Any,
        method: str,
        url: str,
        headers: Optional[dict[str, str]] = None,
        payload: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """在浏览器上下文中执行 fetch，复用 Cloudflare 放行后的 cookie 与指纹。"""
        return await page.evaluate(
            """async ({ method, url, headers, payload }) => {
                const options = {
                    method,
                    headers: headers || {},
                    credentials: "include",
                };
                if (payload !== undefined && payload !== null) {
                    options.body = JSON.stringify(payload);
                }
                const response = await fetch(url, options);
                const text = await response.text();
                let json = null;
                try {
                    json = JSON.parse(text);
                } catch (error) {
                    json = null;
                }
                return {
                    status: response.status,
                    url: response.url,
                    text,
                    json,
                };
            }""",
            {
                "method": method,
                "url": url,
                "headers": headers or {},
                "payload": payload,
            },
        )

    def _build_playwright_telegram_init_script(
        self, *, init_data: str, telegram_id: int
    ) -> str:
        """为普通浏览器页注入最小 Telegram WebApp 运行时。"""
        init_data_json = json.dumps(init_data, ensure_ascii=False)
        telegram_id_json = json.dumps(telegram_id)
        return f"""
(() => {{
  const initData = {init_data_json};
  const telegramId = {telegram_id_json};
  const noop = () => {{}};
  const parseInitDataUnsafe = () => ({{
    user: {{ id: telegramId }},
    query_id: null,
  }});

  const webApp = {{
    initData,
    initDataUnsafe: parseInitDataUnsafe(),
    version: "7.7",
    platform: "ios",
    colorScheme: "light",
    themeParams: {{}},
    isExpanded: true,
    viewportHeight: window.innerHeight,
    viewportStableHeight: window.innerHeight,
    ready: noop,
    expand: noop,
    close: noop,
    sendData: noop,
    enableClosingConfirmation: noop,
    disableClosingConfirmation: noop,
    setHeaderColor: noop,
    setBackgroundColor: noop,
    onEvent: noop,
    offEvent: noop,
  }};

  const telegram = window.Telegram || {{}};
  telegram.WebApp = Object.assign(webApp, telegram.WebApp || {{}});
  window.Telegram = telegram;
}})();
"""

    async def _has_context_cookie(self, page: Any, cookie_name: str, url: str) -> bool:
        cookies = await page.context.cookies(url)
        return any(cookie.get("name") == cookie_name for cookie in cookies)

    async def _ensure_playwright_turnstile_ready(
        self, page: Any, api_key: Optional[str], timeout_seconds: int
    ) -> bool:
        """处理 Playwright 回退流程中的页面级 Turnstile。"""
        if not await self._is_turnstile_visible(page):
            return True

        self.log("Playwright 回退流程检测到 Cloudflare Turnstile。")
        auto_clicked = await self._click_turnstile_checkbox(
            page, timeout_seconds=min(timeout_seconds, 15)
        )
        if auto_clicked and await self._wait_for_turnstile_passed(
            page, timeout_seconds
        ):
            self.log("Playwright 已自动通过 Turnstile。")
            return True

        if not api_key:
            self.log(
                "Playwright 回退流程缺少 2captcha API Key，无法继续处理 Turnstile。",
                level="ERROR",
            )
            return False

        compat_action = type(
            "PlaywrightTurnstileAction",
            (),
            {
                "two_captcha_api_key": api_key,
                "captcha_poll_interval": 5,
                "turnstile_timeout": timeout_seconds,
            },
        )()
        solved = await self._solve_turnstile_with_2captcha(compat_action, page)
        if solved:
            self.log("Playwright 已通过 2captcha 处理 Turnstile。")
            return True
        self.log("Playwright 回退流程未能通过 Turnstile。", level="ERROR")
        return False

    async def _warmup_playwright_cloudflare(
        self,
        *,
        browser: Any,
        page: Any,
        api_base: str,
        api_key: Optional[str],
        timeout_seconds: int,
    ) -> bool:
        """预热同源上下文，尽量先拿到 Cloudflare clearance cookie。"""
        try:
            await page.wait_for_load_state("networkidle", timeout=5000)
        except Exception:
            pass

        if await self._has_context_cookie(page, "cf_clearance", api_base):
            self.log("检测到 Cloudflare clearance cookie。")
            return True

        warmup_page = await browser.new_page()
        try:
            self.log("Playwright 正在预热站点首页，以获取 Cloudflare 放行态。")
            await warmup_page.add_init_script(TURNSTILE_HOOK_SCRIPT)
            await warmup_page.goto(
                f"{api_base}/",
                wait_until="domcontentloaded",
                timeout=timeout_seconds * 1000,
            )
            try:
                await warmup_page.wait_for_load_state("networkidle", timeout=5000)
            except Exception:
                pass

            if await self._is_turnstile_visible(warmup_page):
                if not await self._ensure_playwright_turnstile_ready(
                    warmup_page, api_key, timeout_seconds
                ):
                    return False

            deadline = time.monotonic() + min(timeout_seconds, 15)
            while time.monotonic() < deadline:
                if await self._has_context_cookie(
                    warmup_page, "cf_clearance", api_base
                ):
                    self.log("Playwright 预热后已拿到 Cloudflare clearance cookie。")
                    return True
                await asyncio.sleep(1)

            self.log("Playwright 预热后仍未检测到 clearance cookie，将继续尝试。")
            return True
        finally:
            await warmup_page.close()

    async def _launch_playwright_chromium(
        self,
        playwright: Any,
        *,
        headless: bool,
    ) -> Any:
        """优先使用真实 Chromium 的 new headless，降低被 Cloudflare 识别的概率。"""
        channel = os.environ.get("TG_SIGNER_PLAYWRIGHT_CHANNEL", "chromium").strip()
        launch_kwargs: dict[str, Any] = {
            "headless": headless,
        }
        if channel:
            launch_kwargs["channel"] = channel
        try:
            return await playwright.chromium.launch(**launch_kwargs)
        except Exception as exc:
            if not channel:
                raise
            self.log(
                f"Playwright 浏览器 channel={channel!r} 启动失败，"
                f"回退到默认 Chromium 启动方式: {exc}",
                level="WARNING",
            )
            return await playwright.chromium.launch(headless=headless)

    async def _webapp_api_checkin_via_playwright(
        self,
        *,
        action: "WebAppApiCheckinAction",
        browser_url: str,
        api_base: str,
        init_data: str,
        telegram_id: int,
        headers: dict[str, str],
    ) -> bool:
        """当 HTTP 客户端被 Cloudflare 拦截时，回退到真实浏览器上下文。"""
        try:
            from playwright.async_api import async_playwright
        except ImportError:
            self.log(
                "缺少 playwright 依赖，无法执行 WebApp API 的浏览器回退。"
                "请安装 `playwright` 并执行 `playwright install chromium`。",
                level="ERROR",
            )
            return False

        def _nested(data: dict[str, Any], path: str) -> Any:
            current: Any = data
            for key in path.split("."):
                if not isinstance(current, dict):
                    return None
                current = current.get(key)
            return current

        api_key = (
            action.two_captcha_api_key
            or os.environ.get("TWOCAPTCHA_API_KEY")
            or os.environ.get("TWO_CAPTCHA_API_KEY")
            or ""
        )
        timeout_seconds = max(action.turnstile_single_timeout, 30)

        try:
            async with async_playwright() as playwright:
                browser = await self._launch_playwright_chromium(
                    playwright,
                    headless=True,
                )
                page = await browser.new_page()
                try:
                    loop = asyncio.get_running_loop()
                    auth_future = loop.create_future()

                    async def on_response(resp):
                        if action.auth_endpoint not in resp.url:
                            return
                        if auth_future.done():
                            return
                        payload = None
                        text = None
                        try:
                            payload = await resp.json()
                        except Exception:
                            try:
                                text = await resp.text()
                            except Exception:
                                text = None
                        auth_future.set_result(
                            {
                                "status": resp.status,
                                "url": resp.url,
                                "json": payload,
                                "text": text,
                            }
                        )

                    await page.add_init_script(TURNSTILE_HOOK_SCRIPT)
                    await page.add_init_script(
                        self._build_playwright_telegram_init_script(
                            init_data=init_data,
                            telegram_id=telegram_id,
                        )
                    )
                    page.on("response", on_response)
                    self.log("HTTP 方案被 Cloudflare 拦截，切换到 Playwright 回退。")
                    await page.goto(
                        browser_url,
                        wait_until="domcontentloaded",
                        timeout=timeout_seconds * 1000,
                    )
                    if not await self._ensure_playwright_turnstile_ready(
                        page, api_key or None, timeout_seconds
                    ):
                        return False
                    if not await self._warmup_playwright_cloudflare(
                        browser=browser,
                        page=page,
                        api_base=api_base,
                        api_key=api_key or None,
                        timeout_seconds=timeout_seconds,
                    ):
                        return False

                    try:
                        auth_result = await asyncio.wait_for(auth_future, timeout=15)
                    except TimeoutError:
                        self.log(
                            "Playwright 未在页面初始化阶段捕获到 Auth 接口响应，"
                            "改为在浏览器上下文主动补发 Auth 请求。",
                            level="WARNING",
                        )
                        auth_result = await self._playwright_fetch_json(
                            page,
                            "POST",
                            f"{api_base}{action.auth_endpoint}",
                            headers=headers,
                            payload={
                                action.auth_telegram_id_field: telegram_id,
                                action.auth_init_data_field: init_data,
                            },
                        )
                    auth_payload = auth_result.get("json")
                    if not isinstance(auth_payload, dict):
                        body = (auth_result.get("text") or "").strip()
                        if len(body) > 500:
                            body = f"{body[:500]}..."
                        self.log(
                            "Playwright Auth 接口仍返回非 JSON 响应: "
                            f"HTTP {auth_result.get('status')}, body={body or '<empty>'}",
                            level="ERROR",
                        )
                        return False

                    jwt_token = _nested(auth_payload, action.auth_token_path)
                    if not jwt_token or not auth_payload.get("success"):
                        self.log(
                            f"Playwright Auth 失败: HTTP {auth_result.get('status')} {auth_payload}",
                            level="ERROR",
                        )
                        return False
                    self.log("Playwright Auth 成功，JWT 已获取")

                    auth_headers = {
                        **headers,
                        "Authorization": f"Bearer {jwt_token}",
                    }

                    if action.status_endpoint:
                        status_result = await self._playwright_fetch_json(
                            page,
                            "GET",
                            f"{api_base}{action.status_endpoint}",
                            headers=auth_headers,
                        )
                        status_payload = status_result.get("json")
                        if not isinstance(status_payload, dict):
                            self.log(
                                "Playwright 签到状态接口返回非 JSON，无法判定签到状态。",
                                level="ERROR",
                            )
                            return False
                        if _nested(status_payload, action.status_already_checked_path):
                            self.log("今日已签到，跳过")
                            await self._send_bark_notification(
                                action, "签到通知", "今日已签到，跳过"
                            )
                            return True

                    sitekey = action.turnstile_sitekey
                    if not sitekey:
                        verification_result = await self._playwright_fetch_json(
                            page,
                            "GET",
                            f"{api_base}{action.verification_config_endpoint}",
                            headers=auth_headers,
                        )
                        verification_payload = verification_result.get("json")
                        if isinstance(verification_payload, dict):
                            ci_vc = verification_payload.get("checkin") or {}
                            sitekey = ci_vc.get("siteKey") or ci_vc.get("sitekey")

                    body: dict[str, Any] = {}
                    if sitekey:
                        if not api_key:
                            self.log(
                                "Playwright 回退流程缺少 2captcha API Key，无法继续处理签到。",
                                level="ERROR",
                            )
                            return False
                        self.log("Playwright 正在为签到接口准备 Turnstile token。")
                        solution = await self._solve_twocaptcha_turnstile(
                            api_key=api_key,
                            website_url=page.url,
                            website_key=sitekey,
                            action=None,
                            c_data=None,
                            chl_page_data=None,
                            timeout_seconds=action.turnstile_single_timeout,
                            poll_interval_seconds=action.turnstile_poll_interval,
                        )
                        body[action.checkin_token_field] = solution["token"]

                    checkin_result = await self._playwright_fetch_json(
                        page,
                        "POST",
                        f"{api_base}{action.checkin_endpoint}",
                        headers=auth_headers,
                        payload=body,
                    )
                    checkin_payload = checkin_result.get("json")
                    if not isinstance(checkin_payload, dict):
                        self.log(
                            "Playwright 签到接口返回非 JSON，无法判定签到结果。",
                            level="ERROR",
                        )
                        return False

                    ok = checkin_payload.get(action.success_key) == action.success_value
                    msg = (
                        checkin_payload.get(action.message_key, "")
                        if action.message_key
                        else ""
                    )
                    amt = (
                        checkin_payload.get(action.amount_key, "")
                        if action.amount_key
                        else ""
                    )
                    unit = (
                        checkin_payload.get(action.currency_unit_key, "")
                        if action.currency_unit_key
                        else ""
                    )
                    balance = (
                        checkin_payload.get(action.balance_key, "")
                        if action.balance_key
                        else ""
                    )
                    if ok:
                        reward_str = f"+{amt} {unit}".strip() if amt else ""
                        balance_str = f"{balance} {unit}".strip() if balance else ""
                        success_text = "签到成功！"
                        if reward_str:
                            success_text += f" {reward_str}"
                        if balance_str:
                            success_text += f"（余额: {balance_str}）"
                        if msg and msg not in success_text:
                            success_text += f" — {msg}"
                        self.log(success_text)
                        await self._send_bark_notification(
                            action, "签到通知", success_text
                        )
                        return True

                    fail_text = (
                        "Playwright 签到接口返回失败: "
                        f"HTTP {checkin_result.get('status')} {checkin_payload}"
                    )
                    self.log(fail_text, level="ERROR")
                    await self._send_bark_notification(action, "签到失败", fail_text)
                    return False
                finally:
                    await browser.close()
        except Exception as exc:
            self.log(f"Playwright 回退流程失败: {exc}", level="ERROR")
            return False

    async def _maybe_solve_webapp_captcha(
        self, action: OpenWebAppByTextAction, page: Any
    ) -> bool:
        if not action.captcha_image_selector and not action.captcha_input_selector:
            return True

        if not action.captcha_image_selector or not action.captcha_input_selector:
            self.log(
                "已配置 WebApp 验证码识别，但缺少图片选择器或输入框选择器。",
                level="ERROR",
            )
            return False

        api_key = self._get_twocaptcha_api_key(action)
        if not api_key:
            self.log(
                "未配置 2captcha API Key。请在动作中填写，或设置环境变量"
                " `TWOCAPTCHA_API_KEY`。",
                level="ERROR",
            )
            return False

        image_locator = page.locator(action.captcha_image_selector).first
        input_locator = page.locator(action.captcha_input_selector).first

        await image_locator.wait_for(
            state="visible", timeout=action.button_timeout * 1000
        )
        await input_locator.wait_for(
            state="visible", timeout=action.button_timeout * 1000
        )
        self.log(
            f"检测到 WebApp 验证码，开始调用 2captcha: {action.captcha_image_selector}"
        )
        image_bytes = await image_locator.screenshot(type="png")
        captcha_text = await self._solve_twocaptcha_image(
            api_key=api_key,
            image_bytes=image_bytes,
            timeout_seconds=action.captcha_timeout,
            poll_interval_seconds=action.captcha_poll_interval,
        )

        await input_locator.fill(captcha_text)
        self.log(f"2captcha 识别完成，已填入验证码: {captcha_text}")

        if action.captcha_submit_selector:
            submit_locator = page.locator(action.captcha_submit_selector).first
            await submit_locator.wait_for(
                state="visible", timeout=action.button_timeout * 1000
            )
            await submit_locator.click(timeout=action.button_timeout * 1000)
            self.log(f"已点击验证码提交按钮: {action.captcha_submit_selector}")

        if action.captcha_success_text:
            await page.get_by_text(
                action.captcha_success_text, exact=False
            ).first.wait_for(
                state="visible",
                timeout=action.success_timeout * 1000,
            )
            self.log(f"检测到验证码成功文本: {action.captcha_success_text}")

        return True

    async def _open_webapp_by_text(
        self, action: OpenWebAppByTextAction, message: Message
    ) -> bool:
        if reply_markup := message.reply_markup:
            if isinstance(reply_markup, InlineKeyboardMarkup):
                buttons = [
                    button
                    for row in reply_markup.inline_keyboard
                    for button in row
                    if button.text
                ]
            elif isinstance(reply_markup, ReplyKeyboardMarkup):
                buttons = [
                    button
                    for row in reply_markup.keyboard
                    for button in row
                    if button.text
                ]
            else:
                buttons = []

            for btn in buttons:
                if action.text not in btn.text:
                    continue
                if (
                    getattr(btn, "web_app", None)
                    or getattr(btn, "url", None)
                    or getattr(btn, "login_url", None)
                ):
                    self.log(f"打开小程序按钮: {btn.text}")
                    webview_url = await self._get_webview_url_from_button(message, btn)
                    if not webview_url:
                        self.log("未能获取小程序链接", level="WARNING")
                        return False
                    route_key = self.get_route_key(
                        message.chat.id,
                        getattr(message, "message_thread_id", None),
                    )
                    bot_id = getattr(
                        getattr(message, "from_user", None), "id", None
                    ) or getattr(message.chat, "id", None)
                    return await self._run_webapp_page_action(
                        action,
                        webview_url,
                        route_key=route_key,
                        webapp_bot_id=bot_id,
                        webapp_button_text=btn.text,
                    )
                callback_data = getattr(btn, "callback_data", None)
                if callback_data:
                    self.log(
                        f"按钮「{btn.text}」不是 WebApp/URL 按钮，先按普通按钮处理"
                    )
                    answer = await self.request_callback_answer(
                        self.app,
                        message.chat.id,
                        message.id,
                        callback_data,
                    )
                    return answer is not None
                self.log(
                    f"按钮「{btn.text}」既不是 WebApp/URL 按钮，也不是可点击回调按钮，跳过",
                    level="WARNING",
                )
                return False
        return False

    async def _reply_by_calculation_problem(
        self, action: ReplyByCalculationProblemAction, message
    ):
        text = _get_message_text(message)
        if text:
            self.log("检测到文本回复，尝试调用大模型进行计算题回答")
            self.log(f"问题: \n{text}")
            option_to_btn = {}
            buttons = _get_inline_keyboard_buttons(message)
            if buttons:
                option_to_btn = {
                    _normalize_option_text(btn.text): btn for btn in buttons
                }
            query = text
            if option_to_btn:
                options = [btn.text for btn in option_to_btn.values()]
                query = (
                    f"{text}\n\n"
                    f"可选答案：{json.dumps(options, ensure_ascii=False)}\n"
                    "请只从可选答案中选择最匹配的一项，并原样回复该选项文本。"
                )
            answer = await self.get_ai_tools().calculate_problem(query)
            answer = answer.strip()
            self.log(f"回答为: {answer}")
            if option_to_btn:
                normalized_answer = _normalize_option_text(answer)
                target_btn = option_to_btn.get(normalized_answer)
                if not target_btn:
                    # 保留原样匹配的优先级，兼容模型为答案添加成对引号。
                    for opening, closing in [
                        ('"', '"'),
                        ("'", "'"),
                        ("“", "”"),
                        ("‘", "’"),
                        ("`", "`"),
                    ]:
                        if (
                            len(normalized_answer) >= 2
                            and normalized_answer.startswith(opening)
                            and normalized_answer.endswith(closing)
                        ):
                            target_btn = option_to_btn.get(normalized_answer[1:-1])
                            break
                if not target_btn:
                    self.log("未找到匹配的按钮", level="WARNING")
                    return False
                if not target_btn.callback_data:
                    self.log("匹配的按钮没有 callback_data，无法点击", level="WARNING")
                    return False
                self.log(f"点击按钮: {target_btn.text}")
                await self.request_callback_answer(
                    self.app,
                    message.chat.id,
                    message.id,
                    target_btn.callback_data,
                )
                return True
            await self.send_message(
                message.chat.id,
                answer,
                message_thread_id=getattr(message, "message_thread_id", None),
            )
            return True
        return False

    def _find_previous_photo_message(self, messages: list[Message], message: Message):
        try:
            message_index = next(
                index for index, item in enumerate(messages) if item is message
            )
        except StopIteration:
            return None
        for previous_message in reversed(messages[:message_index]):
            if previous_message and previous_message.photo:
                return previous_message
        return None

    async def _choose_option_by_image(
        self,
        action: ChooseOptionByImageAction,
        message,
        previous_messages: list[Message] = None,
    ):
        buttons = _get_inline_keyboard_buttons(message)
        photo_message = message
        if buttons and not message.photo and previous_messages:
            photo_message = self._find_previous_photo_message(
                previous_messages, message
            )
        if buttons and photo_message and photo_message.photo:
            options = [btn.text for btn in buttons]
            self.log("检测到图片，尝试调用大模型进行图片识别并选择选项")
            image_buffer: BinaryIO = await self.app.download_media(
                photo_message.photo.file_id, in_memory=True
            )
            image_buffer.seek(0)
            image_bytes = image_buffer.read()
            query = _get_message_text(message) or "选择正确的选项"
            result_index = await self.get_ai_tools().choose_option_by_image(
                image_bytes,
                query,
                list(enumerate(options)),
            )
            if result_index < 0 or result_index >= len(buttons):
                self.log("图片识别返回的选项序号无效", level="WARNING")
                return False
            target_btn = buttons[result_index]
            self.log(f"选择结果为: {target_btn.text}")
            if not target_btn.callback_data:
                self.log("匹配的按钮没有 callback_data，无法点击", level="WARNING")
                return False
            await self.request_callback_answer(
                self.app,
                message.chat.id,
                message.id,
                target_btn.callback_data,
            )
            return True
        return False

    async def _choose_option_by_text(self, action: ChooseOptionByTextAction, message):
        del action
        current_message = message

        for _ in range(6):
            reply_markup = getattr(current_message, "reply_markup", None)
            if not isinstance(
                reply_markup, (InlineKeyboardMarkup, ReplyKeyboardMarkup)
            ):
                return self._has_terminal_sign_text(
                    self._message_match_text(current_message)
                )

            prompt_text = getattr(current_message, "text", None) or getattr(
                current_message, "caption", None
            )
            if not prompt_text:
                return False

            if isinstance(reply_markup, InlineKeyboardMarkup):
                flat_buttons = (b for row in reply_markup.inline_keyboard for b in row)
                option_to_btn = {
                    btn.text: btn
                    for btn in flat_buttons
                    if btn.text and btn.callback_data
                }
            else:
                flat_buttons = (b for row in reply_markup.keyboard for b in row)
                option_to_btn = {btn.text: btn for btn in flat_buttons if btn.text}
            if not option_to_btn:
                return self._has_terminal_sign_text(
                    self._message_match_text(current_message)
                )

            if isinstance(reply_markup, InlineKeyboardMarkup):
                ordered_sequence = self._extract_ordered_button_sequence(
                    prompt_text, list(option_to_btn)
                )
                if ordered_sequence:
                    self.log(
                        "检测到按钮目标序列，将按顺序点击: "
                        + " -> ".join(ordered_sequence)
                    )
                    return await self._click_ordered_button_sequence(
                        current_message, ordered_sequence
                    )
            self.log("检测到文本题面和选项按钮，尝试调用大模型选择选项")
            options = list(option_to_btn)
            placeholder_count = self._count_text_choice_placeholders(prompt_text)
            result_index = await self.get_ai_tools().choose_option_by_text(
                prompt_text,
                list(enumerate(options)),
            )
            result = options[result_index]
            self.log(f"文本题面选择结果为: {result}")
            target_btn = option_to_btn.get(result.strip())
            if not target_btn:
                self.log("未找到匹配的按钮", level="WARNING")
                return False

            if isinstance(target_btn, InlineKeyboardButton):
                answer = await self.request_callback_answer(
                    self.app,
                    current_message.chat.id,
                    current_message.id,
                    target_btn.callback_data,
                )
                if self._has_terminal_sign_text(getattr(answer, "message", None)):
                    return True
            else:
                await self.send_message(
                    current_message.chat.id,
                    target_btn.text,
                    message_thread_id=getattr(
                        current_message, "message_thread_id", None
                    ),
                )

            await asyncio.sleep(0.5)
            latest_message = await self._get_latest_text_choice_message(current_message)
            if latest_message is None:
                return placeholder_count <= 1

            latest_text = self._message_match_text(latest_message)
            if self._has_terminal_sign_text(latest_text):
                return True

            latest_placeholder_count = self._count_text_choice_placeholders(latest_text)
            current_message = latest_message
            if latest_placeholder_count == 0:
                return True
            if latest_placeholder_count >= placeholder_count:
                return False

        self.log("文本题面选择超过最大重试次数", level="WARNING")
        return False

    async def _choose_option_by_gif(
        self,
        action: ChooseOptionByGifAction,
        button_message: Message,
        gif_message: Message,
        max_retries: int = 3,
    ) -> bool:
        """
        根据GIF验证码选择正确选项

        Args:
            action: ChooseOptionByGifAction动作
            button_message: 包含选项按钮的消息
            gif_message: 包含GIF验证码的消息
            max_retries: 最大重试次数

        Returns:
            是否成功选择选项
        """
        reply_markup = button_message.reply_markup
        if not isinstance(reply_markup, InlineKeyboardMarkup):
            self.log("按钮消息没有InlineKeyboard", level="WARNING")
            return False

        # 获取按钮选项
        flat_buttons = (b for row in reply_markup.inline_keyboard for b in row)
        option_to_btn = {btn.text: btn for btn in flat_buttons if btn.text}

        if not option_to_btn:
            self.log("未找到可选按钮", level="WARNING")
            return False

        # 下载GIF
        self.log("检测到GIF验证码，尝试调用大模型进行识别")

        # GIF可能是animation或document
        if gif_message.animation:
            file_id = gif_message.animation.file_id
        elif gif_message.document:
            file_id = gif_message.document.file_id
        elif gif_message.photo:
            file_id = gif_message.photo.file_id
        else:
            self.log("无法获取GIF文件", level="WARNING")
            return False

        gif_buffer: BinaryIO = await self.app.download_media(file_id, in_memory=True)
        gif_buffer.seek(0)
        gif_bytes = gif_buffer.read()

        options = list(option_to_btn)
        self.log(f"选项列表: {options}")

        # 重试逻辑
        last_error = None
        for attempt in range(max_retries):
            try:
                if attempt > 0:
                    self.log(f"第 {attempt + 1} 次尝试识别GIF验证码...")

                result_index = await self.get_ai_tools().recognize_gif_code(
                    gif_bytes,
                    options,
                )

                if result_index < 0 or result_index >= len(options):
                    self.log(f"AI返回的索引超出范围: {result_index}", level="WARNING")
                    last_error = ValueError(f"索引超出范围: {result_index}")
                    continue

                result = options[result_index]
                self.log(f"GIF验证码识别结果为: {result}")

                target_btn = option_to_btn.get(result.strip())
                if not target_btn:
                    self.log("未找到匹配的按钮", level="WARNING")
                    last_error = ValueError("未找到匹配的按钮")
                    continue

                await self.request_callback_answer(
                    self.app,
                    button_message.chat.id,
                    button_message.id,
                    target_btn.callback_data,
                )

                # 等待Bot响应，检查验证结果
                await asyncio.sleep(1.5)  # 等待Bot处理

                # 检查是否收到验证码错误的响应
                verification_failed = False
                chat_id = button_message.chat.id
                if chat_id in self.context.chat_messages:
                    for msg in list(self.context.chat_messages[chat_id].values()):
                        if msg is None:
                            continue
                        # 检查消息文本或图片标题中是否包含"验证码错误"
                        msg_text = ""
                        if msg.text:
                            msg_text = msg.text
                        elif msg.caption:
                            msg_text = msg.caption

                        if "验证码错误" in msg_text:
                            verification_failed = True
                            self.log(
                                f"验证码验证失败，Bot返回: {msg_text[:50]}",
                                level="WARNING",
                            )
                            break

                if verification_failed:
                    last_error = ValueError("验证码错误")
                    if attempt < max_retries - 1:
                        self.log(f"将进行第 {attempt + 2} 次重试...")
                        await asyncio.sleep(2)
                    continue

                self.log(f"GIF验证码识别成功（尝试 {attempt + 1}/{max_retries} 次）")
                return True

            except Exception as e:
                last_error = e
                self.log(f"第 {attempt + 1} 次识别失败: {e}", level="WARNING")
                if attempt < max_retries - 1:
                    await asyncio.sleep(2)  # 重试前等待2秒

        # 所有重试都失败
        self.log(
            f"GIF验证码识别失败，已重试 {max_retries} 次: {last_error}", level="ERROR"
        )
        return False

    async def _send_bark_notification(
        self,
        action: "Union[WebViewCheckinAction, WebAppApiCheckinAction]",
        title: str,
        body: str,
    ) -> None:
        """发送Bark通知的辅助方法"""
        if action.bark_enabled:
            bark_url = os.environ.get("BARK_URL")
            if not bark_url:
                self.log("未配置Bark URL（环境变量BARK_URL）", level="WARNING")
                return

            bark_sound = os.environ.get("BARK_SOUND")
            bark_group = os.environ.get("BARK_GROUP")

            await bark_send(
                bark_url=bark_url,
                title=title,
                body=body,
                sound=bark_sound,
                group=bark_group,
            )

    def _parse_utc_datetime(self, value: Optional[str]) -> Optional[datetime]:
        if not value:
            return None
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(
                timezone.utc
            )
        except ValueError:
            return None

    def _get_emby_remaining_days(self, info_data: dict[str, Any]) -> Optional[float]:
        expire_time = self._parse_utc_datetime(info_data.get("expire_time"))
        if expire_time is None:
            return None
        return (expire_time - datetime.now(timezone.utc)).total_seconds() / 86400

    def _get_renew_plan_payload(self, action: WebViewCheckinAction) -> dict[str, int]:
        if action.renew_plan == "all-in":
            return {"months": 0, "gambol": 1}
        if action.renew_plan == "quarter":
            return {"months": 3, "gambol": 0}
        return {"months": 1, "gambol": 0}

    def _get_renew_plan_text(self, action: WebViewCheckinAction) -> str:
        if action.renew_plan == "all-in":
            return "梭哈"
        if action.renew_plan == "quarter":
            return "三月付"
        return "月付"

    async def _fetch_webview_info(
        self, client: httpx.AsyncClient, url_info: str
    ) -> dict[str, Any]:
        resp_info = await client.get(url_info)
        resp_info.raise_for_status()
        info_results = resp_info.json()
        if info_results.get("message") != "Success":
            raise ValueError(
                f"获取用户信息失败: {info_results.get('message', '未知错误')}"
            )
        return info_results

    async def _renew_emby_via_api(
        self, client: httpx.AsyncClient, action: WebViewCheckinAction, url_renew: str
    ) -> dict[str, Any]:
        try:
            resp = await client.post(
                url_renew, json=self._get_renew_plan_payload(action)
            )
            payload = resp.json()
        except Exception as e:
            return {
                "success": False,
                "retryable": True,
                "message": f"接口请求失败: {e}",
            }

        message = payload.get("message", "")
        if resp.is_success and message == "Success":
            return {
                "success": True,
                "retryable": False,
                "message": message,
                "data": payload,
            }

        return {
            "success": False,
            "retryable": resp.status_code >= 500 or not message,
            "message": message or f"HTTP {resp.status_code}",
            "data": payload,
        }

    async def _click_webview_text(
        self, page: Any, text: str, timeout_seconds: int
    ) -> None:
        from playwright.async_api import TimeoutError as PlaywrightTimeoutError

        locator = page.get_by_role("button", name=text, exact=False).first
        try:
            await locator.wait_for(state="visible", timeout=timeout_seconds * 1000)
        except PlaywrightTimeoutError:
            locator = page.get_by_text(text, exact=False).first
            await locator.wait_for(state="visible", timeout=timeout_seconds * 1000)
        await locator.click(timeout=timeout_seconds * 1000)

    async def _renew_emby_via_page(
        self, action: WebViewCheckinAction, webview_url: str
    ) -> bool:
        try:
            from playwright.async_api import async_playwright
        except ImportError:
            self.log(
                "缺少 playwright 依赖，无法回退到网页续费。"
                "请安装 `playwright` 并执行 `playwright install chromium`。",
                level="ERROR",
            )
            return False

        response_future = None
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=action.headless)
            try:
                context = await browser.new_context()
                page = await context.new_page()
                response_future = asyncio.get_running_loop().create_future()

                async def on_response(resp):
                    if action.renew_endpoint not in resp.url or response_future.done():
                        return
                    payload: dict[str, Any] | None = None
                    try:
                        payload = await resp.json()
                    except Exception:
                        payload = None
                    response_future.set_result(
                        {
                            "status": resp.status,
                            "payload": payload,
                        }
                    )

                page.on("response", on_response)
                await page.goto(
                    webview_url,
                    wait_until="domcontentloaded",
                    timeout=action.renew_page_timeout * 1000,
                )
                await self._click_webview_text(
                    page, action.renew_page_entry_text, action.renew_page_timeout
                )
                await self._click_webview_text(
                    page, self._get_renew_plan_text(action), action.renew_page_timeout
                )
                await self._click_webview_text(
                    page, action.renew_page_submit_text, action.renew_page_timeout
                )

                response = await asyncio.wait_for(
                    response_future, timeout=action.renew_response_timeout
                )
                payload = response.get("payload") or {}
                return (
                    response.get("status", 500) < 400
                    and payload.get("message") == "Success"
                )
            except Exception as e:
                self.log(f"网页续费失败: {e}", level="WARNING")
                return False
            finally:
                await browser.close()

    async def _auto_renew_emby_if_needed(
        self,
        action: WebViewCheckinAction,
        client: httpx.AsyncClient,
        info_data: dict[str, Any],
        url_info: str,
        url_renew: str,
        webview_url: str,
    ) -> dict[str, Any]:
        threshold_days = action.auto_renew_threshold_days
        if threshold_days is None:
            return {
                "attempted": False,
                "success": False,
                "method": None,
                "info_data": info_data,
                "message": "未启用自动续费",
            }

        remaining_days = self._get_emby_remaining_days(info_data)
        if remaining_days is None:
            return {
                "attempted": False,
                "success": False,
                "method": None,
                "info_data": info_data,
                "message": "未获取到Emby到期时间，跳过自动续费",
            }

        if remaining_days > threshold_days:
            return {
                "attempted": False,
                "success": False,
                "method": None,
                "info_data": info_data,
                "message": f"Emby剩余 {remaining_days:.2f} 天，大于阈值 {threshold_days} 天",
            }

        self.log(
            f"Emby剩余 {remaining_days:.2f} 天，小于等于阈值 {threshold_days} 天，开始自动续费"
        )
        renew_result = await self._renew_emby_via_api(client, action, url_renew)
        if renew_result["success"]:
            latest_info = (await self._fetch_webview_info(client, url_info)).get(
                "data", {}
            )
            return {
                "attempted": True,
                "success": True,
                "method": "api",
                "info_data": latest_info,
                "message": "接口续费成功",
            }

        if renew_result["retryable"] and action.renew_fallback_to_page:
            self.log(
                f"接口续费失败，回退网页点击续费: {renew_result['message']}",
                level="WARNING",
            )
            page_ok = await self._renew_emby_via_page(action, webview_url)
            if page_ok:
                latest_info = (await self._fetch_webview_info(client, url_info)).get(
                    "data", {}
                )
                return {
                    "attempted": True,
                    "success": True,
                    "method": "page",
                    "info_data": latest_info,
                    "message": "网页续费成功",
                }

        return {
            "attempted": True,
            "success": False,
            "method": "api",
            "info_data": info_data,
            "message": renew_result["message"],
        }

    async def _webview_checkin(self, action: WebViewCheckinAction) -> bool:
        """执行 WebView 面板页面签到"""
        from pyrogram.raw.functions.messages import RequestWebView
        from pyrogram.raw.functions.users import GetFullUser

        try:
            # 1. 获取 bot 的 peer
            bot_peer = await self.app.resolve_peer(action.bot_username)

            # 2. 获取 bot 的完整信息
            user_full = await self.app.invoke(GetFullUser(id=bot_peer))

            # 3. 获取 bot 的菜单按钮 URL
            if (
                not user_full.full_user.bot_info
                or not user_full.full_user.bot_info.menu_button
            ):
                error_msg = "Bot 没有菜单按钮"
                self.log(f"Bot {action.bot_username} {error_msg}", level="WARNING")
                await self._send_bark_notification(
                    action,
                    f"WebView签到失败 - {action.bot_username}",
                    f"签到失败: {error_msg}",
                )
                return False

            url = user_full.full_user.bot_info.menu_button.url

            # 4. 请求 WebView 获取认证 URL
            url_auth = (
                await self.app.invoke(
                    RequestWebView(peer=bot_peer, bot=bot_peer, platform="ios", url=url)
                )
            ).url

            # 5. 从 URL 中提取 tgWebAppData 参数
            from urllib.parse import parse_qs, urlparse

            scheme = urlparse(url_auth)
            params = parse_qs(scheme.fragment)
            webapp_data = params.get("tgWebAppData", [""])[0]

            if not webapp_data:
                error_msg = "无法从 WebView URL 中提取 tgWebAppData"
                self.log(error_msg, level="WARNING")
                await self._send_bark_notification(
                    action,
                    f"WebView签到失败 - {action.bot_username}",
                    f"签到失败: {error_msg}",
                )
                return False

            # 6. 构建 API 基础 URL
            if action.api_base_url:
                base_url = action.api_base_url
            else:
                parsed_url = urlparse(url_auth)
                base_url = f"{parsed_url.scheme}://{parsed_url.netloc}"

            url_info = f"{base_url}{action.info_endpoint}"
            url_checkin = f"{base_url}{action.checkin_endpoint}"

            # 7. 准备请求头
            headers = {"X-Initdata": webapp_data}
            if action.extra_headers:
                headers.update(action.extra_headers)

            # 新版 Nebula 通过 Telegram 会话换取令牌，其他面板沿用旧协议。
            if (
                action.bot_username.lstrip("@").lower() == "nebula_account_bot"
                and action.info_endpoint == "/api/v1/tg/info"
                and action.checkin_endpoint == "/api/v1/tg/checkin"
                and not action.api_base_url
            ):
                from .nebula import run_nebula

                async with httpx.AsyncClient(
                    base_url=base_url, headers=action.extra_headers, timeout=30
                ) as client:
                    return await run_nebula(self, action, client, webapp_data, url)

            # 8. 使用 httpx 发送请求
            async with httpx.AsyncClient(headers=headers, timeout=30.0) as client:
                # 先获取用户信息
                self.log("正在获取用户信息...")
                try:
                    info_results = await self._fetch_webview_info(client, url_info)
                except Exception as e:
                    error_msg = str(e)
                    self.log(error_msg, level="WARNING")
                    await self._send_bark_notification(
                        action,
                        f"WebView签到失败 - {action.bot_username}",
                        f"签到失败: {error_msg}",
                    )
                    return False

                # 获取当前余额
                current_balance = info_results.get("data", {}).get("balance", 0)
                self.log(f"当前余额: {current_balance}")

                # 检查下次签到时间
                next_checkin_str = info_results.get("data", {}).get("next_check_in")
                next_checkin_time = self._parse_utc_datetime(next_checkin_str)
                checkin_result = False
                if next_checkin_str:
                    if next_checkin_time and next_checkin_time <= datetime.now(
                        timezone.utc
                    ):
                        # 执行签到
                        self.log("正在执行签到...")
                        resp = await client.post(url_checkin)
                        results = resp.json()
                        message = results.get("message", "")

                        if any(s in message for s in ("未找到用户", "权限错误")):
                            error_msg = f"账户错误 - {message}"
                            self.log(f"签到失败: {error_msg}", level="WARNING")
                            await self._send_bark_notification(
                                action,
                                f"WebView签到失败 - {action.bot_username}",
                                f"签到失败: {error_msg}",
                            )
                            return False

                        if "Failed" in message:
                            self.log(f"签到失败: {message}", level="WARNING")
                            await self._send_bark_notification(
                                action,
                                f"WebView签到失败 - {action.bot_username}",
                                f"签到失败: {message}",
                            )
                            return False
                        if "Success" in message:
                            coin = results.get("data", {}).get("coin", 0)
                            new_balance = current_balance + coin
                            self.log(f"签到成功: +{coin} 分 -> {new_balance} 分")
                            await self._send_bark_notification(
                                action,
                                f"WebView签到成功 - {action.bot_username}",
                                f"签到成功: +{coin} 分 -> {new_balance} 分",
                            )
                            checkin_result = True
                            info_results = await self._fetch_webview_info(
                                client, url_info
                            )
                        else:
                            error_msg = f"接收到异常返回信息: {results}"
                            self.log(error_msg, level="WARNING")
                            await self._send_bark_notification(
                                action,
                                f"WebView签到失败 - {action.bot_username}",
                                "签到失败: 异常返回信息",
                            )
                            return False
                    else:
                        self.log(
                            f"还未到签到时间，下次签到时间: {next_checkin_time}",
                            level="INFO",
                        )

                renew_result = await self._auto_renew_emby_if_needed(
                    action,
                    client,
                    info_results.get("data", {}),
                    url_info,
                    f"{base_url}{action.renew_endpoint}",
                    url_auth,
                )
                if renew_result["attempted"]:
                    if renew_result["success"]:
                        latest_info = renew_result["info_data"]
                        remaining_days = self._get_emby_remaining_days(latest_info)
                        remain_text = (
                            f"{remaining_days:.2f} 天"
                            if remaining_days is not None
                            else "未知"
                        )
                        await self._send_bark_notification(
                            action,
                            f"Emby自动续费成功 - {action.bot_username}",
                            f"续费方式: {renew_result['method']}\n剩余时长: {remain_text}",
                        )
                    else:
                        await self._send_bark_notification(
                            action,
                            f"Emby自动续费失败 - {action.bot_username}",
                            f"续费失败: {renew_result['message']}",
                        )

                if next_checkin_time and next_checkin_time > datetime.now(timezone.utc):
                    beijing_tz = timezone(timedelta(hours=8))
                    beijing_time = next_checkin_time.astimezone(beijing_tz)
                    await self._send_bark_notification(
                        action,
                        f"WebView签到 - {action.bot_username}",
                        f"未到签到时间\n下次签到: {beijing_time.strftime('%Y-%m-%d %H:%M:%S')} (北京时间)",
                    )

                return checkin_result or renew_result["success"]

        except Exception as e:
            error_msg = str(e)
            self.log(f"WebView 签到失败: {error_msg}", level="ERROR")
            import traceback

            self.log(traceback.format_exc(), level="DEBUG")
            await self._send_bark_notification(
                action,
                f"WebView签到异常 - {action.bot_username}",
                f"签到异常: {error_msg}",
            )
            return False

    @staticmethod
    def _dig_path(data: Any, dotted_path: str) -> Any:
        """按点分路径从嵌套dict取值，任一层缺失返回 None。"""
        cur = data
        for part in dotted_path.split("."):
            if not isinstance(cur, dict):
                return None
            cur = cur.get(part)
        return cur

    async def _get_webapp_init_data(
        self,
        bot_username: str,
        webapp_short_name: Optional[str] = None,
        *,
        use_main: bool = False,
    ) -> tuple[Optional[str], Optional[str]]:
        """获取 bot 的 WebApp 入口 URL 与 initData(tgWebAppData)。"""
        from urllib.parse import parse_qs, urlparse

        from pyrogram.raw.functions.messages import RequestAppWebView, RequestWebView
        from pyrogram.raw.functions.users import GetFullUser
        from pyrogram.raw.types import InputBotAppShortName

        bot_peer = await self.app.resolve_peer(bot_username)
        if use_main:
            from pyrogram.raw.functions.messages import RequestMainWebView

            auth = await self._call_telegram_api(
                "获取主小程序授权链接",
                lambda: self.app.invoke(
                    RequestMainWebView(peer=bot_peer, bot=bot_peer, platform="ios")
                ),
            )
            params = parse_qs(urlparse(auth.url).fragment)
            init_data = params.get("tgWebAppData", [""])[0]
            return auth.url, init_data

        if webapp_short_name:
            try:
                input_app = InputBotAppShortName(
                    bot_id=bot_peer,
                    short_name=webapp_short_name,
                )
                auth = await self.app.invoke(
                    RequestAppWebView(
                        peer=bot_peer,
                        app=input_app,
                        platform="ios",
                    )
                )
                auth_url = auth.url
                init_data = parse_qs(urlparse(auth_url).fragment).get(
                    "tgWebAppData", [""]
                )[0]
                if init_data:
                    return auth_url, init_data
                self.log(
                    f"Bot {bot_username} short_name={webapp_short_name} 未返回 tgWebAppData，"
                    "将继续尝试菜单按钮",
                    level="WARNING",
                )
            except Exception as e:
                self.log(
                    f"通过 Bot App short_name 获取 WebApp initData 失败: {e}",
                    level="WARNING",
                )

        user_full = await self.app.invoke(GetFullUser(id=bot_peer))
        if (
            not user_full.full_user.bot_info
            or not user_full.full_user.bot_info.menu_button
        ):
            self.log(f"Bot {bot_username} 没有菜单按钮", level="WARNING")
            return None, None
        menu_url = user_full.full_user.bot_info.menu_button.url
        auth = await self.app.invoke(
            RequestWebView(peer=bot_peer, bot=bot_peer, platform="ios", url=menu_url)
        )
        init_data = parse_qs(urlparse(auth.url).fragment).get("tgWebAppData", [""])[0]
        return menu_url, init_data

    async def _session_panel_checkin(self, action: SessionPanelCheckinAction) -> bool:
        """基于 session(cookie) 的面板接口签到。

        流程: 获取小程序 initData -> POST auth_endpoint 换 session ->
        GET profile_endpoint 预检是否已签 -> POST checkin_endpoint 签到。
        """
        from urllib.parse import urlparse

        try:
            menu_url, init_data = await self._get_webapp_init_data(
                action.bot_username,
                action.webapp_short_name,
                use_main=action.webapp_use_main,
            )
        except Exception as e:
            self.log(f"获取 WebApp initData 失败: {e}", level="ERROR")
            await self._send_session_panel_bark(
                action, "失败", f"获取initData失败: {e}"
            )
            return False

        if not init_data:
            self.log("未能获取 initData，无法进行面板签到", level="WARNING")
            return False

        if action.api_base_url:
            api_base = action.api_base_url
        else:
            parsed = urlparse(menu_url)
            api_base = f"{parsed.scheme}://{parsed.netloc}"

        # 面板接口通常校验请求来源，需伪装浏览器头，否则会 403「请求来源无效」
        headers = {
            "Origin": api_base,
            "Referer": api_base + "/",
            "User-Agent": (
                "Mozilla/5.0 (iPhone; CPU iPhone OS 16_0 like Mac OS X) "
                "AppleWebKit/605.1.15 (KHTML, like Gecko) Mobile/15E148"
            ),
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "zh-CN,zh;q=0.9",
            "Content-Type": "application/json",
        }
        if action.extra_headers:
            headers.update(action.extra_headers)

        return await self._run_session_panel_flow(action, api_base, init_data, headers)

    async def _run_session_panel_flow(
        self,
        action: SessionPanelCheckinAction,
        api_base: str,
        init_data: str,
        headers: dict,
    ) -> bool:
        def _has_session_cookie(client: Any) -> bool:
            """判断客户端当前是否已经持有会话 cookie。"""
            cookies = getattr(client, "cookies", None)
            if cookies is None:
                return False
            try:
                return bool(list(cookies.items()))
            except Exception:
                try:
                    return bool(cookies)
                except Exception:
                    return False

        async with httpx.AsyncClient(
            base_url=api_base,
            timeout=30.0,
            follow_redirects=True,
            headers=headers,
        ) as client:
            # 1) 用 initData 换 session(cookie)
            auth_resp = None
            try:
                auth_resp = await client.post(
                    action.auth_endpoint,
                    json={action.init_data_field: init_data},
                )
                auth_payload = auth_resp.json()
            except Exception as e:
                auth_payload = None
                if (
                    auth_resp is not None
                    and auth_resp.status_code < 400
                    and _has_session_cookie(client)
                ):
                    # 某些站点会直接下发 session cookie，但响应体不是标准 JSON。
                    self.log(
                        f"面板鉴权响应非标准 JSON，但已拿到会话 cookie，继续尝试签到: {e}"
                    )
                else:
                    self.log(f"面板鉴权请求失败: {e}", level="ERROR")
                    await self._send_session_panel_bark(
                        action, "失败", f"鉴权请求失败: {e}"
                    )
                    return False

            auth_ok = False
            if isinstance(auth_payload, dict):
                auth_ok = auth_payload.get(action.success_key) == action.success_value

            if auth_ok:
                self.log("面板鉴权成功，已获取会话")
            elif _has_session_cookie(client) and auth_resp.status_code < 400:
                # 兼容只依赖 Set-Cookie 建立会话、但不返回统一 success 字段的站点。
                self.log(
                    "面板鉴权响应未显式声明成功，但已获取会话 cookie，继续尝试签到"
                )
            else:
                msg = None
                if isinstance(auth_payload, dict) and action.message_key:
                    msg = auth_payload.get(action.message_key)
                self.log(f"面板鉴权失败: {msg or auth_payload}", level="WARNING")
                await self._send_session_panel_bark(
                    action, "失败", f"鉴权失败: {msg or auth_payload}"
                )
                return False

            # 2) 预检是否今日已签
            if action.already_signed_path:
                try:
                    prof_resp = await client.get(action.profile_endpoint)
                    prof_payload = prof_resp.json()
                    already = self._dig_path(prof_payload, action.already_signed_path)
                    if already is True:
                        self.log("面板今日已签到，跳过")
                        await self._send_session_panel_bark(
                            action, "已签到", "面板今日已签到，跳过"
                        )
                        return True
                except Exception as e:
                    # 预检失败不阻断签到，继续尝试
                    self.log(f"面板签到状态预检失败(忽略): {e}", level="WARNING")

            # 3) 执行签到
            try:
                checkin_resp = await client.post(action.checkin_endpoint)
                checkin_payload = checkin_resp.json()
            except Exception as e:
                self.log(f"面板签到请求失败: {e}", level="ERROR")
                await self._send_session_panel_bark(
                    action, "失败", f"签到请求失败: {e}"
                )
                return False

            msg = (
                checkin_payload.get(action.message_key) if action.message_key else None
            )
            if checkin_payload.get(action.success_key) == action.success_value:
                self.log(f"面板签到成功: {msg or checkin_payload}")
                await self._send_session_panel_bark(
                    action, "成功", f"签到成功: {msg or checkin_payload}"
                )
                return True

            self.log(f"面板签到失败: {msg or checkin_payload}", level="WARNING")
            await self._send_session_panel_bark(
                action, "失败", f"签到失败: {msg or checkin_payload}"
            )
            return False

    async def _send_session_panel_bark(
        self, action: SessionPanelCheckinAction, status: str, body: str
    ) -> None:
        if not action.bark_enabled:
            return
        bark_url = os.environ.get("BARK_URL")
        if not bark_url:
            self.log("未配置Bark URL（环境变量BARK_URL）", level="WARNING")
            return
        await bark_send(
            bark_url=bark_url,
            title=f"面板签到{status} - {action.bot_username}",
            body=body,
            sound=os.environ.get("BARK_SOUND"),
            group=os.environ.get("BARK_GROUP"),
        )

    async def _webapp_api_checkin(
        self, chat: "SignChatV3", action: "WebAppApiCheckinAction"
    ) -> bool:
        """WebApp initData -> JWT -> 2captcha Turnstile -> API 签到。

        默认优先使用 HTTP 客户端；若 auth 被 Cloudflare 拦截，
        则自动回退到 Playwright 浏览器上下文继续执行。
        1. 通过 Bot 菜单按钮或指定 URL 获取带 initData 的 WebView URL
        2. 调 auth 接口换取 JWT
        3. 检查今日是否已签（可选）
        4. 2captcha 解 Turnstile
        5. 带 verificationToken 调签到接口
        """
        from urllib.parse import parse_qs, unquote, urlparse

        from curl_cffi import requests as curl_requests

        # 按点分路径取嵌套字段值，如 'solution.token'
        def _nested(data, path):
            for key in path.split("."):
                if not isinstance(data, dict):
                    return None
                data = data.get(key)
            return data

        def _parse_json_response(response: Any, step_name: str):
            # 将非 JSON 响应转成可记录的失败，避免直接抛异常打断整轮签到。
            try:
                return response.json()
            except (json.JSONDecodeError, ValueError):
                body = response.text.strip()
                if len(body) > 500:
                    body = f"{body[:500]}..."
                if not body:
                    body = "<empty>"
                self.log(
                    f"{step_name} 返回了非 JSON 响应: HTTP {response.status_code}, body={body}",
                    level="ERROR",
                )
                return None

        api_key = (
            action.two_captcha_api_key or os.environ.get("TWOCAPTCHA_API_KEY") or ""
        )
        if not api_key:
            self.log(
                "WebAppApiCheckinAction 需要 2captcha API Key，"
                "请在 two_captcha_api_key 字段或环境变量 TWOCAPTCHA_API_KEY 中配置。",
                level="ERROR",
            )
            return False

        # Step 1: 获取 WebApp URL 与 initData
        # bot_peer 标识：优先用 bot_username，否则用 chat.chat_id
        _bot_target = action.bot_username or chat.chat_id
        browser_url = None
        try:
            if action.webapp_url:
                # 直接提供了 webapp_url，通过 RequestWebView 获取含 initData 的真实 URL
                from pyrogram.raw.functions.messages import RequestWebView as _RWV

                bot_peer = await self.app.resolve_peer(_bot_target)
                auth_result = await self.app.invoke(
                    _RWV(
                        peer=bot_peer,
                        bot=bot_peer,
                        platform="ios",
                        url=action.webapp_url,
                    )
                )
                menu_url = action.webapp_url
                browser_url = auth_result.url or action.webapp_url
                init_data_raw = parse_qs(urlparse(auth_result.url).fragment).get(
                    "tgWebAppData", [""]
                )[0]
            elif action.webapp_trigger_command:
                # 发触发命令，从 Bot 回复的内联键盘中自动提取 WebApp 按钮 URL
                self.log(
                    f"webapp_url 未配置，发送命令 {action.webapp_trigger_command!r} "
                    "等待 Bot 回复内联键盘..."
                )
                sent = await self.send_message(
                    _bot_target, action.webapp_trigger_command
                )
                # 等待 Bot 回复含内联键盘的消息（最多 15s）
                reply_msg = None
                deadline = time.monotonic() + 15
                async for _msg in self.app.get_chat_history(_bot_target, limit=1):
                    pass  # 先触发一次，建立游标
                while time.monotonic() < deadline:
                    await asyncio.sleep(1)
                    async for msg in self.app.get_chat_history(_bot_target, limit=5):
                        if msg.id <= sent.id:
                            break
                        if isinstance(
                            getattr(msg, "reply_markup", None), InlineKeyboardMarkup
                        ):
                            for row in msg.reply_markup.inline_keyboard:
                                for btn in row:
                                    if btn.web_app or btn.url or btn.login_url:
                                        if (
                                            action.webapp_button_text is None
                                            or action.webapp_button_text
                                            in (btn.text or "")
                                        ):
                                            reply_msg = msg
                                            break
                                if reply_msg:
                                    break
                        if reply_msg:
                            break
                    if reply_msg:
                        break

                if reply_msg is None:
                    self.log("未在 Bot 回复中找到含 WebApp 按钮的消息", level="ERROR")
                    return False

                # 找到对应按钮，通过 _get_webview_url_from_button 获取带 initData 的 URL
                target_btn = None
                for row in reply_msg.reply_markup.inline_keyboard:
                    for btn in row:
                        if btn.web_app or btn.url or btn.login_url:
                            if (
                                action.webapp_button_text is None
                                or action.webapp_button_text in (btn.text or "")
                            ):
                                target_btn = btn
                                break
                    if target_btn:
                        break

                raw_btn_url = (
                    (target_btn.web_app.url if target_btn.web_app else None)
                    or target_btn.url
                    or (target_btn.login_url.url if target_btn.login_url else None)
                )
                full_url = await self._get_webview_url_from_button(
                    reply_msg, target_btn
                )
                menu_url = raw_btn_url
                browser_url = full_url or raw_btn_url
                init_data_raw = parse_qs(urlparse(full_url).fragment).get(
                    "tgWebAppData", [""]
                )[0]
                self.log(f"从内联键盘自动获取 webapp_url: {menu_url}")
            else:
                # 从 Bot 菜单按钮自动获取 WebApp URL
                menu_url, init_data_raw = await self._get_webapp_init_data(_bot_target)
                browser_url = menu_url
        except Exception as e:
            self.log(f"获取 WebApp initData 失败: {e}", level="ERROR")
            return False

        if not menu_url or not init_data_raw:
            self.log("未能获取 WebApp initData", level="ERROR")
            return False

        # parse_qs 返回的 tgWebAppData 仍是 URL 编码字符串，需再解码一次
        init_data = unquote(init_data_raw)

        if action.api_base_url:
            api_base = action.api_base_url.rstrip("/")
        else:
            p = urlparse(menu_url)
            api_base = f"{p.scheme}://{p.netloc}"

        me = await self.app.get_me()
        telegram_id = me.id
        self.log(f"initData 获取成功，telegramId={telegram_id}，api_base={api_base}")

        # 公共请求头交给浏览器指纹补全，这里只保留业务强依赖头，降低指纹冲突概率。
        headers = {
            "Content-Type": "application/json",
            "Origin": api_base,
            "Referer": f"{api_base}/",
        }
        if action.extra_headers:
            headers.update(action.extra_headers)
        session_kwargs = {
            "timeout": 20,
            "headers": headers,
            "impersonate": "chrome",
            "default_headers": True,
        }
        proxy_url = proxy_to_url(self._proxy)
        if proxy_url:
            session_kwargs["proxy"] = proxy_url

        async with curl_requests.AsyncSession(**session_kwargs) as http:
            # Step 2: auth -> JWT
            ar = await http.post(
                f"{api_base}{action.auth_endpoint}",
                json={
                    action.auth_telegram_id_field: telegram_id,
                    action.auth_init_data_field: init_data,
                },
            )
            ad = _parse_json_response(ar, "Auth 接口")
            if ad is None:
                if browser_url:
                    return await self._webapp_api_checkin_via_playwright(
                        action=action,
                        browser_url=browser_url,
                        api_base=api_base,
                        init_data=init_data,
                        telegram_id=telegram_id,
                        headers=headers,
                    )
                return False
            jwt_token = _nested(ad, action.auth_token_path)
            if not jwt_token or not ad.get("success"):
                self.log(f"Auth 失败: HTTP {ar.status_code} {ad}", level="ERROR")
                return False
            self.log("Auth 成功，JWT 已获取")

            # Step 3: 检查今日签到状态（可选）
            if action.status_endpoint:
                sr = await http.get(
                    f"{api_base}{action.status_endpoint}",
                    headers={"Authorization": f"Bearer {jwt_token}"},
                )
                sd = _parse_json_response(sr, "签到状态接口")
                if sd is None:
                    return False
                if _nested(sd, action.status_already_checked_path):
                    self.log("今日已签到，跳过")
                    await self._send_bark_notification(
                        action, "签到通知", "今日已签到，跳过"
                    )
                    return True

            # Step 4: 获取 Turnstile sitekey（可配置或自动从接口获取）
            sitekey = action.turnstile_sitekey
            if not sitekey:
                try:
                    vc = await http.get(
                        f"{api_base}{action.verification_config_endpoint}"
                    )
                    vcd = _parse_json_response(vc, "验证配置接口")
                    if vcd is None:
                        vcd = {}
                    ci_vc = vcd.get("checkin") or {}
                    sitekey = ci_vc.get("siteKey") or ci_vc.get("sitekey")
                except Exception as e:
                    self.log(f"获取验证配置失败: {e}", level="WARNING")

        # Step 5: 2captcha 解 Turnstile（含重试）
        verification_token = None
        if sitekey:
            page_url = menu_url.split("?")[0].split("#")[0]
            for attempt in range(1, action.turnstile_max_attempts + 1):
                self.log(
                    f"[2captcha] 第 {attempt}/{action.turnstile_max_attempts} 次尝试解 Turnstile..."
                )
                captcha_session_kwargs = {
                    "timeout": 30,
                    "impersonate": "chrome",
                    "default_headers": True,
                }
                if proxy_url:
                    captcha_session_kwargs["proxy"] = proxy_url
                async with curl_requests.AsyncSession(**captcha_session_kwargs) as cap:
                    cr = await cap.post(
                        "https://api.2captcha.com/createTask",
                        json={
                            "clientKey": api_key,
                            "task": {
                                "type": "TurnstileTaskProxyless",
                                "websiteURL": page_url,
                                "websiteKey": sitekey,
                            },
                        },
                    )
                    crd = cr.json()
                    if crd.get("errorId") != 0:
                        self.log(f"[2captcha] 提交失败: {crd}", level="WARNING")
                        continue
                    task_id = crd["taskId"]
                    self.log(f"[2captcha] 任务 ID: {task_id}")
                    await asyncio.sleep(8)
                    deadline = time.monotonic() + action.turnstile_single_timeout
                    solved = False
                    while time.monotonic() < deadline:
                        rr = await cap.post(
                            "https://api.2captcha.com/getTaskResult",
                            json={"clientKey": api_key, "taskId": task_id},
                        )
                        rrd = rr.json()
                        if rrd.get("errorId", 0) != 0:
                            self.log(
                                f"[2captcha] {rrd.get('errorCode')} — 重试",
                                level="WARNING",
                            )
                            break
                        if rrd.get("status") == "ready":
                            verification_token = rrd["solution"]["token"]
                            self.log("[2captcha] Turnstile token 获取成功")
                            solved = True
                            break
                        await asyncio.sleep(action.turnstile_poll_interval)
                    if solved:
                        break
            if not verification_token:
                self.log(
                    f"[2captcha] {action.turnstile_max_attempts} 次尝试后未解出 Turnstile，"
                    "尝试不带 token 签到",
                    level="WARNING",
                )
        else:
            self.log("未获取 Turnstile sitekey，尝试不带 token 签到", level="WARNING")

        # Step 6: 执行签到
        body: dict = {}
        if verification_token:
            body[action.checkin_token_field] = verification_token

        async with curl_requests.AsyncSession(**session_kwargs) as http:
            ci = await http.post(
                f"{api_base}{action.checkin_endpoint}",
                json=body,
                headers={"Authorization": f"Bearer {jwt_token}"},
            )
            cid = _parse_json_response(ci, "签到接口")
            if cid is None:
                await self._send_bark_notification(
                    action,
                    "签到失败",
                    f"签到接口返回了非 JSON 响应: HTTP {ci.status_code}",
                )
                return False
            ok = cid.get(action.success_key) == action.success_value
            msg = cid.get(action.message_key, "") if action.message_key else ""
            amt = cid.get(action.amount_key, "") if action.amount_key else ""
            unit = (
                cid.get(action.currency_unit_key, "")
                if action.currency_unit_key
                else ""
            )
            balance = cid.get(action.balance_key, "") if action.balance_key else ""
            if ok:
                # 格式化为：签到成功！+1.28 STARRY（余额: 5.50 STARRY）
                reward_str = f"+{amt} {unit}".strip() if amt else ""
                balance_str = f"{balance} {unit}".strip() if balance else ""
                success_text = "签到成功！"
                if reward_str:
                    success_text += f" {reward_str}"
                if balance_str:
                    success_text += f"（余额: {balance_str}）"
                if msg and msg not in success_text:
                    success_text += f" — {msg}"
                self.log(success_text)
                await self._send_bark_notification(action, "签到通知", success_text)
                return True
            fail_text = f"签到接口返回失败: HTTP {ci.status_code} {cid}"
            self.log(fail_text, level="ERROR")
            await self._send_bark_notification(action, "签到失败", fail_text)
            return False

    async def _tgbot_checkin_with_renew(
        self, chat: SignChatV3, action: TgBotCheckinWithRenewAction
    ) -> bool:
        """Bot 内纯按钮签到 + 条件续期。

        流程：点个人中心 → 读余额/天数 → 点签到 → 再刷新余额 → 按需续期。
        """
        import re as _re

        chat_id = chat.chat_id
        route_key = self.get_runtime_route_key(chat)

        def _get_latest_message() -> Optional[Message]:
            """获取当前 route_key 下最新的 bot 消息"""
            msgs = self.context.chat_messages.get(route_key, {})
            for msg in reversed(list(msgs.values())):
                if msg and (msg.text or msg.caption):
                    return msg
            return None

        async def _wait_new_message_or_edit(
            prev_id: Optional[int],
            prev_text: str,
            timeout: float = 8.0,
        ) -> Optional[Message]:
            """等待收到新消息，或原消息被编辑（内容变化）。

            许多 Telegram Bot 点击 inline 按钮后编辑原消息而不是发新消息，
            此函数同时支持这两种响应方式。
            """
            start = time.perf_counter()
            while time.perf_counter() - start < timeout:
                await asyncio.sleep(0.3)
                msg = _get_latest_message()
                if not msg:
                    continue
                if msg.id != prev_id:
                    return msg  # 收到新消息
                # 同 ID 但内容变化 → 原消息被编辑
                cur_text = msg.text or msg.caption or ""
                if cur_text != prev_text:
                    return msg
            return None

        def _extract_int(text: str, pattern: str) -> Optional[int]:
            m = _re.search(pattern, text)
            return int(m.group(1)) if m else None

        def _click_btn(msg: Message, btn_text: str) -> Optional[InlineKeyboardButton]:
            """在消息中查找包含 btn_text 的按钮"""
            if not msg or not isinstance(
                getattr(msg, "reply_markup", None), InlineKeyboardMarkup
            ):
                return None
            for row in msg.reply_markup.inline_keyboard:
                for btn in row:
                    if btn.text and btn_text in btn.text and btn.callback_data:
                        return btn
            return None

        async def _do_click(msg: Message, btn_text: str) -> Optional[Message]:
            """点击按钮并等待 Bot 响应（新消息或编辑原消息）；返回响应消息，失败返回 None"""
            btn = _click_btn(msg, btn_text)
            if not btn:
                self.log(f"未找到按钮「{btn_text}」", level="WARNING")
                return None
            self.log(f"点击按钮: {btn.text}")
            prev_msg = _get_latest_message()
            prev_id = prev_msg.id if prev_msg else None
            prev_text = (prev_msg.text or prev_msg.caption or "") if prev_msg else ""
            await self.request_callback_answer(
                self.app, chat_id, msg.id, btn.callback_data
            )
            new_msg = await _wait_new_message_or_edit(prev_id, prev_text)
            if not new_msg:
                self.log(f"点击「{btn_text}」后未收到回复", level="WARNING")
            return new_msg

        async def _send_bark(
            title: str, body: str, renew_related: bool = False
        ) -> None:
            """发送 Bark 通知。renew_related=True 表示续期相关事件，受 bark_notify_level 控制。"""
            if not action.bark_enabled:
                return
            if action.bark_notify_level == "renew_only" and not renew_related:
                return
            bark_url = os.environ.get("BARK_URL")
            if not bark_url:
                self.log("未配置Bark URL（环境变量BARK_URL）", level="WARNING")
                return
            await bark_send(
                bark_url=bark_url,
                title=title,
                body=body,
                sound=os.environ.get("BARK_SOUND"),
                group=os.environ.get("BARK_GROUP"),
            )

        self.context.waiter.add(route_key)

        # 等待主菜单消息就绪（由前置 SendTextAction /start 触发）
        start = time.perf_counter()
        main_menu_msg = None
        while time.perf_counter() - start < 8.0:
            await asyncio.sleep(0.3)
            main_menu_msg = _get_latest_message()
            if main_menu_msg:
                break
        if not main_menu_msg:
            self.log("未收到 bot 主菜单消息", level="WARNING")
            self.context.waiter.sub(route_key)
            return False

        # 1. 点「个人中心」读取余额和剩余天数
        profile_msg = await _do_click(main_menu_msg, action.profile_btn_text)
        if not profile_msg:
            self.context.waiter.sub(route_key)
            return False

        text = profile_msg.text or profile_msg.caption or ""
        balance = _extract_int(text, action.balance_regex)
        days_left = _extract_int(text, action.days_regex)
        self.log(f"个人中心 — 余额: {balance} 积分，剩余天数: {days_left} 天")

        # 2. 点「签到」按钮
        checkin_msg = await _do_click(profile_msg, action.checkin_btn_text)
        if not checkin_msg:
            self.context.waiter.sub(route_key)
            return False

        checkin_text = checkin_msg.text or checkin_msg.caption or ""
        if action.already_signed_text in checkin_text:
            self.log("今日已签到，跳过")
            already_signed = True
        else:
            self.log(f"签到完成: {checkin_text[:80]}")
            already_signed = False

        # 3. 再次刷新余额（点「主菜单」按钮，再点「个人中心」）
        back_btn_text = "主菜单"
        back_msg = await _do_click(checkin_msg, back_btn_text)
        profile_msg2 = None
        if back_msg:
            profile_msg2 = await _do_click(back_msg, action.profile_btn_text)
            if profile_msg2:
                text2 = profile_msg2.text or profile_msg2.caption or ""
                balance = _extract_int(text2, action.balance_regex) or balance
                days_left = _extract_int(text2, action.days_regex) or days_left
                self.log(f"刷新后 — 余额: {balance} 积分，剩余天数: {days_left} 天")

        # 签到成功时通知（已签到则静默）
        if not already_signed:
            await _send_bark(
                f"Bot签到成功 - {chat_id}",
                f"签到成功\n余额: {balance} 积分  剩余: {days_left} 天",
            )

        # 4. 条件续期
        should_renew = (
            action.auto_renew_threshold_days is not None
            and days_left is not None
            and balance is not None
            and days_left <= action.auto_renew_threshold_days
            and balance >= action.renew_cost
        )
        # 余额不足但到续期阈值时通知
        low_balance = (
            action.auto_renew_threshold_days is not None
            and days_left is not None
            and balance is not None
            and days_left <= action.auto_renew_threshold_days
            and balance < action.renew_cost
        )
        if should_renew:
            self.log(
                f"剩余 {days_left} 天 ≤ 阈值 {action.auto_renew_threshold_days}，"
                f"余额 {balance} ≥ {action.renew_cost}，尝试续期..."
            )
            # 续期入口在个人中心消息里
            renew_menu_msg = profile_msg2 if profile_msg2 else profile_msg
            goto_renew_msg = await _do_click(renew_menu_msg, action.renew_btn_text)
            if goto_renew_msg:
                confirm_msg = await _do_click(
                    goto_renew_msg, action.renew_confirm_btn_text
                )
                if confirm_msg:
                    result_text = confirm_msg.text or confirm_msg.caption or ""
                    self.log(f"续期结果: {result_text[:100]}")
                    await _send_bark(
                        f"Bot续期成功 - {chat_id}",
                        f"续期成功\n{result_text[:100]}",
                        renew_related=True,
                    )
                else:
                    self.log("未找到续期确认按钮", level="WARNING")
                    await _send_bark(
                        f"Bot续期失败 - {chat_id}",
                        f"未找到续期确认按钮「{action.renew_confirm_btn_text}」",
                        renew_related=True,
                    )
            else:
                self.log("未找到续期入口按钮", level="WARNING")
                await _send_bark(
                    f"Bot续期失败 - {chat_id}",
                    f"未找到续期入口按钮「{action.renew_btn_text}」",
                    renew_related=True,
                )
        elif low_balance:
            self.log(
                f"余额不足，无法续期 — 剩余 {days_left} 天，余额 {balance} 积分（需 {action.renew_cost}）",
                level="WARNING",
            )
            await _send_bark(
                f"Bot余额不足 - {chat_id}",
                f"剩余 {days_left} 天，但余额仅 {balance} 积分，需 {action.renew_cost} 积分续期",
                renew_related=True,
            )
        elif action.auto_renew_threshold_days is not None:
            self.log(f"无需续期 — 剩余 {days_left} 天，余额 {balance} 积分")

        self.context.waiter.sub(route_key)
        return True

    async def wait_for(self, chat: SignChatV3, action: ActionT, timeout=10):
        if isinstance(action, SendTextAction):
            return await self.send_message(
                chat.chat_id,
                action.text,
                chat.delete_after,
                message_thread_id=chat.message_thread_id,
            )
        elif isinstance(action, SendDiceAction):
            return await self.send_dice(
                chat.chat_id,
                action.dice,
                chat.delete_after,
                message_thread_id=chat.message_thread_id,
            )
        elif isinstance(action, WebViewCheckinAction):
            return await self._webview_checkin(action)
        elif isinstance(action, SessionPanelCheckinAction):
            return await self._session_panel_checkin(action)
        elif isinstance(action, TgBotCheckinWithRenewAction):
            return await self._tgbot_checkin_with_renew(chat, action)
        elif isinstance(action, WebAppApiCheckinAction):
            return await self._webapp_api_checkin(chat, action)

        # 特殊处理GIF验证码场景：需要等待两条消息
        if isinstance(action, ChooseOptionByGifAction):
            return await self._wait_for_gif_action(chat, action, timeout)
        route_key = self.get_runtime_route_key(chat)
        if isinstance(action, ClickKeyboardByTextAction):
            pending_message = await self._find_recent_keyboard_message(
                chat, action.text
            )
            if pending_message is not None:
                self.context.waiting_message = pending_message
                ok = await self._click_keyboard_by_text(action, pending_message)
                self.context.waiting_message = None
                if ok:
                    self.context.chat_messages[route_key][pending_message.id] = None
                    return None
        if isinstance(action, OpenWebAppByTextAction):
            pending_message = await self._find_recent_keyboard_message(
                chat, action.text
            )
            if pending_message is not None:
                self.context.waiting_message = pending_message
                ok = await self._open_webapp_by_text(action, pending_message)
                self.context.waiting_message = None
                self.context.chat_messages[route_key][pending_message.id] = None
                if ok:
                    return None
        if isinstance(
            action, (ChooseOptionByImageAction, ChooseOptionByTextAction)
        ) and await self._try_recent_choice(chat, action):
            return None
        self.context.waiter.add(route_key)
        start = time.perf_counter()
        last_message = None
        while time.perf_counter() - start < timeout:
            await asyncio.sleep(0.3)
            messages_dict = self.context.chat_messages.get(route_key)
            if not messages_dict:
                continue
            messages = [message for message in messages_dict.values() if message]
            if not messages:
                continue
            # 暂无新消息
            if messages[-1] == last_message:
                continue
            last_message = messages[-1]
            for message in messages:
                self.context.waiting_message = message
                ok = False
                if isinstance(action, ClickKeyboardByTextAction):
                    ok = await self._click_keyboard_by_text(action, message)
                elif isinstance(action, OpenWebAppByTextAction):
                    ok = await self._open_webapp_by_text(action, message)
                elif isinstance(action, ReplyByCalculationProblemAction):
                    ok = await self._reply_by_calculation_problem(action, message)
                elif isinstance(action, ChooseOptionByImageAction):
                    ok = await self._choose_option_by_image(action, message, messages)
                elif isinstance(action, ChooseOptionByTextAction):
                    ok = await self._choose_option_by_text(action, message)
                if ok:
                    self.context.waiter.sub(route_key)
                    # 将消息ID对应value置为None，保证收到消息的编辑时消息所处的顺序
                    self.context.chat_messages[route_key][message.id] = None
                    return None
                self.log(f"忽略消息: {readable_message(message)}")
        if (
            last_message is None
            and isinstance(
                action, (ChooseOptionByImageAction, ChooseOptionByTextAction)
            )
            and await self._try_recent_choice(chat, action)
        ):
            # 题面可能在首次回查后才发出，但实时更新仍未到达。
            self.context.waiter.sub(route_key)
            return None
        self.log(f"等待超时: \nchat: \n{chat} \naction: {action}", level="WARNING")
        return None

    async def _wait_for_gif_action(
        self, chat: SignChatV3, action: ChooseOptionByGifAction, timeout=10
    ):
        """
        处理GIF验证码场景：等待按钮消息和GIF消息，然后执行识别
        验证码失败时返回特殊标记，由上层重新执行整个签到流程
        """
        route_key = self.get_runtime_route_key(chat)
        self.context.waiter.add(route_key)
        start = time.perf_counter()
        button_message = None
        gif_message = None
        processed_ids = set()

        while time.perf_counter() - start < timeout:
            await asyncio.sleep(0.3)
            messages_dict = self.context.chat_messages.get(route_key)
            if not messages_dict:
                continue

            messages = [
                m for m in messages_dict.values() if m and m.id not in processed_ids
            ]

            for message in messages:
                processed_ids.add(message.id)
                self.context.waiting_message = message

                # 检查是否是带按钮的消息
                if message.reply_markup and isinstance(
                    message.reply_markup, InlineKeyboardMarkup
                ):
                    button_message = message
                    self.log(f"检测到按钮消息: {readable_message(message)}")

                # 检查是否是GIF/动图消息
                if message.animation or (
                    message.document
                    and message.document.mime_type
                    and "gif" in message.document.mime_type.lower()
                ):
                    gif_message = message
                    self.log(f"检测到GIF消息: {readable_message(message)}")

                # 如果两者都有，执行识别
                if button_message and gif_message:
                    ok = await self._choose_option_by_gif(
                        action, button_message, gif_message
                    )
                    if ok:
                        self.context.waiter.sub(route_key)
                        self.context.chat_messages[route_key][button_message.id] = None
                        self.context.chat_messages[route_key][gif_message.id] = None
                        return None
                    else:
                        # 识别失败，返回重试标记
                        self.context.waiter.sub(route_key)
                        self.context.chat_messages[route_key].clear()
                        return "RETRY_FLOW"

        self.log(
            f"等待GIF验证码超时: \nchat: \n{chat} \naction: {action}", level="WARNING"
        )
        self.context.waiter.sub(route_key)
        return None

    async def request_callback_answer(
        self,
        client: Client,
        chat_id: Union[int, str],
        message_id: int,
        callback_data: Union[str, bytes],
        **kwargs,
    ):
        try:
            answer = await self._call_telegram_api(
                "messages.GetBotCallbackAnswer",
                lambda: client.request_callback_answer(
                    chat_id,
                    message_id,
                    callback_data=callback_data,
                    **kwargs,
                ),
            )
            msg = getattr(answer, "message", None)
            if msg:
                self.log(f"点击完成，弹窗消息: {msg}")
            else:
                self.log("点击完成")
            return answer
        except (errors.BadRequest, TimeoutError) as e:
            err_text = str(e)
            if "MESSAGE_ID_INVALID" in err_text:
                self.log("按钮对应消息已失效，停止继续点击")
            else:
                self.log(e, level="ERROR")
            return None

    async def schedule_messages(
        self,
        chat_id: Union[int, str],
        text: str,
        crontab: str = None,
        next_times: int = 1,
        random_seconds: int = 0,
        message_thread_id: Optional[int] = None,
    ):
        now = get_now()
        it = croniter(crontab, start_time=now)
        if self.user is None:
            await self.login(print_chat=False)
        results = []
        async with self.app:
            for n in range(next_times):
                next_dt: datetime = it.next(ret_type=datetime) + timedelta(
                    seconds=random.randint(0, random_seconds)
                )
                results.append({"at": next_dt.isoformat(), "text": text})
                await self._call_telegram_api(
                    "messages.SendScheduledMessage",
                    lambda schedule_date=next_dt: self.app.send_message(
                        chat_id,
                        text,
                        schedule_date=schedule_date,
                        message_thread_id=message_thread_id,
                    ),
                )
                await asyncio.sleep(0.1)
                print_to_user(f"已配置次数：{n + 1}")
        self.log(f"已配置定时发送消息，次数{next_times}")
        return results

    async def get_schedule_messages(self, chat_id: Union[int, str]):
        if self.user is None:
            await self.login(print_chat=False)
        async with self.app:
            messages = await self._call_telegram_api(
                "messages.GetScheduledHistory",
                lambda: self.app.get_scheduled_messages(chat_id),
            )
            for message in messages:
                print_to_user(f"{message.date}: {message.text}")


class UserMonitor(BaseUserWorker[MonitorConfig]):
    _workdir = ".monitor"
    _tasks_dir = "monitors"
    cfg_cls = MonitorConfig
    config: MonitorConfig

    def ask_one(self):
        input_ = UserInput()
        chat_id = (input_("Chat ID（登录时最近对话输出中的ID）: ")).strip()
        if not chat_id.startswith("@"):
            chat_id = int(chat_id)
        rules = ["exact", "contains", "regex", "all"]
        while rule := (input_(f"匹配规则({', '.join(rules)}): ") or "exact"):
            if rule in rules:
                break
            print_to_user("不存在的规则, 请重新输入!")
        rule_value = None
        if rule != "all":
            while not (rule_value := input_("规则值（不可为空）: ")):
                print_to_user("不可为空！")
                continue
        from_user_ids = (
            input_(
                "只匹配来自特定用户ID的消息（多个用逗号隔开, 匹配所有用户直接回车）: "
            )
            or None
        )
        always_ignore_me = input_("总是忽略自己发送的消息（y/N）: ").lower() == "y"
        if from_user_ids:
            from_user_ids = [
                i if i.startswith("@") else int(i) for i in from_user_ids.split(",")
            ]
        default_send_text = input_("默认发送文本（不需要则回车）: ") or None
        ai_reply = False
        ai_prompt = None
        use_ai_reply = input_("是否使用AI进行回复(y/N): ") or "n"
        if use_ai_reply.lower() == "y":
            ai_reply = True
            while not (ai_prompt := input_("输入你的提示词（作为`system prompt`）: ")):
                print_to_user("不可为空！")
                continue
            print_to_user(OPENAI_USE_PROMPT)

        send_text_search_regex = None
        if not ai_reply:
            send_text_search_regex = (
                input_("从消息中提取发送文本的正则表达式（不需要则直接回车）: ") or None
            )
        send_text_template = None
        if send_text_search_regex:
            send_text_template = (
                input_(
                    "发送文本模板（可用{extracted}/{group1}/命名分组；不需要则直接回车）: "
                )
                or None
            )

        if (
            default_send_text
            or ai_reply
            or send_text_search_regex
            or send_text_template
        ):
            delete_after = (
                input_(
                    "发送消息后等待N秒进行删除（'0'表示立即删除, 不需要删除直接回车）， N: "
                )
                or None
            )
            if delete_after:
                delete_after = int(delete_after)
            forward_to_chat_id = (
                input_("转发消息到该聊天ID，默认为消息来源：")
            ).strip()
            if forward_to_chat_id:
                if not forward_to_chat_id.startswith("@"):
                    forward_to_chat_id = int(forward_to_chat_id)
            else:
                forward_to_chat_id = None
        else:
            delete_after = None
            forward_to_chat_id = None

        push_via_server_chan = (
            input_("是否通过Server酱推送消息(y/N): ") or "n"
        ).lower() == "y"
        server_chan_send_key = None
        if push_via_server_chan:
            server_chan_send_key = (
                input_(
                    "Server酱的SendKey（不填将从环境变量`SERVER_CHAN_SEND_KEY`读取）: "
                )
                or None
            )

        forward_to_external = (
            input_("是否需要转发到外部（UDP, Http）(y/N): ").lower() == "y"
        )
        external_forwards = None
        if forward_to_external:
            external_forwards = []
            if input_("是否需要转发到UDP(y/N): ").lower() == "y":
                addr = input_("请输入UDP服务器地址和端口（形如`127.0.0.1:1234`）: ")
                host, port = addr.split(":")
                external_forwards.append(
                    {
                        "host": host,
                        "port": int(port),
                    }
                )

            if input_("是否需要转发到Http(y/N): ").lower() == "y":
                url = input_("请输入Http地址（形如`http://127.0.0.1:1234`）: ")
                external_forwards.append(
                    {
                        "url": url,
                    }
                )

        return MatchConfig.model_validate(
            {
                "chat_id": chat_id,
                "rule": rule,
                "rule_value": rule_value,
                "from_user_ids": from_user_ids,
                "always_ignore_me": always_ignore_me,
                "default_send_text": default_send_text,
                "ai_reply": ai_reply,
                "ai_prompt": ai_prompt,
                "send_text_search_regex": send_text_search_regex,
                "send_text_template": send_text_template,
                "delete_after": delete_after,
                "forward_to_chat_id": forward_to_chat_id,
                "push_via_server_chan": push_via_server_chan,
                "server_chan_send_key": server_chan_send_key,
                "external_forwards": external_forwards,
            }
        )

    def ask_for_config(self) -> "MonitorConfig":
        i = 1
        print_to_user(f"开始配置任务<{self.task_name}>")
        print_to_user(
            "聊天chat id和用户user id均同时支持整数id和字符串username, username必须以@开头，如@neo"
        )
        match_cfgs = []
        while True:
            print_to_user(f"\n配置第{i}个监控项")
            try:
                match_cfgs.append(self.ask_one())
            except Exception as e:
                print_to_user(e)
                print_to_user("配置失败")
                i -= 1
            continue_ = input("继续配置？(y/N)：")
            if continue_.strip().lower() != "y":
                break
            i += 1
        config = MonitorConfig(match_cfgs=match_cfgs)
        if config.requires_ai:
            print_to_user(OPENAI_USE_PROMPT)
        return config

    @classmethod
    async def udp_forward(cls, f: UDPForward, message: Message):
        data = str(message).encode("utf-8")
        loop = asyncio.get_running_loop()
        transport, protocol = await loop.create_datagram_endpoint(
            lambda: _UDPProtocol(), remote_addr=(f.host, f.port)
        )
        try:
            transport.sendto(data)
        finally:
            transport.close()

    @classmethod
    async def http_api_callback(cls, f: HttpCallback, message: Message):
        headers = f.headers or {}
        headers.update({"Content-Type": "application/json"})
        content = str(message).encode("utf-8")
        async with httpx.AsyncClient() as client:
            await client.post(
                str(f.url),
                content=content,
                headers=headers,
                timeout=10,
            )

    async def forward_to_external(self, match_cfg: MatchConfig, message: Message):
        if not match_cfg.external_forwards:
            return
        for forward in match_cfg.external_forwards:
            self.log(f"转发消息至{forward}")
            if isinstance(forward, UDPForward):
                asyncio.create_task(
                    self.udp_forward(
                        forward,
                        message,
                    )
                )
            elif isinstance(forward, HttpCallback):
                asyncio.create_task(
                    self.http_api_callback(
                        forward,
                        message,
                    )
                )

    async def on_message(self, client, message: Message):
        for match_cfg in self.config.match_cfgs:
            if not match_cfg.match(message):
                continue
            self.log(f"匹配到监控项：{match_cfg}")
            await self.forward_to_external(match_cfg, message)
            try:
                send_text = await self.get_send_text(match_cfg, message)
                if not send_text:
                    self.log("发送内容为空", level="WARNING")
                else:
                    forward_to_chat_id = match_cfg.forward_to_chat_id or message.chat.id
                    self.log(f"发送文本：{send_text}至{forward_to_chat_id}")
                    await self.send_message(
                        forward_to_chat_id,
                        send_text,
                        delete_after=match_cfg.delete_after,
                    )

                if match_cfg.push_via_server_chan:
                    server_chan_send_key = (
                        match_cfg.server_chan_send_key
                        or os.environ.get("SERVER_CHAN_SEND_KEY")
                    )
                    if not server_chan_send_key:
                        self.log("未配置Server酱的SendKey", level="WARNING")
                    else:
                        await sc_send(
                            server_chan_send_key,
                            f"匹配到监控项：{match_cfg.chat_id}",
                            f"消息内容为:\n\n{message.text}",
                        )
            except (IndexError, ValueError) as e:
                logger.exception(e)

    async def get_send_text(self, match_cfg: MatchConfig, message: Message) -> str:
        send_text = match_cfg.get_send_text(message.text)
        if match_cfg.ai_reply and match_cfg.ai_prompt:
            send_text = await self.get_ai_tools().get_reply(
                match_cfg.ai_prompt,
                message.text,
            )
        return send_text

    async def run(self, num_of_dialogs=20, folder: Optional[str] = None):
        if self.user is None:
            await self.login(num_of_dialogs, print_chat=True, folder=folder)

        cfg = self.load_config(self.cfg_cls)
        if cfg.requires_ai:
            self.ensure_ai_cfg()

        self.app.add_handler(
            MessageHandler(self.on_message, filters.text & filters.chat(cfg.chat_ids)),
        )
        async with self.app:
            self.log("开始监控...")
            await idle()


class _UDPProtocol(asyncio.DatagramProtocol):
    """内部使用的UDP协议处理类"""

    def __init__(self):
        self.transport = None

    def connection_made(self, transport):
        self.transport = transport

    def datagram_received(self, data, addr):
        pass  # 不需要处理接收的数据

    def error_received(self, exc):
        print(f"UDP error received: {exc}")
