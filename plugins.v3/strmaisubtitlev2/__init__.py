#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STRM AI 字幕（MoviePilot V3 插件 · 容器内部署版）

扫描本地目录里的 .strm 文件，读取其中的直链（http/https），用 ffmpeg 边读边只抽
音轨（视频本体不落盘），再用宿主容器内已安装的 faster-whisper 转录成 SRT，写到与
strm 同名的 .srt，供 Emby/Jellyfin 自动挂载。

与 AutoSubv3 等"本地视频 ASR"插件互补：本插件专门处理 strm 直链场景。

设计要点
--------
* 直接在 MoviePilot 宿主进程内调用 faster-whisper / ffmpeg，复用容器已有依赖，
  不需要外部 venv，不污染依赖图。
* 转录是重 CPU/GPU 任务，放在独立后台线程里串行执行，避免阻塞 MoviePilot 事件循环。
* 模型只加载一次并缓存复用；临时音频目录、模型缓存目录均可配置到有空间的位置。
* 触发方式：定时服务（CronTrigger）+ 远程命令 /strm字幕。
"""

import threading
from pathlib import Path
from typing import Any, Optional

from app.plugins import _PluginBase
from app.schemas.types import EventType

# V3 稳定 SDK 入口；兼容早期 V3 宿主
try:
    from app.sdk.events import Event, eventmanager
    from app.sdk.logging import logger
except ImportError:  # pragma: no cover - 宿主兼容层
    from app.core.event import Event, eventmanager  # type: ignore
    from app.log import logger  # type: ignore

try:
    from apscheduler.triggers.cron import CronTrigger
except ImportError:  # pragma: no cover
    CronTrigger = None  # type: ignore

# core 模块与 __init__.py 同目录；按宿主插件加载方式兼容点号/顶层导入
try:
    from . import core
except ImportError:  # pragma: no cover
    import core  # type: ignore

STRM_SUFFIX = ".strm"
MODELS = ["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"]


class StrmAiSubtitleV2(_PluginBase):
    """扫描 strm 直链并生成 AI 字幕的 MoviePilot V3 插件。"""

    plugin_name = "STRM AI 字幕"
    plugin_desc = "扫描 strm 直链，ffmpeg 边读边抽音轨 + faster-whisper 转录生成 SRT，视频本体不落盘"
    plugin_icon = "Moviepilot_A.png"
    plugin_version = "2.0.0"
    plugin_author = "zero"
    author_url = ""
    plugin_config_prefix = "strmaisubtitlev2_"
    plugin_order = 50
    auth_level = 1

    # ---- 配置项 ----
    _enabled = False
    _strm_dir: str = ""
    _ffmpeg_path: str = ""
    _ffmpeg_args: str = ""
    _model: str = "base"
    _language: str = "zh"
    _auto_detect: bool = False
    _device: str = "cpu"
    _overwrite: bool = False
    _temp_dir: str = ""
    _hf_home: str = ""
    _cron: str = "0 3 * * *"
    _timeout: int = 0

    def __init__(self) -> None:
        super().__init__()
        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._running = False
        self._last_summary: str = "尚未运行"
        self._model_cache = None  # 复用加载好的 WhisperModel

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def init_plugin(self, config: dict | None = None) -> None:
        """读取配置并建立本次运行状态；宿主允许重复调用。"""
        config = config or {}
        self._enabled = bool(config.get("enabled"))
        self._strm_dir = str(config.get("strm_dir") or "").strip()
        self._ffmpeg_path = str(config.get("ffmpeg_path") or "").strip()
        self._ffmpeg_args = str(config.get("ffmpeg_args") or "").strip()
        self._model = str(config.get("model") or "base").strip()
        self._language = str(config.get("language") or "zh").strip()
        self._auto_detect = bool(config.get("auto_detect"))
        self._device = str(config.get("device") or "cpu").strip()
        self._overwrite = bool(config.get("overwrite"))
        self._temp_dir = str(config.get("temp_dir") or "").strip()
        self._hf_home = str(config.get("hf_home") or "").strip()
        self._cron = str(config.get("cron") or "0 3 * * *").strip()
        try:
            self._timeout = int(config.get("timeout") or 0)
        except (TypeError, ValueError):
            self._timeout = 0

    def get_state(self) -> bool:
        return self._enabled

    @staticmethod
    def get_api() -> list[dict[str, Any]]:
        return []

    def stop_service(self) -> None:
        """停用/重载时请求停止后台任务。"""
        self._stop_event.set()

    # ------------------------------------------------------------------
    # 配置页 / 详情页
    # ------------------------------------------------------------------
    def get_form(self) -> tuple[list[dict], dict[str, Any]]:
        return [
            {
                "component": "VForm",
                "content": [
                    {"component": "VSwitch", "props": {"model": "enabled", "label": "启用插件"}},
                    {
                        "component": "VTextField",
                        "props": {
                            "model": "strm_dir",
                            "label": "STRM 根目录（递归扫描）",
                            "hint": "容器内路径，例如 /downloads/115/strm/115网盘/小姐姐/欧美",
                        },
                    },
                    {
                        "component": "VTextField",
                        "props": {
                            "model": "ffmpeg_path",
                            "label": "ffmpeg 路径",
                            "hint": "留空则从 PATH 查找；容器里通常直接有 ffmpeg",
                        },
                    },
                    {
                        "component": "VTextField",
                        "props": {
                            "model": "ffmpeg_args",
                            "label": "ffmpeg 输入侧额外参数（可选）",
                            "hint": "放在 -i 之前，例如 -headers Referer:xxx；一般留空",
                        },
                    },
                    {
                        "component": "VSelect",
                        "props": {"model": "model", "label": "Whisper 模型", "items": MODELS},
                    },
                    {
                        "component": "VTextField",
                        "props": {"model": "language", "label": "识别语言", "hint": "默认 zh"},
                    },
                    {"component": "VSwitch", "props": {"model": "auto_detect", "label": "自动检测语言"}},
                    {
                        "component": "VSelect",
                        "props": {"model": "device", "label": "推理设备", "items": ["cpu", "cuda"]},
                    },
                    {
                        "component": "VTextField",
                        "props": {
                            "model": "temp_dir",
                            "label": "临时音频目录",
                            "hint": "容器内可写目录，例如 /config/temp；留空用系统临时目录",
                        },
                    },
                    {
                        "component": "VTextField",
                        "props": {
                            "model": "hf_home",
                            "label": "模型缓存目录",
                            "hint": "留空用默认缓存；复用 AutoSubv3 已下载的模型可填其缓存路径",
                        },
                    },
                    {
                        "component": "VTextField",
                        "props": {
                            "model": "cron",
                            "label": "定时扫描 Cron",
                            "hint": "5 段 cron，默认 0 3 * * * 即每天 03:00",
                        },
                    },
                    {
                        "component": "VTextField",
                        "props": {
                            "model": "timeout",
                            "label": "单个视频超时（秒）",
                            "hint": "0 不限；长片建议 3600",
                        },
                    },
                    {"component": "VSwitch", "props": {"model": "overwrite", "label": "覆盖已存在的 SRT"}},
                ],
            }
        ], {
            "enabled": False,
            "strm_dir": "",
            "ffmpeg_path": "",
            "ffmpeg_args": "",
            "model": "base",
            "language": "zh",
            "auto_detect": False,
            "device": "cpu",
            "temp_dir": "",
            "hf_home": "",
            "cron": "0 3 * * *",
            "timeout": 0,
            "overwrite": False,
        }

    def get_page(self) -> list[dict]:
        return [
            {
                "component": "VCard",
                "props": {"variant": "tonal"},
                "content": [
                    {
                        "component": "VCardTitle",
                        "props": {},
                        "content": [{"component": "VChip", "props": {"text": "运行状态"}}],
                    },
                    {
                        "component": "VCardText",
                        "props": {},
                        "content": [
                            {
                                "component": "VAlert",
                                "props": {"type": "info", "variant": "tonal", "text": self._last_summary},
                            }
                        ],
                    },
                ],
            },
            {
                "component": "VAlert",
                "props": {
                    "type": "warning",
                    "variant": "tonal",
                    "text": "手动执行发送命令 /strm字幕。字幕写到与 strm 同名的 .srt；已有字幕默认跳过。",
                },
            },
        ]

    # ------------------------------------------------------------------
    # 命令 / 定时服务
    # ------------------------------------------------------------------
    @staticmethod
    def get_command() -> list[dict[str, Any]]:
        return [
            {
                "cmd": "/strm字幕",
                "event": EventType.PluginAction,
                "desc": "扫描 strm 目录生成 AI 字幕",
                "category": "插件命令",
                "data": {"action": "strm_ai_subtitle_v2_run"},
            }
        ]

    @eventmanager.register(EventType.PluginAction)
    def run_command(self, event: Event) -> None:
        data = event.event_data or {}
        if data.get("action") != "strm_ai_subtitle_v2_run":
            return
        if not self.get_state():
            self._post("STRM AI 字幕", "插件未启用，请先在配置页启用")
            return
        self.start_scan()

    def get_service(self) -> list[dict[str, Any]]:
        if not self.get_state() or CronTrigger is None:
            return []
        try:
            trigger = CronTrigger.from_crontab(self._cron)
        except Exception:  # noqa: BLE001
            logger.warning(f"STRM AI 字幕：cron 无效 {self._cron!r}，使用默认")
            trigger = CronTrigger.from_crontab("0 3 * * *")
        return [
            {
                "id": "StrmAiSubtitleV2.Scan",
                "name": "STRM AI 字幕定时扫描",
                "trigger": trigger,
                "func": self.scan_task,
                "kwargs": {},
            }
        ]

    # ------------------------------------------------------------------
    # 扫描与转录
    # ------------------------------------------------------------------
    def scan_task(self) -> None:
        if self.get_state():
            self.start_scan()

    def start_scan(self) -> None:
        """在后台线程发起一次扫描，避免阻塞事件循环。"""
        with self._state_lock:
            if self._running:
                logger.info("STRM AI 字幕：上一轮仍在执行，跳过本次触发")
                return
            self._running = True
            self._stop_event.clear()
        thread = threading.Thread(target=self._scan_worker, daemon=True, name="strm-ai-subtitle")
        self._worker_thread = thread
        thread.start()

    def _scan_worker(self) -> None:
        ok = fail = skip = 0
        errors: list[str] = []
        try:
            jobs = self._collect_jobs()
            if not jobs:
                self._last_summary = "未发现可处理的 strm 文件"
                logger.info(f"STRM AI 字幕：{self._last_summary}")
                return

            ffmpeg = core.resolve_ffmpeg(self._ffmpeg_path)
            if self._model_cache is None:
                self._last_summary = f"加载模型 {self._model}（首次会下载），共 {len(jobs)} 个 strm ..."
                logger.info(f"STRM AI 字幕：{self._last_summary}")
                self._model_cache = core.load_model(self._model, self._device, self._hf_home)

            for index, (strm_file, url) in enumerate(jobs, 1):
                if self._stop_event.is_set():
                    self._last_summary = f"已请求停止；完成 {ok} 成功 / {fail} 失败 / {skip} 跳过"
                    break
                out = strm_file.with_suffix(".srt")
                if out.exists() and not self._overwrite:
                    skip += 1
                    continue
                try:
                    lang, count = core.generate_srt(
                        model=self._model_cache,
                        ffmpeg=ffmpeg,
                        source=url,
                        output=out,
                        ffmpeg_args=self._ffmpeg_args,
                        language=self._language,
                        auto_detect=self._auto_detect,
                        temp_dir=self._temp_dir,
                        timeout=self._timeout,
                        stop_event=self._stop_event,
                    )
                    ok += 1
                    logger.info(
                        f"STRM AI 字幕：[{index}/{len(jobs)}] {strm_file.name} "
                        f"完成（语言={lang}, {count} 段）"
                    )
                except InterruptedError:
                    self._last_summary = f"已请求停止；完成 {ok} 成功 / {fail} 失败 / {skip} 跳过"
                    break
                except Exception as e:  # noqa: BLE001
                    fail += 1
                    errors.append(f"{strm_file.name}: {e}")
                    logger.warning(f"STRM AI 字幕：处理 {strm_file.name} 失败：{e}")

            detail = f"；失败示例：{errors[0]}" if errors else ""
            self._last_summary = f"完成：成功 {ok}，失败 {fail}，跳过 {skip}{detail}"
            logger.info(f"STRM AI 字幕：{self._last_summary}")
            self._post("STRM AI 字幕", self._last_summary)
        except Exception as e:  # noqa: BLE001
            self._last_summary = f"扫描失败：{e}"
            logger.error(f"STRM AI 字幕：{self._last_summary}")
            self._post("STRM AI 字幕", self._last_summary)
        finally:
            with self._state_lock:
                self._running = False

    def _collect_jobs(self) -> list[tuple[Path, str]]:
        if not self._strm_dir:
            raise RuntimeError("未配置 STRM 根目录")
        root = Path(self._strm_dir)
        if not root.is_dir():
            raise RuntimeError(f"STRM 根目录不存在：{root}")
        jobs: list[tuple[Path, str]] = []
        for f in sorted(root.rglob(f"*{STRM_SUFFIX}")):
            try:
                first = f.read_text(encoding="utf-8-sig", errors="replace").strip().splitlines()[0].strip()
            except Exception:  # noqa: BLE001
                continue
            if first.lower().startswith(("http://", "https://")):
                jobs.append((f, first))
            else:
                logger.debug(f"STRM AI 字幕：跳过非直链 strm {f.name}")
        return jobs

    def _post(self, title: str, text: str) -> None:
        try:
            self.post_message(title=title, text=text)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"STRM AI 字幕：发送通知失败：{e}")
