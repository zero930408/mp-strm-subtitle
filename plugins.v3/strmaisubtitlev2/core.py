#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STRM AI 字幕 —— 核心转录逻辑（在 MoviePilot 宿主进程内运行）

复用 MoviePilot 容器里已安装的 faster-whisper 与 ffmpeg（不需要外部 venv）。
ffmpeg 把 strm 里的直链当输入，边读边只抽 16kHz 单声道 wav，视频本体不落盘；
再用 faster-whisper 转录成 SRT。

本模块只依赖：Python 标准库 + 宿主环境的 faster-whisper / ffmpeg。
"""

import os
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Optional


def srt_time(t: float) -> str:
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = int(t % 60)
    ms = int((t - int(t)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def resolve_ffmpeg(explicit: str = "") -> str:
    """定位 ffmpeg：优先显式路径，其次 PATH。"""
    candidate = (explicit or "ffmpeg").strip()
    p = Path(candidate)
    if p.is_file():
        return str(p)
    from shutil import which

    found = which(candidate)
    if not found:
        raise RuntimeError(f"找不到 ffmpeg（{candidate}），请确认容器内已安装或填写绝对路径")
    return found


def load_model(model_name: str, device: str, hf_home: str = ""):
    """加载 Whisper 模型（进程内缓存，由调用方复用）。"""
    if hf_home:
        os.environ["HF_HOME"] = hf_home
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(Path(hf_home) / "hub")
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("宿主环境缺少 faster-whisper，请确认 MoviePilot 容器内已安装") from e
    compute = "int8_float32" if device == "cpu" else "float16"
    return WhisperModel(model_name, device=device, compute_type=compute)


def extract_audio(ffmpeg: str, source: str, wav_path: Path, ffmpeg_args: str = "", timeout: int = 0) -> None:
    """从直链 URL 抽 16kHz 单声道 wav；视频本体不落盘。"""
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-nostdin"]
    # 输入侧额外参数（headers / user_agent / ss 等）必须放在 -i 之前
    if ffmpeg_args.strip():
        cmd += ffmpeg_args.strip().split()
    cmd += ["-i", source, "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_path)]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout or None,
    )
    if result.returncode != 0:
        msg = (result.stderr or "").strip()[-800:]
        raise RuntimeError(f"ffmpeg 抽音轨失败: {msg}")


def transcribe(model, wav_path: Path, language: str, auto_detect: bool):
    """转录 wav，返回 (srt文本, 识别语言, 片段数)。"""
    kwargs = {"beam_size": 5, "vad_filter": True}
    kwargs["language"] = None if auto_detect else (language or None)
    segments, info = model.transcribe(str(wav_path), **kwargs)
    lines: list[str] = []
    count = 0
    for i, seg in enumerate(segments, 1):
        text = seg.text.strip().replace("\n", " ")
        if not text:
            continue
        lines.append(str(i))
        lines.append(f"{srt_time(seg.start)} --> {srt_time(seg.end)}")
        lines.append(text)
        lines.append("")
        count += 1
    return "\n".join(lines), getattr(info, "language", "?"), count


def generate_srt(
    *,
    model,
    ffmpeg: str,
    source: str,
    output: Path,
    ffmpeg_args: str = "",
    language: str = "zh",
    auto_detect: bool = False,
    temp_dir: str = "",
    timeout: int = 0,
    stop_event: Optional[threading.Event] = None,
) -> tuple[str, int]:
    """
    处理单条直链：抽音轨 → 转录 → 写 SRT。
    返回 (识别语言, 片段数)。
    """
    if stop_event is not None and stop_event.is_set():
        raise InterruptedError("已请求停止")

    temp_root = temp_dir or None
    if temp_root and not Path(temp_root).is_dir():
        try:
            Path(temp_root).mkdir(parents=True, exist_ok=True)
        except OSError:
            temp_root = None

    with tempfile.TemporaryDirectory(prefix="strm-sub-", dir=temp_root) as tmp:
        wav = Path(tmp) / "audio.wav"
        extract_audio(ffmpeg, source, wav, ffmpeg_args, timeout)
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("已请求停止")
        if not wav.exists() or wav.stat().st_size == 0:
            raise RuntimeError("抽出的音频为空")
        content, lang, count = transcribe(model, wav, language, auto_detect)

    if not content.strip():
        raise RuntimeError("转录结果为空")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content, encoding="utf-8")
    return lang, count
