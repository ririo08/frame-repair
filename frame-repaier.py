from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from time import perf_counter
from tkinter import BooleanVar, Tk, filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText
from typing import Callable

import numpy as np
from tkinterdnd2 import DND_FILES, TkinterDnD


SUPPORTED_CODECS = {"h264", "hevc"}
REPAIR_CONFIDENCE = 0.90
MAX_DUPLICATE_RATIO = 0.15
OVERLAY_GROUP_SIZE = 24
EXTRACTION_BATCH_MAX_FRAMES = 24
EXTRACTION_BATCH_MAX_SECONDS = 30
RIFE_MODEL = "rife-v4.6"
BUNDLED_RIFE = Path(__file__).resolve().parent / "tools" / "rife-ncnn-vulkan" / "rife-ncnn-vulkan.exe"


@dataclass
class ProbeInfo:
    codec: str
    width: int
    height: int
    fps: str
    duration: float
    is_cfr: bool
    is_hdr: bool
    audio: str | None
    pixel_format: str
    frame_count: int | None
    audio_tracks: tuple[str, ...] = ()


@dataclass
class Candidate:
    frame: int
    timestamp: float
    confidence: float


@dataclass
class VideoJob:
    path: Path
    status: str = "待機中"
    probe: ProbeInfo | None = None
    candidates: list[Candidate] = field(default_factory=list)
    error: str | None = None
    output: Path | None = None


def append_daily_log(
    log_directory: Path,
    message: str,
    moment: datetime | None = None,
) -> Path:
    moment = moment or datetime.now()
    log_directory.mkdir(parents=True, exist_ok=True)
    log_path = log_directory / f"{moment:%Y-%m-%d}.log"
    lines = message.splitlines() or [""]
    with log_path.open("a", encoding="utf-8") as stream:
        for line in lines:
            stream.write(f"[{moment:%Y-%m-%d %H:%M:%S}] {line}\n")
    return log_path


def frame_rate(value: str) -> float:
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return 0.0


def probe_video(path: Path) -> ProbeInfo:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            os.fspath(path),
        ],
        capture_output=True,
        check=True,
    )
    data = json.loads(result.stdout)
    video = next(stream for stream in data["streams"] if stream["codec_type"] == "video")
    audio_streams = [
        stream for stream in data["streams"] if stream["codec_type"] == "audio"
    ]
    average_rate = video.get("avg_frame_rate", "0/1")
    real_rate = video.get("r_frame_rate", "0/1")
    transfer = video.get("color_transfer", "")
    duration = video.get("duration", data.get("format", {}).get("duration", 0))
    frame_count = video.get("nb_frames")
    audio_tracks = tuple(
        f'{stream.get("codec_name", "audio").upper()} '
        f'{stream.get("sample_rate", "?")}Hz '
        f'{stream.get("channels", "?")}ch'
        for stream in audio_streams
    )
    audio = audio_tracks[0] if audio_tracks else None

    return ProbeInfo(
        codec=video.get("codec_name", "unknown").lower(),
        width=int(video.get("width", 0)),
        height=int(video.get("height", 0)),
        fps=average_rate,
        duration=float(duration or 0),
        is_cfr=abs(frame_rate(average_rate) - frame_rate(real_rate)) < 0.01,
        is_hdr=transfer in {"smpte2084", "arib-std-b67"},
        audio=audio,
        pixel_format=video.get("pix_fmt", "unknown"),
        frame_count=int(frame_count) if frame_count and frame_count.isdigit() else None,
        audio_tracks=audio_tracks,
    )


def supported(probe: ProbeInfo) -> bool:
    return probe.codec in SUPPORTED_CODECS and probe.is_cfr and not probe.is_hdr


def repair_supported(probe: ProbeInfo) -> bool:
    return supported(probe) and probe.pixel_format in {"yuv420p", "nv12"}


def probe_log_summary(probe: ProbeInfo) -> str:
    return (
        f"codec={probe.codec}, size={probe.width}x{probe.height}, fps={probe.fps}, "
        f"duration={probe.duration:.6f}s, frames={probe.frame_count}, "
        f"pixel_format={probe.pixel_format}, cfr={probe.is_cfr}, hdr={probe.is_hdr}, "
        f"audio_tracks={probe.audio_tracks}"
    )


def difference(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.mean(np.abs(left.astype(np.int16) - right.astype(np.int16)))) / 255.0


def protected_cadence(differences: deque[float]) -> bool:
    duplicate_positions = np.flatnonzero(np.asarray(differences) < 0.004)
    duplicate_ratio = len(duplicate_positions) / len(differences)
    if duplicate_ratio >= 0.75:
        return True
    if duplicate_ratio < 0.35 or len(duplicate_positions) < 3:
        return False
    gaps = np.diff(duplicate_positions)
    return float(np.mean(gaps == 2)) >= 0.70


def read_frame(stream, size: int) -> bytes | None:
    data = bytearray()
    while len(data) < size:
        chunk = stream.read(size - len(data))
        if not chunk:
            return None
        data.extend(chunk)
    return bytes(data)


def gpu_scan_filter(size: str) -> str:
    return f"scale_cuda={size}:interp_algo=bicubic,hwdownload,format=nv12,format=gray"


def gpu_scan_available() -> bool:
    try:
        result = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=320x180,format=nv12",
                "-vf", "hwupload_cuda," + gpu_scan_filter("256:144"),
                "-frames:v", "1", "-f", "null", "-",
            ],
            capture_output=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def scan_duplicates(
    path: Path,
    probe: ProbeInfo,
    scan_width: int = 256,
    progress: Callable[[str], None] | None = None,
    *,
    use_gpu: bool = False,
) -> list[Candidate]:
    if use_gpu and probe.pixel_format in {"yuv420p", "nv12"}:
        candidates = scan_with_ffmpeg(path, probe, scan_width, progress, use_gpu=True)
        if candidates is not None:
            return candidates
        if progress:
            progress("GPU解析に失敗しました。CPUで最初から解析します")

    candidates = scan_with_ffmpeg(path, probe, scan_width, progress, use_gpu=False)
    if candidates is None:
        raise RuntimeError("FFmpegで動画をデコードできませんでした")
    return candidates


def scan_with_ffmpeg(
    path: Path,
    probe: ProbeInfo,
    scan_width: int,
    progress: Callable[[str], None] | None,
    *,
    use_gpu: bool,
) -> list[Candidate] | None:
    scan_height = max(2, round(probe.height * scan_width / probe.width) // 2 * 2)
    frame_size = scan_width * scan_height
    size = f"{scan_width}:{scan_height}"
    input_options = []
    video_filter = f"scale={size},format=gray"
    if use_gpu:
        input_options = ["-xerror", "-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
        video_filter = gpu_scan_filter(size)
    if progress:
        progress("GPU（NVIDIA）で解析します" if use_gpu else "CPUで解析します")
    process = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            *input_options,
            "-i",
            os.fspath(path),
            "-an",
            "-vf",
            video_filter,
            "-f",
            "rawvideo",
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert process.stdout is not None
    # The last 120 frames have 119 adjacent differences.
    differences: deque[float] = deque(maxlen=119)
    previous = None
    candidates: list[Candidate] = []
    number = 0
    fps = max(frame_rate(probe.fps), 1.0)
    total_frames = probe.frame_count or round(probe.duration * fps)
    last_reported = 0

    while raw_frame := read_frame(process.stdout, frame_size):
        current = np.frombuffer(raw_frame, dtype=np.uint8)
        if previous is not None:
            differences.append(difference(previous, current))
        previous = current
        number += 1
        percent = min(100, number * 100 // max(total_frames, 1))
        if progress and percent >= last_reported + 5:
            last_reported = percent // 5 * 5
            progress(f"解析: {last_reported}%")
        if len(differences) < 3:
            continue

        duplicate = differences[-2]
        surrounding_motion = min(differences[-3], differences[-1])
        if (
            duplicate >= 0.004
            or surrounding_motion <= 0
            or duplicate / surrounding_motion > MAX_DUPLICATE_RATIO
        ):
            continue

        if protected_cadence(differences):
            continue

        duplicate_quality = (0.004 - duplicate) / 0.004
        relative_contrast = 1 - duplicate / surrounding_motion
        confidence = min(
            0.999,
            0.85 + duplicate_quality * 0.05 + relative_contrast * 0.10,
        )
        candidates.append(Candidate(number - 2, (number - 2) / fps, confidence))

    process.stdout.close()
    if process.wait() != 0:
        return None
    if progress and last_reported < 100:
        progress("解析: 100%")
    return candidates


def find_rife() -> Path | None:
    if BUNDLED_RIFE.exists():
        return BUNDLED_RIFE
    executable = shutil.which("rife-ncnn-vulkan") or shutil.which("rife-ncnn-vulkan.exe")
    return Path(executable) if executable else None


def extract_rife_inputs(
    source: Path,
    probe: ProbeInfo,
    candidates: list[Candidate],
    temporary_directory: Path,
    progress: Callable[[str], None] | None = None,
) -> dict[int, Path]:
    fps = frame_rate(probe.fps)
    target_frames = sorted(
        {
            frame
            for candidate in candidates
            for frame in (candidate.frame - 1, candidate.frame + 1)
        }
    )
    max_span = max(1, round(fps * EXTRACTION_BATCH_MAX_SECONDS))
    batches: list[list[int]] = []
    for frame in target_frames:
        if (
            not batches
            or len(batches[-1]) >= EXTRACTION_BATCH_MAX_FRAMES
            or frame - batches[-1][0] > max_span
        ):
            batches.append([])
        batches[-1].append(frame)

    extracted: dict[int, Path] = {}
    if progress:
        progress(
            f"補間元フレーム抽出: {len(target_frames)}枚 / "
            f"{len(batches)}バッチ（旧方式なら{len(candidates)}回起動）"
        )
    for batch_index, frames in enumerate(batches, start=1):
        first_frame = frames[0]
        directory = temporary_directory / f"source_batch_{batch_index:05}"
        directory.mkdir()
        pattern = directory / "%04d.png"
        selected = "+".join(f"eq(n\\,{frame - first_frame})" for frame in frames)
        run_checked(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-ss",
                f"{first_frame / fps:.9f}",
                "-i",
                os.fspath(source),
                "-an",
                "-vf",
                f"select='{selected}'",
                "-fps_mode",
                "vfr",
                "-frames:v",
                str(len(frames)),
                "-compression_level",
                "1",
                os.fspath(pattern),
            ]
        )
        outputs = sorted(directory.glob("*.png"))
        if len(outputs) != len(frames):
            raise RuntimeError(
                f"補間元フレームの抽出数が一致しません: "
                f"バッチ={batch_index}, 期待={len(frames)}, 実際={len(outputs)}, "
                f"範囲={frames[0]}-{frames[-1]}"
            )
        extracted.update(zip(frames, outputs))
        if progress and (
            batch_index == 1 or batch_index == len(batches) or batch_index % 5 == 0
        ):
            progress(f"補間元フレーム抽出: {batch_index} / {len(batches)}バッチ")
    return extracted


def interpolate_candidates(
    candidates: list[Candidate],
    extracted_frames: dict[int, Path],
    rife: Path,
    temporary_directory: Path,
    use_uhd_mode: bool,
    progress: Callable[[str], None] | None = None,
) -> dict[int, Path]:
    input_directory = (temporary_directory / "rife_input").resolve()
    output_directory = (temporary_directory / "rife_output").resolve()
    input_directory.mkdir()
    output_directory.mkdir()

    for index, candidate in enumerate(candidates):
        before = input_directory / f"{index * 2 + 1:08}.png"
        after = input_directory / f"{index * 2 + 2:08}.png"
        os.link(extracted_frames[candidate.frame - 1], before)
        os.link(extracted_frames[candidate.frame + 1], after)

    # A single 4K inference already uses about 1.7 GiB of GPU memory.
    jobs = "4:1:4" if use_uhd_mode else "4:4:4"
    command = [
        os.fspath(rife),
        "-v",
        "-i",
        os.fspath(input_directory),
        "-o",
        os.fspath(output_directory),
        "-g",
        "0",
        "-j",
        jobs,
        "-m",
        RIFE_MODEL,
    ]
    pairs = rife == BUNDLED_RIFE
    if pairs:
        command.append("-p")
    if use_uhd_mode:
        command.append("-u")

    total_outputs = len(candidates) if pairs else len(candidates) * 4
    if progress:
        progress(f"RIFE補間開始: {RIFE_MODEL} / GPU 0 / jobs={jobs}")
        progress(
            f"RIFE入出力: 入力{len(candidates) * 2}枚 / "
            f"生成予定{total_outputs}枚 / 採用{len(candidates)}枚 / "
            f"UHD={'ON' if use_uhd_mode else 'OFF'}"
        )

    process = subprocess.Popen(
        command,
        cwd=rife.parent,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert process.stdout is not None
    completed = 0
    output_lines: list[str] = []
    for line in process.stdout:
        output_lines.append(line)
        if not line.rstrip().endswith(" done"):
            continue
        completed += 1
        if progress and (completed == 1 or completed == total_outputs or completed % 10 == 0):
            percent = min(100, completed * 100 // total_outputs)
            progress(f"RIFE補間: {percent}%")
    if process.wait():
        raise RuntimeError("".join(output_lines)[-4000:] or "RIFE補間に失敗しました")

    generated: dict[int, Path] = {}
    wanted = set()
    for index, candidate in enumerate(candidates):
        number = index + 1 if pairs else index * 4 + 2
        output = output_directory / f"{number:08}.png"
        if not output.exists():
            raise RuntimeError(f"RIFEがフレーム {candidate.frame} を生成できませんでした")
        generated[candidate.frame] = output
        wanted.add(output)
    for output in output_directory.iterdir():
        if output not in wanted:
            output.unlink()
    return generated


def available_encoders() -> str:
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, check=True
    )
    return result.stdout


def run_checked(command: list[str], cwd: Path | None = None) -> None:
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    if result.returncode:
        details = (result.stderr or result.stdout or "不明なエラー").strip()
        raise RuntimeError(details[-4000:])


def run_ffmpeg_with_progress(
    command: list[str], duration: float, progress: Callable[[str], None] | None
) -> None:
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert process.stdout is not None and process.stderr is not None
    last_reported = -5
    for line in process.stdout:
        if not line.startswith("out_time_us="):
            continue
        value = line.partition("=")[2].strip()
        if not value.isdigit():
            continue
        microseconds = int(value)
        percent = min(100, int(microseconds / 1_000_000 / duration * 100))
        if progress and percent >= last_reported + 5:
            last_reported = percent // 5 * 5
            progress(f"再エンコード: {last_reported}%")
    error = process.stderr.read().strip()
    if process.wait():
        raise RuntimeError(error[-4000:] or "FFmpegの再エンコードに失敗しました")
    if progress and last_reported < 100:
        progress("再エンコード: 100%")


def encoder_options(codec: str, fast_nvenc: bool = False) -> list[str]:
    encoders = available_encoders()
    preset = "p2" if fast_nvenc else "p4"
    if codec == "hevc" and "hevc_nvenc" in encoders:
        return [
            "-c:v", "hevc_nvenc", "-preset", preset, "-tune", "hq",
            "-rc", "vbr", "-cq", "18", "-b:v", "0", "-tag:v", "hvc1",
        ]
    if codec == "h264" and "h264_nvenc" in encoders:
        return [
            "-c:v", "h264_nvenc", "-preset", preset, "-tune", "hq",
            "-rc", "vbr", "-cq", "18", "-b:v", "0",
        ]
    if codec == "hevc":
        return ["-c:v", "libx265", "-preset", "medium", "-crf", "18", "-tag:v", "hvc1"]
    return ["-c:v", "libx264", "-preset", "medium", "-crf", "18"]


def output_path(source: Path, output: Path, suffix: str) -> Path:
    if output.suffix.lower() == ".mp4" and not output.is_dir():
        if output.exists():
            raise FileExistsError(f"出力ファイルが既に存在します: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        return output
    output_directory = output
    output_directory.mkdir(parents=True, exist_ok=True)
    destination = output_directory / source.name
    if destination.resolve() != source.resolve() and not destination.exists():
        return destination
    destination = output_directory / f"{source.stem}_{suffix}{source.suffix}"
    number = 2
    while destination.exists():
        destination = output_directory / f"{source.stem}_{suffix}_{number}{source.suffix}"
        number += 1
    return destination


def copy_clean_video(source: Path, output_directory: Path) -> Path:
    destination = output_path(source, output_directory, "copy")
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        copied = shutil.copy2(source, Path(temporary) / source.name)
        return copied.rename(destination)


def encode_repaired_video(
    source: Path,
    probe: ProbeInfo,
    overlay_groups: list[tuple[Path, list[int]]],
    destination: Path,
    progress: Callable[[str], None] | None = None,
    *,
    fast_nvenc: bool = False,
) -> None:
    command = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-progress",
        "pipe:1",
        "-nostats",
        "-i",
        os.fspath(source),
    ]
    for manifest, _ in overlay_groups:
        command.extend(["-f", "concat", "-safe", "0", "-i", os.fspath(manifest)])

    filters: list[str] = []
    source_label = "0:v"
    fps = frame_rate(probe.fps)
    for input_index, (_, frames) in enumerate(overlay_groups, start=1):
        overlay_label = f"overlay{input_index}"
        output_label = "video" if input_index == len(overlay_groups) else f"video{input_index}"
        start_time = min(frames) / fps
        enabled_frames = "+".join(f"eq(n\\,{frame})" for frame in frames)
        filters.append(
            f"[{input_index}:v]setpts=PTS+{start_time:.9f}/TB,format=rgba[{overlay_label}]"
        )
        overlay_filter = (
            f"[{source_label}][{overlay_label}]overlay=eof_action=pass:repeatlast=0:"
            f"enable='{enabled_frames}'"
        )
        if output_label == "video":
            overlay_filter += ",tpad=stop_mode=clone:stop=1,format=yuv420p[video]"
        else:
            overlay_filter += f"[{output_label}]"
        filters.append(overlay_filter)
        source_label = output_label
    filter_script = overlay_groups[0][0].parent / "overlay_filters.txt"
    filter_script.write_text(";".join(filters), encoding="utf-8")
    command.extend(["-filter_complex_script", os.fspath(filter_script)])
    command.extend(
        [
            "-map",
            "[video]",
            "-map",
            "0:a?",
            "-map_metadata",
            "0",
            "-map_chapters",
            "0",
            "-c:a",
            "copy",
            "-fps_mode:v",
            "cfr",
            "-r",
            probe.fps,
        ]
    )
    if probe.frame_count:
        command.extend(["-frames:v", str(probe.frame_count)])
    video_encoder = encoder_options(probe.codec, fast_nvenc)
    command.extend(
        [
            *video_encoder,
            "-movflags",
            "+faststart",
            os.fspath(destination),
        ]
    )
    if progress:
        progress(
            f"再エンコード開始: {video_encoder[1]} {video_encoder[3]} / "
            f"オーバーレイ{len(overlay_groups)}グループ / "
            f"フィルター定義{filter_script.stat().st_size}バイト"
        )
    run_ffmpeg_with_progress(command, probe.duration, progress)


def create_overlay_manifests(
    probe: ProbeInfo,
    generated_frames: dict[int, Path],
    temporary_directory: Path,
) -> list[tuple[Path, list[int]]]:
    fps = frame_rate(probe.fps)
    ordered = sorted(generated_frames.items())
    groups: list[tuple[Path, list[int]]] = []
    for group_index, start in enumerate(range(0, len(ordered), OVERLAY_GROUP_SIZE)):
        group = ordered[start : start + OVERLAY_GROUP_SIZE]
        lines = ["ffconcat version 1.0"]

        def add(path: Path, duration: float | None = None) -> None:
            lines.append(f"file '{path.resolve().as_posix()}'")
            lines.append(f"option framerate {probe.fps}")
            if duration is not None:
                lines.append(f"duration {duration:.9f}")

        for (frame_number, generated), next_item in zip(group, group[1:]):
            add(generated, (next_item[0] - frame_number) / fps)
        add(group[-1][1], 1 / fps)
        add(group[-1][1])
        manifest = temporary_directory / f"overlay_{group_index:03}.ffconcat"
        manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
        groups.append((manifest, [frame for frame, _ in group]))
    return groups


def validate_repair(
    source_probe: ProbeInfo,
    destination: Path,
    progress: Callable[[str], None] | None = None,
) -> None:
    output_probe = probe_video(destination)
    fps_difference = abs(frame_rate(source_probe.fps) - frame_rate(output_probe.fps))
    duration_tolerance = max(0.05, 1 / max(frame_rate(source_probe.fps), 1))
    duration_difference = abs(output_probe.duration - source_probe.duration)
    frame_counts_available = bool(source_probe.frame_count and output_probe.frame_count)
    checks = {
        "codec": (source_probe.codec, output_probe.codec, source_probe.codec == output_probe.codec),
        "size": (
            f"{source_probe.width}x{source_probe.height}",
            f"{output_probe.width}x{output_probe.height}",
            source_probe.width == output_probe.width and source_probe.height == output_probe.height,
        ),
        "fps": (source_probe.fps, output_probe.fps, fps_difference < 0.01),
        "duration": (
            f"{source_probe.duration:.6f}s",
            f"{output_probe.duration:.6f}s (差{duration_difference:.6f}s)",
            frame_counts_available or duration_difference <= duration_tolerance,
        ),
        "frames": (
            source_probe.frame_count,
            output_probe.frame_count,
            not frame_counts_available or source_probe.frame_count == output_probe.frame_count,
        ),
        "audio_tracks": (
            source_probe.audio_tracks,
            output_probe.audio_tracks,
            source_probe.audio_tracks == output_probe.audio_tracks,
        ),
    }
    details = "; ".join(
        f"{name}=元:{before} 出力:{after} {'OK' if passed else 'NG'}"
        for name, (before, after, passed) in checks.items()
    )
    if progress:
        progress(f"検証詳細: {details}")
    failed = [name for name, (_, _, passed) in checks.items() if not passed]
    if failed:
        destination.unlink(missing_ok=True)
        raise RuntimeError(
            f"出力検証に失敗しました（NG: {', '.join(failed)}）。"
            f"生成ファイルは削除しました。{details}"
        )


def repair_video(
    source: Path,
    probe: ProbeInfo,
    candidates: list[Candidate],
    rife: Path,
    output_directory: Path,
    progress: Callable[[str], None] | None = None,
    *,
    fast_nvenc: bool = False,
) -> Path:
    destination = output_path(source, output_directory, "repaired")
    repair_started = perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix="frame-repaier-") as temporary:
            temporary_directory = Path(temporary)
            if progress:
                progress(
                    f"修復対象: {len(candidates)}フレーム / "
                    f"入力={source} / 出力={destination}"
                )
            stage_started = perf_counter()
            extracted = extract_rife_inputs(
                source, probe, candidates, temporary_directory, progress
            )
            if progress:
                progress(
                    f"補間元フレーム抽出完了: {perf_counter() - stage_started:.1f}秒 / "
                    f"{len(extracted)}枚"
                )
            stage_started = perf_counter()
            generated = interpolate_candidates(
                candidates,
                extracted,
                rife,
                temporary_directory,
                probe.width >= 3000,
                progress,
            )
            if progress:
                progress(
                    f"RIFE補間完了: {perf_counter() - stage_started:.1f}秒 / "
                    f"生成={len(generated)}枚"
                )
            overlay_groups = create_overlay_manifests(probe, generated, temporary_directory)
            stage_started = perf_counter()
            encode_repaired_video(
                source,
                probe,
                overlay_groups,
                destination,
                progress,
                fast_nvenc=fast_nvenc,
            )
            if progress:
                progress(f"再エンコード完了: {perf_counter() - stage_started:.1f}秒")
    except (OSError, subprocess.SubprocessError, RuntimeError):
        destination.unlink(missing_ok=True)
        raise
    if progress:
        progress("出力を検証しています")
    validate_repair(probe, destination, progress)
    if progress:
        progress(f"検証完了 / 修復合計: {perf_counter() - repair_started:.1f}秒")
    return destination


def repair_targets(probe: ProbeInfo, candidates: list[Candidate]) -> list[Candidate]:
    if not repair_supported(probe):
        return []
    return [c for c in candidates if c.confidence >= REPAIR_CONFIDENCE]


def process_video(
    source: Path,
    probe: ProbeInfo,
    targets: list[Candidate],
    rife: Path | None,
    output: Path,
    progress: Callable[[str], None],
    fast_nvenc: bool,
) -> Path:
    if not targets:
        return copy_clean_video(source, output)
    if not rife:
        raise RuntimeError("rife-ncnn-vulkan.exeが見つかりません。")
    return repair_video(source, probe, targets, rife, output, progress, fast_nvenc=fast_nvenc)


def format_time(seconds: float) -> str:
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{int(hours):02}:{int(minutes):02}:{seconds:06.3f}"


class FrameRepaierApp:
    def __init__(self, root: Tk) -> None:
        self.root = root
        self.root.title("frame-repaier")
        self.root.geometry("920x760")
        self.root.minsize(760, 620)
        self.jobs: dict[str, VideoJob] = {}
        self.events: queue.Queue[tuple] = queue.Queue()
        self.scanning = False
        self.use_gpu_scan = BooleanVar(master=root, value=gpu_scan_available())
        self.fast_nvenc = BooleanVar(master=root, value=False)
        self.copy_clean = BooleanVar(master=root, value=True)
        self.repairing = False
        self.repair_queued = False
        self.output_directory: Path | None = None
        self.log_directory = Path(__file__).parent / "logs"
        self.rife_path = find_rife()
        self.status_text = ttk.Label(root, text="H.264 / HEVC・SDR・CFR対応。元ファイルは変更しません。")
        self.output_text = ttk.Label(root, text="出力先: 未設定")
        self.build_ui()
        self.write_log("frame-repaierを起動しました")
        self.write_log(f"ログ保存先: {self.log_directory}")
        if self.rife_path:
            self.write_log(f"RIFE: {self.rife_path}")
        self.root.after(100, self.consume_events)

    def build_ui(self) -> None:
        toolbar = ttk.Frame(self.root, padding=12)
        toolbar.pack(fill="x")
        ttk.Label(toolbar, text="frame-repaier", font=("Segoe UI", 18, "bold")).pack(side="left")
        ttk.Button(toolbar, text="MP4を追加", command=self.add_files).pack(side="right", padx=(6, 0))
        ttk.Button(toolbar, text="フォルダを追加", command=self.add_folder).pack(side="right")
        ttk.Button(toolbar, text="出力先を設定", command=self.choose_output_directory).pack(
            side="right", padx=(0, 6)
        )

        self.status_text.pack(fill="x", padx=14)
        self.output_text.pack(fill="x", padx=14, pady=(2, 10))

        ttk.Checkbutton(
            self.root,
            text="高速GPUスキャン（NVIDIA・検出結果が変わる場合あり）",
            variable=self.use_gpu_scan,
        ).pack(anchor="w", padx=14, pady=(0, 6))
        ttk.Checkbutton(
            self.root,
            text="高速エンコード（NVENC P2・画質やファイルサイズが変わる場合あり）",
            variable=self.fast_nvenc,
        ).pack(anchor="w", padx=14, pady=(0, 6))

        self.drop_area = ttk.Label(
            self.root,
            text="MP4ファイルまたはフォルダをここにドロップ",
            anchor="center",
            padding=14,
            relief="groove",
        )
        self.drop_area.pack(fill="x", padx=12, pady=(0, 10))
        self.drop_area.drop_target_register(DND_FILES)
        self.drop_area.dnd_bind("<<Drop>>", self.handle_drop)

        content = ttk.Panedwindow(self.root, orient="horizontal")
        content.pack(fill="both", expand=True, padx=12)
        queue_frame = ttk.Frame(content)
        details_frame = ttk.Frame(content, padding=(14, 4))
        content.add(queue_frame, weight=3)
        content.add(details_frame, weight=2)

        self.table = ttk.Treeview(
            queue_frame,
            columns=("format", "candidates", "status"),
            show="tree headings",
            selectmode="browse",
        )
        self.table.heading("#0", text="ファイル")
        self.table.heading("format", text="形式")
        self.table.heading("candidates", text="候補")
        self.table.heading("status", text="状態")
        self.table.column("#0", width=260)
        self.table.column("format", width=150)
        self.table.column("candidates", width=55, anchor="center")
        self.table.column("status", width=90, anchor="center")
        self.table.pack(fill="both", expand=True)
        self.table.bind("<<TreeviewSelect>>", self.show_details)

        ttk.Label(details_frame, text="詳細", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        self.details = ttk.Treeview(
            details_frame,
            columns=("time", "confidence"),
            show="tree headings",
        )
        self.details.heading("#0", text="フレーム")
        self.details.heading("time", text="時刻")
        self.details.heading("confidence", text="信頼度")
        self.details.column("#0", width=90)
        self.details.column("time", width=110)
        self.details.column("confidence", width=70, anchor="center")
        self.details.pack(fill="both", expand=True, pady=(8, 0))
        self.metadata = ttk.Label(details_frame, text="動画を選択してください", wraplength=320)
        self.metadata.pack(fill="x", pady=10)

        log_frame = ttk.LabelFrame(self.root, text="処理ログ", padding=6)
        log_frame.pack(fill="both", padx=12, pady=(10, 0))
        self.log_view = ScrolledText(
            log_frame,
            height=8,
            state="disabled",
            font=("Consolas", 9),
            wrap="word",
        )
        self.log_view.pack(fill="both", expand=True)

        footer = ttk.Frame(self.root, padding=12)
        footer.pack(fill="x")
        ttk.Button(footer, text="未解析をスキャン", command=self.scan_pending).pack(side="left")
        self.repair_button = ttk.Button(
            footer,
            text="全動画をRIFE修復",
            command=self.repair_all_loaded,
        )
        self.repair_button.pack(side="right")
        ttk.Checkbutton(
            footer, text="クリーンもコピーする", variable=self.copy_clean
        ).pack(side="right", padx=12)

    def choose_output_directory(self) -> bool:
        directory = filedialog.askdirectory(title="修復動画の出力先を選択")
        if not directory:
            return False
        self.output_directory = Path(directory).resolve()
        self.output_text.configure(text=f"出力先: {self.output_directory}")
        self.write_log(f"出力先を設定: {self.output_directory}")
        return True

    def add_files(self) -> None:
        paths = filedialog.askopenfilenames(filetypes=[("MP4 video", "*.mp4")])
        self.add_paths(Path(path) for path in paths)

    def add_folder(self) -> None:
        directory = filedialog.askdirectory()
        if directory:
            self.add_paths(
                path for path in Path(directory).iterdir() if path.suffix.lower() == ".mp4"
            )

    def handle_drop(self, event):
        paths: list[Path] = []
        for dropped in self.root.tk.splitlist(event.data):
            path = Path(dropped)
            if path.is_file() and path.suffix.lower() == ".mp4":
                paths.append(path)
            elif path.is_dir():
                paths.extend(
                    child for child in path.iterdir() if child.suffix.lower() == ".mp4"
                )
        self.add_paths(paths)
        return event.action

    def add_paths(self, paths) -> None:
        for path in paths:
            key = os.fspath(path.resolve())
            if key in self.jobs:
                continue
            self.jobs[key] = VideoJob(path.resolve())
            self.table.insert("", "end", iid=key, text=path.name, values=("—", "—", "待機中"))
        self.scan_pending()

    def scan_pending(self) -> None:
        if self.scanning:
            return
        pending = [key for key, job in self.jobs.items() if job.status == "待機中"]
        if not pending:
            return
        self.scanning = True
        self.status_text.configure(text=f"{len(pending)}件をスキャンしています…")
        self.write_log(f"スキャン開始: {len(pending)}件")
        threading.Thread(
            target=self.scan_worker, args=(pending, self.use_gpu_scan.get()), daemon=True
        ).start()

    def scan_worker(self, paths: list[str], use_gpu: bool) -> None:
        for key in paths:
            self.events.put(("status", key, "解析中"))
            job = self.jobs[key]
            try:
                probe = probe_video(job.path)
                if not supported(probe):
                    self.events.put(("result", key, probe, [], "対象外", None))
                    continue
                candidates = scan_duplicates(
                    job.path,
                    probe,
                    progress=lambda message, name=job.path.name: self.events.put(
                        ("log", f"{name}: {message}")
                    ),
                    use_gpu=use_gpu,
                )
                status = "クリーン" if not candidates else "確認が必要"
                self.events.put(("result", key, probe, candidates, status, None))
            except (OSError, subprocess.SubprocessError, StopIteration, ValueError, RuntimeError) as error:
                self.events.put(("result", key, None, [], "エラー", str(error)))
        self.events.put(("finished",))

    def consume_events(self) -> None:
        while not self.events.empty():
            event = self.events.get()
            if event[0] == "log":
                self.write_log(event[1])
            elif event[0] == "status":
                _, key, status = event
                self.jobs[key].status = status
                self.refresh_row(key)
            elif event[0] == "result":
                _, key, probe, candidates, status, error = event
                job = self.jobs[key]
                job.probe = probe
                job.candidates = candidates
                job.status = status
                job.error = error
                self.refresh_row(key)
                if probe:
                    self.write_log(
                        f"{job.path.name}: {status} ({len(candidates)}候補) / "
                        f"{probe_log_summary(probe)}"
                    )
                    for start in range(0, len(candidates), 200):
                        entries = ", ".join(
                            f"{candidate.frame}@{candidate.confidence:.3f}"
                            for candidate in candidates[start : start + 200]
                        )
                        self.write_file_log(
                            f"{job.path.name}: 候補フレーム "
                            f"{start + 1}-{min(start + 200, len(candidates))}/"
                            f"{len(candidates)}: {entries}"
                        )
                else:
                    self.write_log(f"{job.path.name}: {status} ({error})")
                if self.table.selection() == (key,):
                    self.show_details()
            elif event[0] == "finished":
                self.scanning = False
                if any(job.status == "待機中" for job in self.jobs.values()):
                    self.write_log("追加された動画のスキャンを続けます")
                    self.scan_pending()
                else:
                    self.status_text.configure(text="スキャンが完了しました。")
                    self.write_log("スキャン完了")
                    if self.repair_queued:
                        self.start_repair_all()
            elif event[0] == "repair_status":
                _, key, status = event
                self.jobs[key].status = status
                self.refresh_row(key)
                self.status_text.configure(text=status)
            elif event[0] == "repair_finished":
                _, key, output = event
                job = self.jobs[key]
                action = "修復" if job.candidates else "コピー"
                job.status = f"{action}済み"
                job.output = output
                self.refresh_row(key)
                self.show_details()
                self.status_text.configure(text=f"{action}完了: {output}")
                self.write_log(f"{action}完了: {output}")
            elif event[0] == "repair_item_error":
                _, key, error = event
                job = self.jobs[key]
                job.status = "確認が必要" if job.candidates else "クリーン"
                self.refresh_row(key)
                action = "修復" if job.candidates else "コピー"
                self.write_log(f"{job.path.name}: {action}失敗 ({error})")
            elif event[0] == "repair_batch_finished":
                _, succeeded, failed = event
                self.repairing = False
                self.repair_button.configure(text="全動画をRIFE修復", state="normal")
                self.status_text.configure(
                    text=f"全動画の処理が完了しました。成功 {succeeded}件 / 失敗 {failed}件"
                )
                self.write_log(f"全動画の処理完了: 成功 {succeeded}件 / 失敗 {failed}件")
                if failed:
                    messagebox.showwarning(
                        "frame-repaier",
                        f"{failed}件の処理に失敗しました。元動画は変更されていません。\n"
                        "詳細は処理ログを確認してください。",
                    )
        self.root.after(100, self.consume_events)

    def write_log(self, message: str) -> None:
        moment = datetime.now()
        lines = message.splitlines() or [""]
        self.log_view.configure(state="normal")
        for line in lines:
            self.log_view.insert("end", f"[{moment:%H:%M:%S}] {line}\n")
        self.log_view.see("end")
        self.log_view.configure(state="disabled")
        append_daily_log(self.log_directory, message, moment)

    def write_file_log(self, message: str) -> None:
        append_daily_log(self.log_directory, message)

    def refresh_row(self, key: str) -> None:
        job = self.jobs[key]
        video_format = "—"
        if job.probe:
            video_format = f"{job.probe.codec.upper()} {job.probe.width}×{job.probe.height}"
        self.table.item(
            key,
            values=(video_format, len(job.candidates) if job.probe else "—", job.status),
        )

    def show_details(self, _event=None) -> None:
        selection = self.table.selection()
        if not selection:
            return
        job = self.jobs[selection[0]]
        self.details.delete(*self.details.get_children())
        for candidate in job.candidates:
            self.details.insert(
                "",
                "end",
                text=str(candidate.frame),
                values=(format_time(candidate.timestamp), f"{candidate.confidence * 100:.1f}%"),
            )
        if job.error:
            text = f"エラー: {job.error}"
        elif job.probe:
            mode = "CFR" if job.probe.is_cfr else "VFR"
            color = "HDR" if job.probe.is_hdr else "SDR"
            text = f"{job.probe.fps} fps / {mode} / {color} / 音声 {job.probe.audio or 'なし'}"
            if job.status == "対象外":
                text += "\n対応対象は H.264 / HEVC・SDR・CFRです。"
            elif job.output:
                text += f"\n{job.status}: {job.output}"
            elif not repair_supported(job.probe):
                text += f"\n{job.probe.pixel_format}素材は補間できません。"
        else:
            text = job.status
        self.metadata.configure(text=text)

    def repair_all_loaded(self) -> None:
        if self.repairing or self.repair_queued:
            return
        if not self.jobs:
            messagebox.showinfo("frame-repaier", "動画を読み込んでください。")
            return
        if not self.output_directory and not self.choose_output_directory():
            return

        waiting = self.scanning or any(
            job.status in {"待機中", "解析中"} for job in self.jobs.values()
        )
        if waiting:
            self.repair_queued = True
            self.repair_button.configure(text="修復予約済み", state="disabled")
            self.status_text.configure(text="スキャン完了後に全動画を自動修復します。")
            self.write_log("全動画のRIFE修復を予約しました")
            if not self.scanning:
                self.scan_pending()
            return
        self.start_repair_all()

    def start_repair_all(self) -> None:
        self.repair_queued = False
        tasks: list[tuple[str, list[Candidate]]] = []
        copy_clean = self.copy_clean.get()
        for key, job in self.jobs.items():
            if not job.probe or job.output:
                continue
            if job.status == "クリーン" and copy_clean:
                tasks.append((key, []))
                continue
            candidates = repair_targets(job.probe, job.candidates)
            if candidates:
                tasks.append((key, candidates))
        if not tasks:
            self.repair_button.configure(text="全動画をRIFE修復", state="normal")
            self.status_text.configure(text="処理対象の動画がありません。")
            messagebox.showinfo("frame-repaier", "処理対象の動画がありません。")
            return
        assert self.output_directory is not None
        skipped = len(self.jobs) - len(tasks)
        self.repairing = True
        self.repair_button.configure(text="全動画を処理中", state="disabled")
        self.write_log(
            f"全動画の処理開始: {len(tasks)}件"
            + (f" / スキップ {skipped}件" if skipped else "")
        )
        threading.Thread(
            target=self.repair_all_worker,
            args=(tasks, self.output_directory, self.fast_nvenc.get()),
            daemon=True,
        ).start()

    def repair_all_worker(
        self,
        tasks: list[tuple[str, list[Candidate]]],
        output_directory: Path,
        fast_nvenc: bool,
    ) -> None:
        succeeded = 0
        failed = 0
        total = len(tasks)
        for index, (key, candidates) in enumerate(tasks, start=1):
            job = self.jobs[key]
            assert job.probe is not None
            prefix = f"[{index}/{total}] {job.path.name}"
            try:
                action = "修復" if candidates else "コピー"
                self.events.put(("repair_status", key, f"{action}中 {index}/{total}"))
                self.events.put(("log", f"{prefix}: {action}開始"))
                output = process_video(
                    job.path, job.probe, candidates, self.rife_path, output_directory,
                    lambda message, prefix=prefix: self.events.put(("log", f"{prefix}: {message}")),
                    fast_nvenc,
                )
                succeeded += 1
                self.events.put(("repair_finished", key, output))
            except (OSError, subprocess.SubprocessError, RuntimeError) as error:
                failed += 1
                self.events.put(
                    ("repair_item_error", key, f"{type(error).__name__}: {error}")
                )
        self.events.put(("repair_batch_finished", succeeded, failed))


def cli_progress(message: str) -> None:
    print(message, flush=True)


def run_cli() -> int:
    parser = argparse.ArgumentParser(description="MP4の重複フレームを検出・修復します。引数なしでGUIを起動します。")
    parser.add_argument("-i", "--input", type=Path, required=True, help="入力MP4またはフォルダ")
    parser.add_argument("-o", "--output", type=Path, required=True, help="出力フォルダまたは新規MP4")
    parser.add_argument("--cpu", action="store_true", help="スキャンにCPUを使用")
    parser.add_argument("--fast-nvenc", action="store_true", help="NVENCの高速設定（P2）を使用")
    parser.add_argument("--no-copy-clean", action="store_true", help="クリーンな動画をコピーしない")
    args = parser.parse_args()
    source = args.input.resolve()
    output = args.output.resolve()
    if source.is_dir():
        paths = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() == ".mp4")
        if not paths:
            parser.error("入力フォルダにMP4がありません。")
    elif source.is_file() and source.suffix.lower() == ".mp4":
        paths = [source]
    else:
        parser.error(f"入力MP4またはフォルダが見つかりません: {source}")
    if output.exists() and not output.is_dir():
        parser.error(f"既存ファイルは上書きできません: {output}")
    if source.is_dir() and output.suffix.lower() == ".mp4" and not output.is_dir():
        parser.error("フォルダ入力では出力先にもフォルダを指定してください。")

    use_gpu = not args.cpu and gpu_scan_available()
    rife = find_rife()
    failed = written = 0
    for index, path in enumerate(paths, 1):
        print(f"[{index}/{len(paths)}] {path}", flush=True)
        try:
            probe = probe_video(path)
            if not supported(probe):
                raise RuntimeError("対象外の動画です（H.264・HEVC、SDR、CFRのみ対応）")
            candidates = scan_duplicates(path, probe, progress=cli_progress, use_gpu=use_gpu)
            targets = repair_targets(probe, candidates)
            if candidates and not targets:
                print("スキップ: 補間可能な修復対象がありません。")
                continue
            if not candidates and args.no_copy_clean:
                print("スキップ: クリーン")
                continue
            result = process_video(path, probe, targets, rife, output, cli_progress, args.fast_nvenc)
            written += 1
            print(f"{'修復' if targets else 'コピー'}完了: {result}", flush=True)
        except (OSError, subprocess.SubprocessError, StopIteration, ValueError, RuntimeError) as error:
            failed += 1
            detail = "映像トラックがありません。" if isinstance(error, StopIteration) else str(error)
            print(f"失敗: {path}: {detail}", file=sys.stderr)
    print(f"出力 {written}件 / スキップ {len(paths) - written - failed}件 / 失敗 {failed}件")
    return 1 if failed else 0


def main() -> None:
    if len(sys.argv) > 1:
        raise SystemExit(run_cli())
    root = TkinterDnD.Tk()
    FrameRepaierApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
