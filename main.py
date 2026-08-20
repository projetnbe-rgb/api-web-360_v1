import os
import uuid
import asyncio
import threading
import re
import time
from datetime import datetime
from typing import Dict, Optional, List
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

import yt_dlp

app = FastAPI(
    title="Social Video Saver API",
    description="API pour télécharger des vidéos depuis YouTube, TikTok et Facebook",
    version="1.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent.parent
DOWNLOAD_DIR = BASE_DIR / "downloads"
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)


class VideoInfoRequest(BaseModel):
    url: str


class VideoInfoResponse(BaseModel):
    title: str
    author: str
    thumbnail: str
    duration: Optional[str] = None
    platform: str
    views: Optional[str] = None
    channel_thumbnail: Optional[str] = None
    upload_date: Optional[str] = None


class DownloadRequest(BaseModel):
    url: str
    quality: str = "1080p"
    format: str = "mp4"


class DownloadResponse(BaseModel):
    task_id: str
    status: str
    created_at: str


class ProgressResponse(BaseModel):
    task_id: str
    progress: float
    status: str
    error: Optional[str] = None
    filename: Optional[str] = None
    size_mb: Optional[float] = None


tasks: Dict[str, Dict] = {}
_tasks_lock = threading.Lock()


def detect_platform(url: str) -> str:
    url_lower = url.lower()
    if "youtube.com" in url_lower or "youtu.be" in url_lower:
        return "youtube"
    if "tiktok.com" in url_lower or "vm.tiktok" in url_lower:
        return "tiktok"
    if "facebook.com" in url_lower or "fb.watch" in url_lower or "fb.com" in url_lower:
        return "facebook"
    return "unknown"


def format_duration(seconds: Optional[float]) -> str:
    if not seconds:
        return "00:00"
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def format_views(view_count: Optional[float]) -> str:
    if not view_count:
        return ""
    view_count = int(view_count)
    if view_count >= 1_000_000_000:
        return f"{view_count / 1_000_000_000:.1f} Mrd vues"
    if view_count >= 1_000_000:
        return f"{view_count / 1_000_000:.1f} M vues"
    if view_count >= 1_000:
        return f"{view_count / 1_000:.1f} K vues"
    return f"{view_count} vues"


def sanitize_filename(name: str) -> str:
    name = re.sub(r'[<>:"/\\|?*]', '_', name)
    name = name.strip().strip('.')
    if len(name) > 100:
        name = name[:100]
    return name or "video"


def format_relative_date(raw_date: Optional[str]) -> str:
    if not raw_date:
        return ""
    try:
        if len(raw_date) == 8 and raw_date.isdigit():
            dt = datetime.strptime(raw_date, "%Y%m%d")
        else:
            for fmt in ("%Y%m%d", "%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
                try:
                    dt = datetime.strptime(raw_date[:19], fmt)
                    break
                except ValueError:
                    continue
            else:
                return ""
    except Exception:
        return ""

    now = datetime.now()
    delta = now - dt
    seconds = int(delta.total_seconds())
    if seconds < 60:
        return "Il y a quelques instants"
    minutes = seconds // 60
    if minutes < 60:
        return f"Il y a {minutes} min"
    hours = minutes // 60
    if hours < 24:
        return f"Il y a {hours} h"
    days = hours // 24
    if days < 7:
        return f"Il y a {days} j"
    weeks = days // 7
    if weeks < 5:
        return f"Il y a {weeks} sem"
    months = (now.year - dt.year) * 12 + (now.month - dt.month)
    if months < 12:
        return f"Il y a {months} mois" if months != 1 else "Il y a 1 mois"
    years = now.year - dt.year
    if now.month < dt.month or (now.month == dt.month and now.day < dt.day):
        years -= 1
    return f"Il y a {years} an" + ("s" if years != 1 else "")


_COMMON_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "fr-FR,fr;q=0.9,en-US;q=0.8,en;q=0.7",
    "Sec-Fetch-Mode": "navigate",
}


def build_base_opts() -> Dict:
    opts: Dict = {
        "quiet": True,
        "no_warnings": True,
        "nocheckcertificate": True,
        "ignoreerrors": False,
        "no_color": True,
        "extract_flat": False,
        "skip_unavailable_fragments": True,
        "fragment_retries": 5,
        "retries": 5,
        "file_access_retries": 3,
        "concurrent_fragment_downloads": 4,
        "http_headers": _COMMON_HEADERS,
        "extractor_args": {
            "youtube": {
                "player_client": [
                    "android",
                    "android_creator",
                    "web",
                    "web_embedded",
                    "ios",
                ],
                "player_skip": ["web_sidebar", "microformat"],
                "skip": ["hls", "dash:segment_init"],
            },
            "tiktok": {
                "app_client_version": ["35.1.3"],
                "player_client": ["web"],
            },
            "facebook": {
                "player_client": ["web"],
            },
        },
    }
    try:
        import brotli  # noqa: F401
        opts["http_headers"]["Accept-Encoding"] = "gzip, deflate, br"
    except ImportError:
        opts["http_headers"]["Accept-Encoding"] = "gzip, deflate"
    return opts


def get_yt_opts(
    info_only: bool = False,
    outtmpl: Optional[str] = None,
    progress_hook=None,
    extra_opts: Optional[Dict] = None,
) -> Dict:
    opts = build_base_opts()
    if info_only:
        opts["skip_download"] = True
    else:
        opts["outtmpl"] = outtmpl or str(DOWNLOAD_DIR / "%(title).80B.%(ext)s")
        if progress_hook:
            opts["progress_hooks"] = [progress_hook]
    if extra_opts:
        opts.update(extra_opts)
    return opts


def _pick_best_thumbnail(info: Dict) -> str:
    thumbnail = ""
    thumbs = info.get("thumbnails") or []
    if thumbs:
        scored: List = []
        for t in thumbs:
            url_t = t.get("url", "")
            if not url_t:
                continue
            w = t.get("width") or 0
            h = t.get("height") or 0
            res = w * h
            pref = t.get("preference") or 0
            bonus = 0
            lower = url_t.lower()
            if "maxresdefault" in lower or "maxres" in lower:
                bonus += 5000
            elif "hqdefault" in lower or "hq720" in lower:
                bonus += 3000
            elif "sddefault" in lower:
                bonus += 2000
            elif "hq" in lower:
                bonus += 1000
            if url_t.endswith(".jpg") or url_t.endswith(".jpeg"):
                bonus += 500
            elif url_t.endswith(".webp"):
                bonus += 400
            scored.append((res + pref * 10 + bonus, url_t))
        if scored:
            scored.sort(key=lambda x: x[0], reverse=True)
            thumbnail = scored[0][1]
    if not thumbnail and info.get("thumbnail"):
        thumbnail = info["thumbnail"]
    if thumbnail and thumbnail.startswith("//"):
        thumbnail = "https:" + thumbnail
    return thumbnail


@app.get("/")
def root():
    return {
        "name": "Social Video Saver API",
        "version": "1.1.0",
        "status": "running",
        "docs": "/docs",
    }


@app.get("/api/health")
def health_check():
    return {"status": "ok", "timestamp": datetime.now().isoformat()}


def _extract_with_fallbacks(url: str, process: bool = True) -> Dict:
    strategies: List[Dict] = [
        {},
        {"extractor_args": {"youtube": {"player_client": ["android"]}}},
        {"extractor_args": {"youtube": {"player_client": ["ios"]}}},
        {"extractor_args": {"youtube": {"player_client": ["web"]}}},
        {"extractor_args": {}},
    ]
    last_err = None
    for i, extra in enumerate(strategies):
        try:
            opts = get_yt_opts(info_only=True, extra_opts=extra)
            if not process:
                opts["process"] = False
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=False)
                if info is not None:
                    return info
        except Exception as e:
            last_err = e
            if i == len(strategies) - 1:
                break
            time.sleep(0.3)
    if last_err:
        raise last_err
    raise yt_dlp.utils.DownloadError("Impossible d'extraire les informations")


@app.post("/api/video-info", response_model=VideoInfoResponse)
def get_video_info(request: VideoInfoRequest):
    platform = detect_platform(request.url)
    if platform == "unknown":
        raise HTTPException(
            status_code=400,
            detail="Plateforme non supportée. Utilisez YouTube, TikTok ou Facebook.",
        )

    try:
        info = _extract_with_fallbacks(request.url, process=True)
        if info is None:
            raise HTTPException(
                status_code=502,
                detail="Impossible de récupérer les informations de la vidéo",
            )

        title = info.get("title") or "Titre inconnu"
        author = (
            info.get("uploader")
            or info.get("creator")
            or info.get("channel")
            or info.get("artist")
            or info.get("uploader_id")
            or "Auteur inconnu"
        ) or "Auteur inconnu"

        thumbnail = _pick_best_thumbnail(info)
        duration = format_duration(info.get("duration"))
        views = format_views(info.get("view_count"))

        channel_thumbnail = (
            info.get("uploader_thumbnail")
            or info.get("channel_thumbnail")
            or ""
        )
        if not channel_thumbnail:
            uploader_thumb_list = info.get("uploader_thumbnails")
            if isinstance(uploader_thumb_list, list) and uploader_thumb_list:
                best = None
                for t in uploader_thumb_list:
                    if not isinstance(t, dict):
                        continue
                    url_t = t.get("url") or ""
                    if not url_t:
                        continue
                    if best is None or (t.get("width") or 0) >= (best.get("width") or 0):
                        best = t
                if best:
                    channel_thumbnail = best.get("url") or ""

        if not channel_thumbnail and platform == "youtube":
            channel_id = (
                info.get("channel_id")
                or info.get("uploader_id")
                or ""
            )
            if channel_id:
                if channel_id.startswith("UC") or channel_id.startswith("@"):
                    cid = channel_id
                    if cid.startswith("@"):
                        cid = cid[1:]
                    channel_thumbnail = (
                        f"https://yt3.googleusercontent.com/ytc/{cid}"
                        "/avatar=s176-c-k-c0x00ffffff-no-rj"
                    )
                else:
                    channel_thumbnail = (
                        f"https://i.ytimg.com/an/{channel_id}"
                        "/hq720.jpg"
                    )

        if channel_thumbnail and channel_thumbnail.startswith("//"):
            channel_thumbnail = "https:" + channel_thumbnail

        upload_date = (
            format_relative_date(info.get("upload_date"))
            or format_relative_date(info.get("release_date"))
            or format_relative_date(info.get("timestamp") and datetime.fromtimestamp(info.get("timestamp")).strftime("%Y-%m-%d"))
            or ""
        )

        return VideoInfoResponse(
            title=title,
            author=author,
            thumbnail=thumbnail,
            duration=duration,
            platform=platform,
            views=views,
            channel_thumbnail=channel_thumbnail or None,
            upload_date=upload_date or None,
        )

    except yt_dlp.utils.DownloadError as e:
        raise HTTPException(
            status_code=502,
            detail=f"Erreur de récupération: {str(e)[:200]}",
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur interne: {str(e)[:200]}",
        )


@app.post("/api/download", response_model=DownloadResponse)
async def start_download(request: DownloadRequest):
    platform = detect_platform(request.url)
    if platform == "unknown":
        raise HTTPException(
            status_code=400,
            detail="Plateforme non supportée. Utilisez YouTube, TikTok ou Facebook.",
        )

    task_id = str(uuid.uuid4())
    now = datetime.now().isoformat()
    safe_title = f"video_{task_id[:8]}"

    try:
        opts = get_yt_opts(info_only=True)
        opts["process"] = False
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(request.url, download=False)
            if info is not None:
                raw_title = info.get("title") or safe_title
                safe_title = sanitize_filename(raw_title)
    except Exception:
        try:
            info = _extract_with_fallbacks(request.url, process=False)
            raw_title = (info or {}).get("title") or safe_title
            safe_title = sanitize_filename(raw_title)
        except Exception:
            pass

    ext = request.format.lower()
    if ext not in ("mp4", "mp3", "webm", "m4a"):
        ext = "mp4"

    filename = f"{safe_title}.{ext}"
    outtmpl = str(DOWNLOAD_DIR / f"{safe_title}.%(ext)s")

    with _tasks_lock:
        tasks[task_id] = {
            "task_id": task_id,
            "url": request.url,
            "quality": request.quality,
            "format": ext,
            "platform": platform,
            "progress": 0.0,
            "status": "processing",
            "created_at": now,
            "filename": filename,
            "final_path": None,
            "size_mb": None,
            "error": None,
        }

    task = tasks[task_id]

    _last_update = {"t": 0.0}

    def progress_hook(d: Dict):
        if task.get("status") == "cancelled":
            raise yt_dlp.utils.DownloadError("Cancelled")
        status_d = d.get("status")
        now_t = time.time()
        if status_d == "downloading":
            downloaded = d.get("downloaded_bytes", 0) or 0
            total = (
                d.get("total_bytes")
                or d.get("total_bytes_estimate")
                or 0
            )
            if total > 0:
                pct = round((downloaded / total) * 100, 1)
            else:
                prev = task.get("progress", 0.0) or 0.0
                pct = round(min(prev + 0.2, 95.0), 1)
            task["progress"] = min(pct, 99.0)
            if total:
                task["size_mb"] = round(total / (1024 * 1024), 1)
            _last_update["t"] = now_t
        elif status_d == "finished":
            filepath = d.get("filename")
            if filepath:
                task["final_path"] = filepath
                final_name = os.path.basename(filepath)
                task["filename"] = final_name
                try:
                    sz = os.path.getsize(filepath)
                    task["size_mb"] = round(sz / (1024 * 1024), 1)
                except OSError:
                    pass
            task["progress"] = 100.0
            _last_update["t"] = now_t

    thread = threading.Thread(
        target=_run_download,
        args=(task_id, request, outtmpl, progress_hook, _last_update),
        daemon=True,
    )
    thread.start()

    return DownloadResponse(task_id=task_id, status="processing", created_at=now)


def _build_format_strings(request: DownloadRequest) -> List[str]:
    fmt = request.format.lower()
    quality_str = request.quality.lower()
    quality_num_match = re.search(r"(\d+)", quality_str)
    quality_height = int(quality_num_match.group(1)) if quality_num_match else 1080
    platform = detect_platform(request.url)

    if fmt == "mp3":
        return [
            "bestaudio[ext=webm]/bestaudio[ext=m4a]/bestaudio[ext=mp3]/bestaudio/best",
            "bestaudio/best",
        ]
    if fmt == "m4a":
        return [
            "bestaudio[ext=m4a]/bestaudio/best",
            "bestaudio/best",
        ]

    video_ext = fmt
    if platform == "tiktok":
        return [
            "best[ext=mp4]/bestvideo+bestaudio/best",
            "bestvideo*+bestaudio/best",
            "best",
        ]
    if platform == "facebook":
        return [
            "best[ext=mp4]/best[ext=webm]/bestvideo+bestaudio/best",
            "best",
        ]

    return [
        (
            f"bestvideo[height<={quality_height}][ext={video_ext}]+bestaudio[ext=m4a]/"
            f"bestvideo[height<={quality_height}][ext={video_ext}]+bestaudio/"
            f"best[height<={quality_height}][ext={video_ext}]"
        ),
        (
            f"bestvideo[height<={quality_height}]+bestaudio/"
            f"best[height<={quality_height}]/best"
        ),
        "bestvideo+bestaudio/best",
        "best",
    ]


def _run_download(
    task_id: str,
    request: DownloadRequest,
    outtmpl: str,
    progress_hook,
    last_update: Dict,
):
    task = tasks.get(task_id)
    if not task:
        return

    fmt = request.format.lower()
    format_candidates = _build_format_strings(request)

    first_opts_extra: Dict = {}
    if fmt == "mp3":
        first_opts_extra["postprocessors"] = [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ]

    last_err: Optional[Exception] = None

    for attempt, fmt_str in enumerate(format_candidates):
        if task.get("status") == "cancelled":
            return
        try:
            extra: Dict = {"format": fmt_str}
            if attempt == 0 and first_opts_extra:
                extra.update(first_opts_extra)
            opts = get_yt_opts(
                info_only=False,
                outtmpl=outtmpl,
                progress_hook=progress_hook,
                extra_opts=extra,
            )
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([request.url])
            if task.get("status") == "cancelled":
                return
            break
        except yt_dlp.utils.DownloadError as e:
            msg = str(e)
            if "Cancelled" in msg or task.get("status") == "cancelled":
                task["status"] = "cancelled"
                return
            last_err = e
            continue
        except Exception as e:
            last_err = e
            continue

    if task.get("status") == "cancelled":
        return

    if not task.get("final_path"):
        candidates = [p for p in DOWNLOAD_DIR.glob("*") if p.is_file()]
        if candidates:
            latest = max(candidates, key=lambda p: p.stat().st_mtime)
            if (time.time() - latest.stat().st_mtime) < 3600:
                task["final_path"] = str(latest.resolve())
                task["filename"] = latest.name
                try:
                    task["size_mb"] = round(latest.stat().st_size / (1024 * 1024), 1)
                except OSError:
                    pass

    if last_err is not None and not task.get("final_path"):
        task["status"] = "error"
        task["error"] = (
            f"Impossible de télécharger après {len(format_candidates)} tentatives. "
            f"Dernier: {str(last_err)[:220]}"
        )
        return

    if not os.path.exists(task.get("final_path") or ""):
        task["status"] = "error"
        task["error"] = "Téléchargement terminé mais fichier introuvable"
        return

    task["progress"] = 100.0
    task["status"] = "completed"


@app.get("/api/progress/{task_id}", response_model=ProgressResponse)
def get_progress(task_id: str):
    task = tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Tâche introuvable")

    return ProgressResponse(
        task_id=task["task_id"],
        progress=task["progress"],
        status=task["status"],
        error=task.get("error"),
        filename=task.get("filename"),
        size_mb=task.get("size_mb"),
    )


@app.delete("/api/download/{task_id}")
def cancel_download(task_id: str):
    task = tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Tâche introuvable")

    task["status"] = "cancelled"
    return {"task_id": task_id, "status": "cancelled"}


@app.get("/api/download/{task_id}/file")
def download_file(task_id: str):
    task = tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Tâche introuvable")
    if task["status"] == "error":
        raise HTTPException(status_code=400, detail=f"Erreur: {task.get('error')}")
    if task["status"] == "cancelled":
        raise HTTPException(status_code=400, detail="Téléchargement annulé")
    if task["status"] != "completed":
        raise HTTPException(
            status_code=400,
            detail=f"Téléchargement non terminé. Statut: {task['status']}",
        )

    filepath = task.get("final_path")
    if not filepath or not os.path.exists(filepath):
        alt = DOWNLOAD_DIR / task["filename"]
        if alt.exists():
            filepath = str(alt.resolve())
        else:
            raise HTTPException(status_code=404, detail="Fichier introuvable")

    return FileResponse(
        path=filepath,
        filename=task.get("filename") or os.path.basename(filepath),
        media_type="application/octet-stream",
    )


@app.get("/api/downloads")
def list_downloads():
    return {
        "count": len(tasks),
        "downloads": [
            {
                "task_id": t["task_id"],
                "status": t["status"],
                "progress": t["progress"],
                "platform": t["platform"],
                "format": t["format"],
                "quality": t["quality"],
                "created_at": t["created_at"],
                "filename": t.get("filename"),
                "error": t.get("error"),
            }
            for t in tasks.values()
        ],
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
