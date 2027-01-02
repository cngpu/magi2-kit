"""Local HTTP endpoint. Only generated IDs select output files."""

import json
import logging
import os
import queue
import re
import shutil
import stat
import tempfile
import threading
from contextlib import contextmanager
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

from ..integrations.lightx2v.batch import normalize, validate_schema
from ..integrations.lightx2v.taylor import DEFAULT as TAYLOR_DEFAULT, DEFAULT_STEPS

MAX_BODY = 128 * 1024**2
KINDS = {
    ".jpg": "image",
    ".jpeg": "image",
    ".png": "image",
    ".webp": "image",
    ".wav": "audio",
    ".mp3": "audio",
    ".flac": "audio",
    ".m4a": "audio",
    ".mp4": "video",
    ".mov": "video",
    ".webm": "video",
}
CLIENT_FIELDS = {
    "task",
    "prompt",
    "resolution",
    "aspect_ratio",
    "seconds",
    "fps",
    "seed",
    "infer_steps",
    "steps",
    "progressive_resolution",
    "taylor_cache",
    "taylor_skip_steps",
}
LOG = logging.getLogger(__name__)


def _media_kind(ext, data):
    if ext not in KINDS:
        raise ValueError("unsupported media extension")
    # Reject mislabeled text/playlist inputs before handing paths to the codecs.
    magic = {
        ".png": data.startswith(b"\x89PNG\r\n\x1a\n"),
        ".jpg": data.startswith(b"\xff\xd8\xff"),
        ".webp": data[8:12] == b"WEBP",
        ".wav": data[8:12] == b"WAVE",
        ".flac": data.startswith(b"fLaC"),
        ".mp3": data.startswith(b"ID3") or len(data) > 1 and data[0] == 255 and data[1] & 224 == 224,
        ".webm": data.startswith(b"\x1aE\xdf\xa3"),
    }
    if not magic.get(".jpg" if ext == ".jpeg" else ext, data[4:8] == b"ftyp"):
        raise ValueError("media header does not match filename")
    return KINDS[ext]


def decode_request(content_type, data):
    if content_type.partition(";")[0].strip().lower() == "application/json":
        return json.loads(data), []
    if (
        content_type.partition(";")[0].strip().lower() != "multipart/form-data"
        or "\n" in content_type
        or "\r" in content_type
    ):
        raise ValueError("expected JSON or multipart/form-data")
    msg = BytesParser(policy=policy.default).parsebytes(
        b"Content-Type: " + content_type.encode("ascii") + b"\r\n\r\n" + data
    )
    if not msg.is_multipart() or msg.defects:
        raise ValueError("invalid multipart body")
    fields, uploads = {}, []
    for part in msg.iter_parts():
        key = part.get_param("name", header="content-disposition")
        if part.is_multipart() or part.get_content_disposition() != "form-data" or not key:
            raise ValueError("invalid multipart field")
        value = part.get_payload(decode=True)
        if part.get_filename() is not None:
            if not part.get_filename() and not value:
                continue
            if key not in ("first_frame", "references", "reference") or len(uploads) >= 71:
                raise ValueError("expected first_frame or repeated references files")
            ext = Path(part.get_filename()).suffix.lower()
            uploads.append((key, ext, _media_kind(ext, value), value))
        else:
            if key in fields:
                raise ValueError("duplicate field")
            text = value.decode("utf-8")
            fields[key] = (
                json.loads(text)
                if key
                in {
                    "seconds",
                    "fps",
                    "seed",
                    "infer_steps",
                    "steps",
                    "progressive_resolution",
                    "taylor_cache",
                }
                else text
            )
    return fields, uploads


def _public_lora(lora):
    if not lora:
        return None
    out = {}
    if "file" in lora:
        out["file"] = Path(str(lora["file"])).name
    elif "path" in lora:
        out["file"] = Path(str(lora["path"])).name
    if "lora_scale" in lora:
        out["lora_scale"] = lora["lora_scale"]
    elif "scale" in lora:
        out["lora_scale"] = lora["scale"]
    for key in ("meta_scale", "effective_scale", "targets"):
        if key in lora:
            out[key] = lora[key]
    return out


class Jobs:
    def __init__(
        self, output, uploads, profile, default, schemas=None, default_steps=DEFAULT_STEPS, lora=None
    ):
        if type(default_steps) is not int or default_steps < 1:
            raise ValueError("default_steps must be a positive integer")
        self.output, self.uploads, self.profile = output, uploads, profile
        self.default, self.schemas = default, schemas
        self.default_steps = default_steps
        self.lora = _public_lora(lora)
        self.pending = queue.Queue(maxsize=16)
        self.lock = threading.Lock()
        self.records = {}
        self.model = "loading"
        self.stop_event = threading.Event()
        self.stop_file = None
        self.readers = threading.BoundedSemaphore(2)

    @property
    def stopping(self):
        return self.stop_event.is_set() or (self.stop_file is not None and self.stop_file.exists())

    def health(self):
        with self.lock:
            return {
                "profile": self.profile,
                "model": "draining" if self.stopping else self.model,
                "queue_length": self.pending.qsize(),
                "taylor_skip_steps": self.default,
                "default_taylor_skip_steps": self.default or list(TAYLOR_DEFAULT),
                "infer_steps": self.default_steps,
                **({"lora": self.lora} if self.lora else {}),
            }

    def submit(self, fields, uploads):
        if not isinstance(fields, dict) or fields.keys() - CLIENT_FIELDS:
            raise ValueError("unsupported fields. Upload media as multipart files")
        if not isinstance(fields.get("prompt"), str) or len(fields["prompt"]) > 16384:
            raise ValueError("expected a prompt up to 16384 characters")
        if fields.get("aspect_ratio", "16:9") not in ("16:9", "9:16", "1:1", "4:3", "3:4", "21:9"):
            raise ValueError("unsupported aspect ratio")
        seed = fields.get("seed", 42)
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be a uint32")
        if self.stopping or self.pending.full():
            raise queue.Full
        uid = uuid4().hex
        work = self.uploads / uid
        job = {
            "resolution": "540p",
            "seconds": 5.2,
            "fps": 12.5,
            "seed": seed,
            **fields,
            "output": str(self.output / (uid + ".mp4")),
        }
        try:
            if uploads:
                work.mkdir(mode=0o700)
            for i, (field, ext, kind, data) in enumerate(uploads):
                path = work / (str(i) + ext)
                if field == "first_frame":
                    if kind != "image" or "image_path" in job:
                        raise ValueError("expected a single first-frame image")
                    job.setdefault("task", "i2av")
                    job["image_path"] = str(path)
                else:
                    job.setdefault("reference_groups", []).append({kind + "_path": str(path)})
                path.write_bytes(data)
            refs = job.get("reference_groups", [])
            for kind, limit in (("image", 50), ("audio", 10), ("video", 10)):
                if sum(kind + "_path" in ref for ref in refs) > limit:
                    raise ValueError("too many references")
            job = normalize(
                job,
                self.default,
                default_steps=None if self.default_steps == DEFAULT_STEPS else self.default_steps,
            )
            if self.schemas:
                job = validate_schema(job, self.schemas)
            with self.lock:
                if self.stopping or self.pending.full():
                    raise queue.Full
                info = {"id": uid, "status": "queued"}
                self.records[uid] = info
                self.pending.put_nowait((uid, job))
                return info.copy()
        except BaseException:
            shutil.rmtree(work, ignore_errors=True)
            raise

    def status(self, uid):
        with self.lock:
            return self.records[uid].copy() if uid in self.records else None

    def take(self, timeout=0.5):
        try:
            item = self.pending.get(timeout=timeout)
        except queue.Empty:
            return None
        with self.lock:
            self.model = "running"
            self.records[item[0]]["status"] = "running"
        return item

    def finish(self, uid, failed):
        name = uid + ".mp4"
        path = self.output / name
        shutil.rmtree(self.uploads / uid, ignore_errors=True)
        with self.lock:
            self.model = "ready"
            if failed or path.is_symlink() or not path.is_file() or not path.stat().st_size:
                self.records[uid].update(
                    status="failed", error="Generation failed. Check the runner log."
                )
            else:
                self.records[uid].update(status="completed", output="/api/outputs/" + name)
            while len(self.records) > 256:
                del self.records[next(iter(self.records))]
        self.pending.task_done()


class Handler(BaseHTTPRequestHandler):
    server_version = "magi2-kit"

    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    @property
    def jobs(self):
        return self.server.jobs

    def reply(self, status, data, mime="application/json"):
        if not isinstance(data, bytes):
            data = json.dumps(data, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'",
        )
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def do_POST(self):
        if self.path != "/api/jobs":
            return self.reply(404, {"error": "unknown endpoint"})
        origin = self.headers.get("Origin")
        if origin and origin not in (
            "http://" + self.headers.get("Host", ""),
            "https://" + self.headers.get("Host", ""),
        ):
            return self.reply(403, {"error": "cross-origin requests disabled"})
        lengths = self.headers.get_all("Content-Length", [])
        if (
            self.headers.get("Transfer-Encoding")
            or len(lengths) != 1
            or not re.fullmatch("[0-9]{1,12}", lengths[0])
        ):
            return self.reply(411, {"error": "Content-Length required"})
        n = int(lengths[0])
        if not 0 < n <= MAX_BODY:
            return self.reply(413, {"error": "maximum request size is 128 MiB"})
        if not self.jobs.readers.acquire(blocking=False):
            return self.reply(503, {"error": "uploads busy"})
        try:
            raw = self.rfile.read(n)
            if len(raw) != n:
                raise ValueError("short body")
            info = self.jobs.submit(*decode_request(self.headers.get("Content-Type", ""), raw))
        except queue.Full:
            return self.reply(503, {"error": "queue unavailable"})
        except (ValueError, TypeError, OverflowError, RecursionError):
            return self.reply(
                400, {"error": "Invalid parameters or media. Check duration, task and Taylor settings."}
            )
        except OSError:
            LOG.exception("Upload failed")
            return self.reply(500, {"error": "upload failed"})
        finally:
            self.jobs.readers.release()
        self.reply(202, info)

    def do_GET(self):
        path, _, query = self.path.partition("?")
        if path == "/":
            return self.reply(200, self.server.page, "text/html; charset=utf-8")
        if path == "/health":
            return self.reply(200, self.jobs.health())
        if match := re.fullmatch(r"/api/jobs/([a-f0-9]{32})", path):
            info = self.jobs.status(match[1])
            if info:
                return self.reply(200, info)
        if match := re.fullmatch(r"/api/outputs/([a-f0-9]{32}\.mp4)", path):
            return self.video(match[1], query == "download")
        self.reply(404, {"error": "not found"})

    do_HEAD = do_GET

    def video(self, name, download):
        # Never resolve user paths or follow symlinks. Only serve this process's finished jobs.
        info = self.jobs.status(name[:-4])
        if not info or info["status"] != "completed":
            return self.reply(404, {"error": "not found"})
        try:
            fd = os.open(self.jobs.output / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError:
            return self.reply(404, {"error": "not found"})
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            os.close(fd)
            return self.reply(404, {"error": "not found"})
        with os.fdopen(fd, "rb") as video:
            size = st.st_size
            start, end = 0, size - 1
            requested = self.headers.get("Range")
            if requested is not None:
                m = re.fullmatch(r"bytes=(\d{0,18})-(\d{0,18})", requested)
                if m and any(m.groups()):
                    if m[1]:
                        start = int(m[1])
                        if m[2]:
                            end = min(end, int(m[2]))
                    else:
                        start = max(0, size - int(m[2]))
                else:
                    start = size
                if start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
            self.send_response(206 if requested else 200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            if requested:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            if download:
                self.send_header("Content-Disposition", f'attachment; filename="{name}"')
            self.end_headers()
            if self.command == "HEAD":
                return
            video.seek(start)
            left = end - start + 1
            while left and (block := video.read(min(1024**2, left))):
                self.wfile.write(block)
                left -= len(block)


@contextmanager
def listen(
    host, port, output_dir, profile, default, schemas=None, default_steps=DEFAULT_STEPS, lora=None
):
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(prefix=".inputs-", dir=output) as tmp,
        ThreadingHTTPServer((host, port), Handler) as server,
    ):
        server.jobs = Jobs(
            output, Path(tmp), profile, default, schemas, default_steps=default_steps, lora=lora
        )
        server.page = Path(__file__).with_name("index.html").read_bytes()
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.15}, daemon=True
        )
        thread.start()
        try:
            yield server
        finally:
            server.jobs.stop_event.set()
            server.shutdown()
            thread.join()
