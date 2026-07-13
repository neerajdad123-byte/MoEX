#!/usr/bin/env python3
# =============================================================================
# MoEx model downloader -- STOP / RESUME safe, standard-library only.
#
# Default: downloads Qwen3-30B-A3B (Q4_K_M, ~18.6 GB) from bartowski's
# GGUF repo. The whole point is that you can STOP it (Ctrl+C) and RESUME it
# (just re-run) without losing progress, because it streams into <file>.part
# and continues via an HTTP Range request from the exact byte offset.
#
#   python download_model.py                      # download (or resume) default
#   python download_model.py --model O/R --file X.gguf
#   python download_model.py --branch main
#   python download_model.py --verify             # print sha256 when done
#   python download_model.py --self-test          # verify the resume logic locally
#
# STOP  : press Ctrl+C any time. Partial bytes stay in <file>.part.
# RESUME: re-run the same command. It sees <file>.part and continues.
# Requires: Python 3.8+ and network access to huggingface.co.
# =============================================================================
import argparse
import os
import sys
import time
import signal
import hashlib
import threading
import tempfile
import random
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

CHUNK = 1 << 16                      # 64 KiB stream buffer
DEFAULT_REPO = "bartowski/Qwen_Qwen3-30B-A3B-GGUF"
DEFAULT_FILE = "Qwen_Qwen3-30B-A3B-Q4_K_M.gguf"
HF_RESOLVE = "https://huggingface.co/{repo}/resolve/{branch}/{file}"


# -----------------------------------------------------------------------------
# Small helpers
# -----------------------------------------------------------------------------
def _human(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024 or unit == "TiB":
            return f"{n:.2f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


# -----------------------------------------------------------------------------
# Core: resumable download. This is the only piece the self-test exercises.
# -----------------------------------------------------------------------------
class _Stop(Exception):
    """Raised on a clean user/forced stop so callers can leave .part intact."""


def _open_with_range(url: str, resume_from: int):
    """urlopen with manual redirect-following that re-pins Range.

    Returns the final response, or an HTTPError (so callers handle 416).
    """
    seen = 0
    while seen < 5:  # guard against redirect loops
        req = Request(url)
        if resume_from:
            req.add_header("Range", f"bytes={resume_from}-")
        try:
            resp = urlopen(req, timeout=30)
        except HTTPError as e:
            return e
        if 300 <= resp.status < 400 and resp.headers.get("Location"):
            url = resp.headers["Location"]
            if url.startswith("/"):
                from urllib.parse import urlparse
                p = urlparse(resp.geturl())
                url = f"{p.scheme}://{p.netloc}{url}"
            resp.close()
            seen += 1
            continue
        return resp
    raise URLError("too many redirects")


def resumable_download(
    url: str,
    final_path: str,
    *,
    stop_event: "threading.Event | None" = None,
    on_progress=None,
    interrupt_after: "int | None" = None,   # self-test only
):
    """Download `url` -> `final_path`, resuming from `<final_path>.part` if present.

    - stop_event     : if set, raises _Stop after the current chunk (clean stop).
    - interrupt_after: self-test only -- raise _Stop after this many bytes.
    Returns final_path on success; raises _Stop on stop.
    """
    part = final_path + ".part"
    resume_from = os.path.getsize(part) if os.path.exists(part) else 0

    req = Request(url)
    if resume_from:
        req.add_header("Range", f"bytes={resume_from}-")

    # HF resolve URLs 302-redirect to a CDN; stock urllib may drop the
    # Range header across that redirect and silently restart from 0. Follow
    # redirects manually so Range is always re-applied to the next hop.
    resp = _open_with_range(url, resume_from)
    if isinstance(resp, HTTPError):
        if resp.code == 416:  # range not satisfiable -> already complete
            if os.path.exists(part) and not os.path.exists(final_path):
                os.rename(part, final_path)
            return final_path
        raise resp

    # If we asked to resume but the server ignored Range (200, not 206),
    # restart cleanly from byte 0 so we never append a duplicate.
    if resume_from and resp.status != 206:
        resume_from = 0
        resp.close()
        resp = _open_with_range(url, 0)

    total = int(resp.headers.get("Content-Length", 0)) + resume_from
    mode = "ab" if resume_from else "wb"
    written = resume_from
    t0 = time.time()

    try:
        with open(part, mode) as f:
            while True:
                if stop_event is not None and stop_event.is_set():
                    raise _Stop()
                if interrupt_after is not None and written >= interrupt_after:
                    raise _Stop()
                buf = resp.read(CHUNK)
                if not buf:
                    break
                f.write(buf)
                written += len(buf)
                if on_progress and written % (1 << 20) == 0:
                    dt = max(time.time() - t0, 1e-6)
                    on_progress(written, total, (written - resume_from) / dt)
        resp.close()
    except _Stop:
        try:
            resp.close()
        except Exception:
            pass
        raise  # caller keeps .part for resume

    # COMPLETION VERIFY: HF's CDN sometimes closes the stream early
    # (a transient error body, or a plain 200 + short EOF) and urllib
    # treats that as "done". If we write FEWER bytes than the server's
    # Content-Length promised, the file is TRUNCATED -- don't call
    # it done. Keep .part so the next run resumes the rest.
    if total and written < total:
        try:
            resp.close()
        except Exception:
            pass
        raise _Stop(f"incomplete: {written}/{total} bytes; kept .part to resume")

    # os.replace: atomic on POSIX AND overwrites on Windows (os.rename
    # would raise FileExistsError there). This makes re-running on a
    # completed file a safe no-op instead of a crash.
    os.replace(part, final_path)
    return final_path


# -----------------------------------------------------------------------------
# Self-test: a tiny local Range-capable server proves the resume path.
# -----------------------------------------------------------------------------
class _RangeHandler:
    """Minimal HTTP handler that serves one directory WITH Range support."""

    def __init__(self, directory: str):
        self.directory = directory

    def __call__(self, *args, **kwargs):
        import http.server

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                path = os.path.join(
                    self.server.directory,
                    os.path.basename(self.path.split("?")[0]),
                )
                if not os.path.exists(path):
                    self.send_error(404)
                    return
                size = os.path.getsize(path)
                rng = self.headers.get("Range")
                with open(path, "rb") as fh:
                    if rng and rng.startswith("bytes="):
                        start = int(rng[6:].split("-")[0])
                        fh.seek(start)
                        data = fh.read()
                        self.send_response(206)
                        self.send_header("Content-Range",
                                        f"bytes {start}-{size - 1}/{size}")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                    else:
                        data = fh.read()
                        self.send_response(200)
                        self.send_header("Content-Length", str(size))
                        self.end_headers()
                        self.wfile.write(data)

            def log_message(self, *a):
                pass

        return H(*args, **kwargs)


def self_test() -> None:
    import socketserver

    d = tempfile.mkdtemp()
    src = os.path.join(d, "model.bin")
    data = bytes(random.getrandbits(8) for _ in range(500_000))  # 500 KiB
    with open(src, "wb") as f:
        f.write(data)

    import http.server
    httpd = socketserver.TCPServer(
        ("127.0.0.1", 0), _RangeHandler(directory=d)
    )
    httpd.directory = d
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    url = f"http://127.0.0.1:{port}/model.bin"
    out = os.path.join(d, "out.bin")

    # 1) interrupt at ~40% to simulate a user Ctrl+C mid-download
    try:
        resumable_download(url, out, interrupt_after=int(len(data) * 0.4))
    except _Stop:
        pass
    part = out + ".part"
    assert os.path.exists(part), "partial .part was not created on stop"
    psize = os.path.getsize(part)
    assert 0 < psize < len(data), f"partial size unexpected: {psize}"

    # 2) resume to completion
    resumable_download(url, out)
    assert os.path.exists(out) and not os.path.exists(part), "resume did not finish"
    with open(out, "rb") as f:
        got = f.read()
    assert got == data, "resumed content does NOT match original (corruption!)"

    # 3) re-running on a completed file must be a safe no-op
    resumable_download(url, out)
    httpd.shutdown()
    print(f"SELF-TEST PASS: resume reassembled {_human(len(data))} byte-for-byte "
          f"(stopped at {_human(psize)}, resumed the rest).")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def _progress(written: int, total: int, rate: float) -> None:
    pct = (written / total * 100) if total else 0.0
    bar = "#" * int(pct / 5)
    sys.stdout.write(
        f"\r  {pct:5.1f}%  {_human(written)}/{_human(total)}  "
        f"{_human(rate)}/s  [{bar:<20}]"
    )
    sys.stdout.flush()


def main() -> None:
    ap = argparse.ArgumentParser(
        description="MoEx model downloader (STOP / RESUME safe, stdlib only)"
    )
    ap.add_argument("--model", default=DEFAULT_REPO,
                    help="HF repo, e.g. bartowski/Qwen_Qwen3-30B-A3B-GGUF")
    ap.add_argument("--file", default=DEFAULT_FILE,
                    help="GGUF filename inside the repo")
    ap.add_argument("--branch", default="main")
    ap.add_argument("--out", default=None, help="output path (default: <file>)")
    ap.add_argument("--self-test", action="store_true",
                    help="verify the resume logic locally (no network)")
    ap.add_argument("--verify", action="store_true",
                    help="print sha256 of the result when done")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    url = HF_RESOLVE.format(repo=args.model, branch=args.branch, file=args.file)
    final = args.out or args.file

    # RECOVER FROM A PREVIOUS TRUNCATED "DONE": an earlier run may
    # have written a short file to `final` (HF CDN closed the stream
    # early with a 200+short-EOF). Such a file is corrupt. If it
    # exists and is tiny OR its size can't be confirmed against the
    # server, delete it so the fresh run resumes cleanly from .part.
    try:
        if os.path.exists(final):
            sz = os.path.getsize(final)
            head = urlopen(Request(url), timeout=20)
            expect = int(head.headers.get("Content-Length", 0)) or 0
            head.close()
            if expect and sz < expect:
                os.remove(final)  # corrupt/truncated -> drop it
                print(f"  (removed corrupt {final}: {_human(sz)} < "
                      f"expected {_human(expect)}; resuming)")
    except Exception:
        pass  # network/pre-check hiccup: let the downloader handle it

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())

    print(f"MoEx download: {args.model}/{args.file}")
    print(f"  -> {final}   (Ctrl+C to STOP, re-run the command to RESUME)")
    try:
        resumable_download(url, final, stop_event=stop, on_progress=_progress)
    except _Stop:
        print(f"\n\nSTOPPED. Partial saved to {final}.part -- re-run to resume.")
        return
    except (URLError, HTTPError, OSError) as e:
        print(f"\nNETWORK ERROR: {e}. Re-run the same command to resume.")
        return

    print(f"\n\nDONE: {final}  ({_human(os.path.getsize(final))})")
    if args.verify:
        print("  sha256:", sha256_file(final))


if __name__ == "__main__":
    main()
