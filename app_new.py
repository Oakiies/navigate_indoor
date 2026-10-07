"""Flask entry point — thin orchestration only."""
import sys
import threading
import traceback
from pathlib import Path

# Force UTF-8 console output before anything else can print.
#
# Windows picks the console encoding from the system locale (cp874 on a Thai
# install), which cannot represent characters this codebase already prints -
# the EKF smoother logs a degree sign on every initialization, and various
# diagnostics use arrows and math symbols. Encoding one of those raises
# UnicodeEncodeError ("character maps to <undefined>") from inside print(),
# which would kill the navigation worker thread over a log line. Chasing the
# individual characters is not a fix: the next one anybody types brings it
# back. errors='replace' is the final backstop so an exotic glyph degrades to
# '?' instead of taking the server down.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding='utf-8', errors='replace')
    except (AttributeError, ValueError):
        pass  # already wrapped/redirected by the host - leave it alone

from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from werkzeug.exceptions import HTTPException

from api.navigation import navigation_bp
from api.localization import localization_bp
from api.floors import floors_bp
from api.debug import debug_bp
from services.floor_service import initialize_system
from utils.server import resolve_server_binding, prepare_dev_ssl_context, get_lan_ip
import config

app = Flask(__name__, static_folder='static', template_folder='static')
CORS(app)

# ── Lazy initialization ──────────────────────────────────────────────────────
# initialize_system() loads ML models and keyframe databases (can take minutes).
# Running it in a background thread lets Flask start accepting requests
# immediately — the UI shows a "Loading..." page until init completes.

_init_done  = threading.Event()
_init_error: Exception | None = None


def _bg_init():
    global _init_error
    try:
        initialize_system()
    except Exception as exc:
        _init_error = exc
        traceback.print_exc()
    finally:
        _init_done.set()


_LOADING_HTML = """<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8">
  <meta http-equiv="refresh" content="4">
  <title>Loading — Indoor Navigation</title>
  <style>
    body{margin:0;background:#0f172a;color:#e2e8f0;font-family:Inter,sans-serif;
         display:flex;align-items:center;justify-content:center;height:100vh}
    .card{text-align:center;max-width:400px;padding:2rem}
    h2{margin:0 0 .5rem;font-size:1.4rem}
    p{color:#94a3b8;font-size:.9rem;margin:.25rem 0}
    .dot{display:inline-block;width:8px;height:8px;border-radius:50%;
         background:#6366f1;margin:0 3px;animation:bounce .9s infinite}
    .dot:nth-child(2){animation-delay:.15s}
    .dot:nth-child(3){animation-delay:.3s}
    @keyframes bounce{0%,80%,100%{transform:translateY(0)}40%{transform:translateY(-10px)}}
  </style>
</head>
<body>
  <div class="card">
    <h2>Indoor Navigation</h2>
    <p>Loading models and keyframe database&hellip;</p>
    <p style="margin-top:1rem"><span class="dot"></span><span class="dot"></span><span class="dot"></span></p>
    <p style="margin-top:1.5rem;font-size:.75rem;color:#475569">Page refreshes automatically</p>
  </div>
</body>
</html>"""

app.register_blueprint(navigation_bp)
app.register_blueprint(localization_bp)
app.register_blueprint(floors_bp)
app.register_blueprint(debug_bp)


@app.errorhandler(Exception)
def handle_api_exception(exc):
    if not request.path.startswith('/api/'):
        if isinstance(exc, HTTPException):
            return exc
        raise exc

    if isinstance(exc, HTTPException):
        status_code = int(exc.code or 500)
        message = str(exc.description or 'HTTP error')
    else:
        status_code = 500
        message = str(exc) or 'Internal server error'

    print(f"[ERROR] {request.method} {request.path} -> {status_code}: {message}")
    traceback.print_exc()

    return jsonify({'success': False, 'error': message, 'status_code': status_code}), status_code


@app.route('/healthz')
def healthz():
    return jsonify({
        'status': 'ok' if _init_done.is_set() and _init_error is None else 'initializing',
        'ready': _init_done.is_set() and _init_error is None,
        'init_error': str(_init_error) if _init_error else None,
        'retrieval_mode': getattr(config, 'APP_RETRIEVAL_MODE', None),
    })


@app.route('/')
def index():
    if not _init_done.is_set():
        return _LOADING_HTML, 503
    if _init_error:
        return jsonify({'error': str(_init_error)}), 500
    return app.send_static_file('index_tailwind.html')


@app.route('/live-camera')
def live_camera():
    if not _init_done.is_set():
        return _LOADING_HTML, 503
    return app.send_static_file('live_camera.html')


if __name__ == '__main__':
    try:
        binding = resolve_server_binding(config.SERVER_HOST, config.SERVER_PORT)
    except OSError as exc:
        print("\n" + "=" * 50)
        print("[ERROR] Indoor Navigation Web Server")
        print("=" * 50)
        print(f"[!] Requested bind: {config.SERVER_HOST}:{config.SERVER_PORT}")
        print(str(exc))
        print("=" * 50 + "\n")
        raise SystemExit(1)

    lan_ip = get_lan_ip()
    effective_host = binding['host']
    effective_port = binding['port']
    ssl_context = None
    https_warning = None

    if config.ENABLE_HTTPS:
        ssl_context, https_warning = prepare_dev_ssl_context(effective_host, lan_ip, config.DEV_SSL_BASENAME)

    effective_https = ssl_context is not None
    scheme = 'https' if effective_https else 'http'

    print("\n" + "=" * 50)
    print("[*] Indoor Navigation Web Server")
    print("=" * 50)
    print(f"[+] Local URL : {scheme}://localhost:{effective_port}")
    if effective_host == '0.0.0.0':
        print(f"[+] LAN URL   : {scheme}://{lan_ip}:{effective_port}")
    else:
        print(f"[!] LAN URL   : unavailable while bound to {effective_host}")
    print(f"[+] Bind Host : {effective_host}")
    if binding['fallback_reason']:
        print(f"[!] Binding   : {binding['fallback_reason']}")
    if effective_https:
        print(f"[+] HTTPS     : enabled ({Path(ssl_context[0]).name})")
    elif config.ENABLE_HTTPS:
        print("[!] HTTPS     : requested but unavailable")
        if https_warning:
            print(f"[!] Reason    : {https_warning}")
        print("[!] Falling back to HTTP.")
    else:
        print("[!] HTTPS     : disabled")
        print("[!] Mobile camera may be blocked on some browsers if not HTTPS.")
    print("=" * 50 + "\n")

    # Start model/keyframe initialization in background so Flask can serve immediately
    threading.Thread(target=_bg_init, daemon=True, name='init').start()

    run_kwargs = {
        'debug': config.APP_DEBUG,
        'use_reloader': False,
        'threaded': True,
        'host': effective_host,
        'port': effective_port
    }
    if effective_https:
        run_kwargs['ssl_context'] = ssl_context

    app.run(**run_kwargs)
