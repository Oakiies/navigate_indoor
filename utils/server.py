import socket
from pathlib import Path
from typing import Optional, Tuple


def get_lan_ip() -> str:
    """Best-effort LAN IP discovery for sharing URL to mobile devices."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(('8.8.8.8', 80))
        ip = probe.getsockname()[0]
        if ip and ip != '127.0.0.1':
            return ip
    except Exception:
        pass
    finally:
        probe.close()
    return '127.0.0.1'


def can_use_dev_https() -> bool:
    """Check whether local development HTTPS certificates can be generated."""
    try:
        import cryptography  # noqa: F401
        return True
    except Exception:
        return False


def format_os_error(exc: OSError) -> str:
    details = str(exc) or exc.__class__.__name__
    extras = []
    winerror = getattr(exc, 'winerror', None)
    errno_value = getattr(exc, 'errno', None)
    if winerror is not None:
        extras.append(f'WinError {winerror}')
    if errno_value is not None and errno_value != winerror:
        extras.append(f'errno {errno_value}')
    if extras:
        return f"{details} ({', '.join(extras)})"
    return details


def can_bind_server(host: str, port: int) -> Tuple[bool, Optional[OSError]]:
    family = socket.AF_INET6 if ':' in str(host) and host != '0.0.0.0' else socket.AF_INET
    probe = socket.socket(family, socket.SOCK_STREAM)
    try:
        probe.bind((host, int(port)))
        return True, None
    except OSError as exc:
        return False, exc
    finally:
        probe.close()


def resolve_server_binding(requested_host: str, requested_port: int, max_port_tries: int = 10) -> dict:
    """
    Find a host/port that the current process can bind before booting Flask.
    Avoids opaque WinError 10013/10048 failures when the default port is blocked.
    """
    normalized_host = str(requested_host or '127.0.0.1').strip() or '127.0.0.1'
    requested_port = int(requested_port)
    candidate_hosts = [normalized_host]

    if normalized_host == '0.0.0.0':
        candidate_hosts.append('127.0.0.1')

    failures = []
    for host in candidate_hosts:
        for port in range(requested_port, requested_port + max_port_tries):
            ok, exc = can_bind_server(host, port)
            if ok:
                fallback_reason = None
                if host != normalized_host or port != requested_port:
                    reason = format_os_error(failures[0][2]) if failures else 'requested socket unavailable'
                    fallback_reason = (
                        f"Requested {normalized_host}:{requested_port} was unavailable ({reason}). "
                        f"Using {host}:{port} instead."
                    )
                return {
                    'host': host,
                    'port': port,
                    'fallback_reason': fallback_reason,
                }
            failures.append((host, port, exc))

    detail_lines = [
        f" - {host}:{port} -> {format_os_error(exc)}"
        for host, port, exc in failures
    ]
    raise OSError(
        "Unable to find a usable server binding.\n"
        + "\n".join(detail_lines)
    )


def prepare_dev_ssl_context(bind_host: str, lan_ip: str, dev_ssl_basename: Path) -> Tuple[Optional[tuple], Optional[str]]:
    """
    Create or reuse a persistent self-signed certificate pair in the project
    directory so Flask startup does not depend on writable temp files.
    """
    if not can_use_dev_https():
        return None, 'Missing dependency: cryptography'

    cert_file = dev_ssl_basename.with_suffix('.crt')
    key_file = dev_ssl_basename.with_suffix('.key')

    try:
        dev_ssl_basename.parent.mkdir(parents=True, exist_ok=True)
        cert_missing = not cert_file.exists() or cert_file.stat().st_size == 0
        key_missing = not key_file.exists() or key_file.stat().st_size == 0
        if cert_missing or key_missing:
            from werkzeug.serving import make_ssl_devcert

            cert_host = 'localhost'
            if bind_host not in {'0.0.0.0', '127.0.0.1', '::', '::1'}:
                cert_host = bind_host
            elif lan_ip and lan_ip != '127.0.0.1':
                cert_host = lan_ip

            make_ssl_devcert(str(dev_ssl_basename), host=cert_host)
        return (str(cert_file), str(key_file)), None
    except Exception as exc:
        return None, (
            f"Unable to prepare local HTTPS certificate in {dev_ssl_basename.parent}: "
            f"{format_os_error(exc)}"
        )
