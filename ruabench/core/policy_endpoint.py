"""Parse the same policy server URL for client connections and suite preflight."""

from dataclasses import dataclass
from urllib.parse import urlsplit

DEFAULT_WS_PATH = "/ws"


@dataclass(frozen=True)
class PolicyEndpoint:
    url: str
    scheme: str
    hostname: str
    port: int
    host_header: str
    ws_path: str

    @classmethod
    def parse(cls, url: str, *, port: int | None = None) -> "PolicyEndpoint":
        if not isinstance(url, str) or any(ch.isspace() for ch in url):
            raise ValueError("endpoint must be an HTTP(S) or WS(S) URL")
        parsed = urlsplit(url)
        if (
            parsed.scheme not in {"http", "https", "ws", "wss"}
            or not parsed.hostname
            or parsed.username is not None
            or "?" in url
            or "#" in url
        ):
            raise ValueError(
                "endpoint must be an HTTP(S) or WS(S) URL without credentials, query or fragment"
            )
        host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
        default_port = 443 if parsed.scheme in {"https", "wss"} else 80
        if port is None:
            port = parsed.port
            if port is None:
                port = default_port
            if parsed.netloc.endswith(":"):
                raise ValueError("endpoint has an empty port")
        else:
            url = parsed._replace(netloc=f"{host}:{port}").geturl()
        if not 1 <= port <= 65535:
            raise ValueError("policy server port must be between 1 and 65535")
        return cls(
            url=url,
            scheme=parsed.scheme,
            hostname=parsed.hostname,
            port=port,
            host_header=host if port == default_port else f"{host}:{port}",
            ws_path=parsed.path.rstrip("/") or DEFAULT_WS_PATH,
        )
