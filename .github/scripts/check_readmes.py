"""Check README links and image variants offline, from the repository root."""

import re
import sys
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

READMES = ("README.md", "README.zh-CN.md")
MISC = "https://raw.githubusercontent.com/RLinf/misc/"
PINNED = re.compile(
    r"[0-9a-f]{40}/ruabench/readme/(?:[\w.-]+/)*[\w.-]+\.(?:svg|png|gif|jpe?g|webp)"
)
LINK = re.compile(r'(!?)\[[^\]\n]*\]\(\s*(<[^>\n]+>|[^)\s]*)(?:\s+"[^"]*")?\)')


def is_image(path: Path) -> bool:
    """Catch empty files, LFS pointers and wrong file types without an image library."""
    suffix = path.suffix.lower()
    if suffix == ".svg":
        return ET.parse(path).getroot().tag.rsplit("}", 1)[-1] == "svg"
    with path.open("rb") as stream:
        header = stream.read(16)
    return {
        ".png": header.startswith(b"\x89PNG\r\n\x1a\n"),
        ".gif": header.startswith((b"GIF87a", b"GIF89a")),
        ".jpg": header.startswith(b"\xff\xd8\xff"),
        ".jpeg": header.startswith(b"\xff\xd8\xff"),
        ".webp": header.startswith(b"RIFF") and header[8:12] == b"WEBP",
    }.get(suffix, False)


class Readme(HTMLParser):
    def __init__(self, path: Path):
        super().__init__()
        self.path = path
        self.errors = []
        self.links = set()
        self.picture = None

    def error(self, message):
        self.errors.append(f"{self.path}:{self.getpos()[0]}: {message}")

    def check(self, url, *, image):
        try:
            parts = urlsplit(url)
            if parts.netloc or parts.scheme:
                # Never fetch PR-supplied URLs. Check the structure of our own media pins.
                if image and url.startswith(MISC):
                    if not PINNED.fullmatch(url[len(MISC) :]) or ".." in parts.path.split("/"):
                        self.error(f"expected a pinned RLinf/misc readme image: {url}")
                return
            if not parts.path and not image:
                return
            target = (self.path.parent / unquote(parts.path)).resolve()
            if not target.is_relative_to(Path.cwd()):
                self.error(f"path outside repository: {url}")
            elif image and (not target.is_file() or not is_image(target)):
                self.error(f"missing or invalid image: {url}")
            elif not image:
                self.links.add(target)
                if not target.exists():
                    self.error(f"missing link target: {url}")
        except (OSError, RuntimeError, ValueError, ET.ParseError) as exc:
            self.error(f"invalid reference {url}: {exc}")

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a":
            self.check(attrs.get("href") or "", image=False)
        elif tag == "picture":
            self.picture = {}
        elif tag in ("img", "source"):
            if tag == "img" or "src" in attrs:
                self.check(attrs.get("src") or "", image=True)
                if tag == "img" and self.picture is not None:
                    self.picture["img"] = attrs.get("src")
            if "srcset" in attrs or (tag == "source" and self.picture is not None):
                srcset = attrs.get("srcset") or ""
                for candidate in srcset.split(","):
                    self.check(candidate.split()[0] if candidate.strip() else "", image=True)
                theme = re.search(r"prefers-color-scheme:\s*(dark|light)", attrs.get("media") or "")
                if theme and self.picture is not None:
                    self.picture[theme[1]] = srcset

    def handle_endtag(self, tag):
        if tag == "picture" and self.picture is not None:
            if not self.picture.get("img"):
                self.error("picture missing fallback img")
            dark, light = self.picture.get("dark"), self.picture.get("light")
            if not dark or not light or dark == light:
                self.error("picture needs distinct dark and light sources")
            self.picture = None

    def run(self):
        try:
            text = self.path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            self.error(str(exc))
            return self.errors
        # Omit fenced examples and comments while preserving diagnostic line numbers.
        text = re.sub(r"(?ms)^```.*?^```|<!--.*?-->", lambda m: "\n" * m[0].count("\n"), text)
        for line in text.splitlines(keepends=True):
            line = re.sub(r"`[^`\n]*`", "", line)
            for image, url in LINK.findall(line):
                self.check(url.strip("<>"), image=bool(image))
            self.feed(line)
        self.close()
        if self.picture is not None:
            self.error("unclosed picture")
        for other in READMES:
            if self.path.name != other and Path(other).resolve() not in self.links:
                self.error(f"missing language switch to {other}")
        return self.errors


if __name__ == "__main__":
    errors = [error for name in READMES for error in Readme(Path(name)).run()]
    if errors:
        sys.exit("\n".join(errors))
    print("README language links and images passed offline checks.")
