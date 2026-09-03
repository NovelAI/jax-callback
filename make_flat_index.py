"""Generate flat (PEP 503 style) index pages for a set of release assets.

The pages link to the assets under a GitHub release download URL with sha256
fragments, so the release can be used as a ``--find-links`` source by pip and uv:

    uv pip install --find-links https://github.com/<repo>/releases/download/<tag>/index.html jax-callback

Writes ``index.html`` listing every asset, plus one ``index-<local>.html`` per
local version label (e.g. ``index-cu12.8.html``) so a single CUDA flavour can be
selected without a ``==X.Y.Z+cuNN.N`` pin.

Usage: make_flat_index.py BASE_URL OUT_DIR ASSET...
"""
import hashlib
import html
import pathlib
import sys
from urllib.parse import quote


def wheel_local_version(name: str) -> str | None:
    parts = name.split("-")
    if len(parts) != 5 or not name.endswith(".whl"):
        return None
    _, _, local = parts[1].partition("+")
    return local or None


def render(title: str, comment: str, base_url: str, assets: list[pathlib.Path]) -> str:
    links = []
    for p in assets:
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        href = base_url + quote(p.name) + "#sha256=" + sha
        links.append(f'    <a href="{html.escape(href)}">{html.escape(p.name)}</a><br>')
    return "\n".join([
        "<!DOCTYPE html>",
        f'<html><head><meta charset="utf-8"><title>{html.escape(title)}</title></head><body>',
        f"    <!-- {comment}; use with --find-links -->",
        *links,
        "</body></html>",
        "",
    ])


def main() -> None:
    base_url, out_dir, *files = sys.argv[1:]
    if not base_url.endswith("/"):
        base_url += "/"
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    assets = sorted(pathlib.Path(f) for f in files if f.endswith((".whl", ".tar.gz")))

    pages = {"index.html": (assets, "flat index for jax-callback")}
    for local in sorted({v for v in map(lambda p: wheel_local_version(p.name), assets) if v}):
        subset = [p for p in assets if wheel_local_version(p.name) == local]
        pages[f"index-{local}.html"] = (subset, f"flat index for jax-callback (+{local} wheels only)")

    for name, (subset, comment) in pages.items():
        page = render("jax-callback index", f"{comment}, assets from {base_url}", base_url, subset)
        (out / name).write_text(page)
        print(f"== {out / name}")
        print(page)


if __name__ == "__main__":
    main()
