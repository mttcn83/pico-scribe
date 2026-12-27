"""Package the reader as one offline HTML document plus its matching Nano.bin.

No server, installation, package manager or network access is required at runtime.
Build only from trusted local project files and the portable build from source/build.py.
"""
from argparse import ArgumentParser
from base64 import b64encode
from hashlib import sha256
from html import escape
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "studio"


def inline_file(name: str, media_type: str) -> str:
    data = b64encode((WEB / name).read_bytes()).decode("ascii")
    return f"data:{media_type};base64,{data}"


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old[:70]!r}")
    return source.replace(old, new, 1)


def script(name: str) -> str:
    """The project uses only named, line-local imports, and direct exports."""
    text = (WEB / name).read_text(encoding="utf8")
    text = re.sub(r"^import \{[^}]*\} from '\./[a-z]+\.js';\s*$", "", text, flags=re.M)
    text = re.sub(r"^export (?=(?:const|class|function|async function) )", "", text, flags=re.M)
    if re.search(r"^(?:export|import)\s|</script", text, flags=re.I | re.M):
        raise ValueError(f"Unsupported module syntax in {name}")
    return text


def inline_hash(text: str) -> str:
    return "'sha256-" + b64encode(sha256(text.encode("utf8")).digest()).decode("ascii") + "'"


def build(portable: Path, out: Path) -> Path:
    model = portable.with_name("Nano.bin")
    if out.suffix.lower() != ".html" or out.resolve() in [portable.resolve(), (WEB / "index.html").resolve()]:
        raise ValueError("Choose a new HTML filename for the reading studio.")
    source = portable.read_text(encoding="utf8")
    opening = '<script id="worker" type="text/plain">'
    worker, marker, _ = source.partition(opening)[2].partition("</script>")
    if not marker or "WebAssembly.instantiate" not in worker or "const assets=" not in worker:
        raise ValueError("Build Nano.html from the matching portable sources first.")
    size = model.stat().st_size
    if not size or str(size) not in source:
        raise ValueError("Nano.html and Nano.bin disagree on the model size.")

    html = (WEB / "index.html").read_text(encoding="utf8")
    css = (WEB / "app.css").read_text(encoding="utf8")
    for font in ["albert.woff2", "newsreader.woff2"]:
        css = replace_once(css, f"url({font})", f"url({inline_file(font, 'font/woff2')})")
    html = re.sub(r'  <link rel="preload" as="font".*>\n', "", html)
    html = replace_once(html, '<link rel="stylesheet" href="app.css">', f"<style>{css}</style>")
    for image in ["scribe.svg", "lake.svg"]:
        html = html.replace(f'"{image}"', '"' + inline_file(image, "image/svg+xml") + '"')

    html = replace_once(
        html, '<a href="/notices.txt" target="_blank" rel="noopener">Model notices</a>',
        '<input type="file" id="model" hidden><button id="notices">Notices</button>',
    )
    notices = "\n\n".join(
        path.read_text(encoding="utf8")
        for path in [ROOT / "NOTICES.txt", WEB / "albert-sans-OFL.txt", WEB / "newsreader-OFL.txt"]
    )
    html = replace_once(
        html, "</body>",
        '<dialog id="license" aria-labelledby="license-title">'
        '<div class="dialog-head"><h2 id="license-title">Model and font notices</h2>'
        '<button data-close>Close</button></div><div style="white-space:pre-wrap;overflow-wrap:anywhere">'
        + escape(notices) + '</div></dialog></body>',
    )
    html = replace_once(
        html, '<div id="reader-guide">',
        '<div id="reader-guide"><p>Choose the Nano.bin file supplied with this page. '
        'The model runs locally in this tab. If your browser blocks the microphone for offline pages, '
        'use Open audio to transcribe an existing recording.</p>'
        '<button id="model-picker" class="outline">Choose model file</button>',
    )

    code = "\n".join(script(name) for name in ["speech.js", "capture.js", "passages.js", "portable.js", "metrics.js", "app.js"])
    code += "\n$('notices').onclick = () => $('license').showModal();\n"
    worklet = script("meter.js")
    html = replace_once(
        html, '<script type="module" src="app.js"></script>',
        f'<script type="text/plain" id="offline-worker" data-bytes="{size}">{worker}</script>\n'
        + f'<script type="text/plain" id="offline-worklet">{worklet}</script>\n'
        + f'<script type="module">{code}</script>',
    )
    # Browser checks the inline module against the final source hash. The only
    # worker scripts originate from the two non-executing local text elements.
    csp = (
        "default-src 'none'; base-uri 'none'; form-action 'none'; "
        f"script-src {inline_hash(code)} 'wasm-unsafe-eval' blob:; worker-src blob:; "
        "style-src 'unsafe-inline'; img-src data:; font-src data:; media-src blob:; connect-src 'none'"
    )
    html = replace_once(html, '<meta charset="utf-8">', '<meta charset="utf-8">\n'
                        f'  <meta http-equiv="Content-Security-Policy" content="{csp}">')
    if re.search(r'<(?:script|link|img)\b[^>]*\b(?:href|src)="(?!data:)', html, re.I):
        raise ValueError("The offline document still has an external resource.")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf8", newline="\n")
    return out


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--portable", type=Path, default=ROOT / "portable" / "Nano.html")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    output = build(args.portable, args.out or args.portable.with_name("Pico Scribe.html"))
    print(f"Built {output} ({output.stat().st_size:,} bytes). Include the matching Nano.bin.")

