"""Generate the hosted studio from the exact shipped offline app, using only the standard library."""
from pathlib import Path
import argparse
import base64
import hashlib
import json
import shutil

HERE = Path(__file__).resolve().parent
DIR = HERE.parent


def script_hash(value):
    digest = hashlib.sha256(value.encode()).digest()
    return "'sha256-" + base64.b64encode(digest).decode() + "'"


def replace_once(value, before, after):
    if value.count(before) != 1:
        raise ValueError(f"Unexpected studio template near {before[:50]}")
    return value.replace(before, after, 1)


def build(portable, dest):
    dest.mkdir(parents=True, exist_ok=True)
    model = portable / 'Nano.bin'
    size = model.stat().st_size
    with model.open('rb') as stream:
        sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    expected = json.loads((DIR/'release.json').read_bytes())['files']['Nano.bin']
    if size != expected['bytes'] or sha != expected['sha256']:
        raise ValueError('Model does not match the release manifest.')
    parts = []
    with model.open('rb') as stream:
        while raw := stream.read(12 * 1024 * 1024):
            checksum = hashlib.sha256(raw).hexdigest()
            name = f'model/{checksum}.bin'
            (dest / name).parent.mkdir(exist_ok=True)
            (dest / name).write_bytes(raw)
            parts.append(dict(path=name, sha256=checksum, size=len(raw)))
    manifest = dict(file=sha + '.bin', size=size, megabytes=round(size/1e6), parts=parts)
    html = (portable/'Pico Scribe.html').read_text(encoding='utf8')
    if f'data-bytes="{size}"' not in html:
        raise ValueError('Inconsistent model and studio release')
    head, sep, tail = html.partition('<script type="module">')
    code, close, rest = tail.partition('</script>')
    if not sep or not close or script_hash(code) not in head:
        raise ValueError('Studio module has an unexpected digest')
    loader = (HERE/'load-model.js').read_text(encoding='utf8')
    loader = replace_once(loader, '__PLAN__', json.dumps(manifest, separators=(',', ':')))
    patched = replace_once(code, "selecting: 'Choose Nano.bin',",
                           "selecting: 'Load model', fetching: 'Cancel download',")
    patched = replace_once(patched, "if (state === 'selecting') return $('model').click();",
                           "if (state === 'fetching') return transfer?.abort();\n"
                           "  if (state === 'selecting') return void prepareModel(true);")
    start = patched.index("      controls('selecting');", patched.index("async function connect()"))
    end = patched.index("      return;", start)
    patched = patched[:start] + "      await prepareModel(false);\n" + patched[end:]
    patched = replace_once(patched, "window.addEventListener('pagehide', () => {",
                           "window.addEventListener('pagehide', () => {\n  transfer?.abort();")
    patched = loader + '\n' + patched
    head = replace_once(head, script_hash(code), script_hash(patched))
    head = replace_once(head, "connect-src 'none'", "connect-src 'self'")
    rest = replace_once(rest, 'href="#page" class="brand"', 'href="../" class="brand"')
    rest = replace_once(rest, 'Choose the Nano.bin file supplied with this page.',
                        'Press Load model to download Pico Scribe. If you already have the matching Nano.bin, choose it below.')
    (dest/'index.html').write_text(head+sep+patched+close+rest, encoding='utf8', newline='\n')
    print(f'Built {len(parts)} verified model parts ({size:,} bytes).')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--portable', type=Path, default=DIR/'runtime/portable')
    parser.add_argument('--out', type=Path, default=DIR/'dist')
    args = parser.parse_args()
    if (DIR/'site/index.html').is_file():
        shutil.copytree(DIR/'site', args.out, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('lake.svg'))
    shutil.copyfile(DIR/'LICENSE', args.out/'LICENSE')
    shutil.copyfile(DIR/'runtime/NOTICES.txt', args.out/'NOTICES.txt')
    build(args.portable, args.out/'try')
    (args.out/'.nojekyll').touch()

