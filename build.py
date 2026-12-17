"""Nour : garde index.html, nour-autonome.html et sw.js synchronisés.

    python3 build.py            reconstruit et met à jour les versions
    python3 build.py --verifier vérifie seulement (code de sortie 1 si désynchronisé)

- calcule une version à partir du contenu (index.html, quran.json, manifest, icône, sw.js) ;
- l'écrit dans index.html (APP_VERSION) et dans sw.js (nom du cache) ;
- régénère nour-autonome.html (même code, texte du Coran inclus) ;
- vérifie que chaque fichier de la liste CORE de sw.js existe.
"""
import hashlib, json, pathlib, re, sys

D = pathlib.Path(__file__).parent
VER_RE = re.compile(r"const APP_VERSION = '[^']*';")
CACHE_RE = re.compile(r"const CACHE = 'nour-[^']*';")

def read(n): return (D / n).read_text(encoding='utf-8')

def build():
    idx, sw = read('index.html'), read('sw.js')
    assert len(VER_RE.findall(idx)) == 1, "APP_VERSION introuvable dans index.html"
    assert len(CACHE_RE.findall(sw)) == 1, "CACHE introuvable dans sw.js"
    h = hashlib.sha256()
    h.update(VER_RE.sub("const APP_VERSION = '';", idx).encode())
    h.update(CACHE_RE.sub("const CACHE = 'nour-';", sw).encode())
    for n in ('quran.json', 'manifest.webmanifest', 'icon.svg'):
        h.update((D / n).read_bytes())
    ver = h.hexdigest()[:10]
    idx = VER_RE.sub(f"const APP_VERSION = '{ver}';", idx)
    sw = CACHE_RE.sub(f"const CACHE = 'nour-{ver}';", sw)

    data = json.dumps(json.loads(read('quran.json')), ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
    single = idx
    for tag in ('<link rel="manifest" href="manifest.webmanifest">\n',
                '<link rel="icon" href="icon.svg" type="image/svg+xml">\n',
                '<link rel="apple-touch-icon" href="icon.svg">\n'):
        assert tag in single, tag
        single = single.replace(tag, '')
    assert single.count('<script>\n{') == 1
    single = single.replace('<script>\n{', '<script id="qdata" type="application/json">' + data + '</script>\n<script>\n{', 1)

    core = re.search(r"const CORE = \[(.*?)\];", sw).group(1)
    for f in re.findall(r"'\./([^']*)'", core):
        if f and not (D / f).exists():
            sys.exit(f"Fichier listé dans sw.js mais absent : {f}")
    return ver, {'index.html': idx, 'sw.js': sw, 'nour-autonome.html': single}

ver, out = build()
if '--verifier' in sys.argv:
    bad = [n for n, c in out.items() if not (D / n).exists() or read(n) != c]
    if bad:
        sys.exit('Désynchronisé : ' + ', '.join(bad) + ' (lance python3 build.py)')
    print(f'OK : index.html, sw.js et nour-autonome.html sont synchronisés (version {ver}).')
else:
    for n, c in out.items():
        (D / n).write_text(c, encoding='utf-8')
    print(f'Version {ver} : index.html, sw.js et nour-autonome.html mis à jour '
          f'({round(len(out["nour-autonome.html"].encode()) / 1024)} Ko pour la version autonome).')
