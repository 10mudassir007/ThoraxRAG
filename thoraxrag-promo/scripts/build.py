# Assemble thoraxrag-promo/index.html from src fragments.
# Usage: python thoraxrag-promo/scripts/build.py
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'src'

def read(name):
    return (SRC / name).read_text(encoding='utf-8')

css = '\n'.join(read(n) for n in ('style_a.css', 'style_b.css', 'style_c.css'))
body_a = read('body_a.html')
body_b = read('body_b.html')
app = '\n'.join(read(n) for n in ('app_a.js', 'app_b.js', 'app_c.js', 'app_d.js'))

head = '''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ThoraxRAG — Similar cases. Cited evidence.</title>
<meta name="description" content="ThoraxRAG product film: one chest X-ray becomes 17 tracked findings; similar cases, ranked, and a grounded answer that cites a case you can open.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Geologica:wght@300;400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400;1,6..72,500&display=swap" rel="stylesheet">
<style>
'''

mid = '''</style>
</head>
<body>
<!-- directional motion-blur filters are created here by the timeline -->
<svg id="filters" aria-hidden="true" focusable="false"><defs></defs></svg>
'''

boot = '''</script>
<script>
(function () {
  function waitFonts() {
    if (!document.fonts || !document.fonts.load) return Promise.resolve();
    var specs = ['500 94px "Newsreader"', 'italic 500 94px "Newsreader"', '600 94px "Newsreader"',
      '400 34px "Geologica"', '300 19px "Geologica"', '400 22px "Geologica"',
      '500 23px "Geologica"', '600 28px "Geologica"'];
    var loads = specs.map(function (s) { return document.fonts.load(s, 'ThoraxRAG 17 similar cases 40.0%'); });
    return Promise.all(loads).then(function () { return document.fonts.ready; });
  }
  function waitImages() {
    return Promise.all(Array.prototype.map.call(document.images, function (img) {
      if (img.complete && img.naturalWidth) return Promise.resolve();
      return new Promise(function (res) {
        img.addEventListener('load', res, { once: true });
        img.addEventListener('error', res, { once: true });
      });
    }));
  }
  var timeout = new Promise(function (res) { setTimeout(res, 4500); });
  Promise.race([Promise.all([waitFonts().catch(function () {}), waitImages()]), timeout]).then(function () {
    try { bootApp(); } catch (e) { console.error(e); }
  });
})();
</script>
</body>
</html>
'''

html = (
    head + css + mid +
    body_a +
    '\n  <!-- proof, closing, vignette, grain, debug UI, audio -->\n' +
    body_b.replace('<!--APP_SCRIPT-->', '') +
    '\n<script src="https://cdn.jsdelivr.net/npm/gsap@3.12.5/dist/gsap.min.js"></script>\n' +
    '<script>\nfunction bootApp() {\n' + app + '\n}\n' + boot
)

out = ROOT / 'index.html'
out.write_text(html, encoding='utf-8')
print(f'wrote {out} ({len(html):,} chars)')
