"""Assemble the public website in ../site/ (only public pages and data; never the *_named or *.uk files).

  python3 webapp/build_site.py
  npx wrangler pages deploy site --project-name cartelnet
"""
import shutil
from pathlib import Path

here = Path(__file__).parent
out = here.parent / "site"
PUBLIC = ["lab.html", "i18n.js", "i18n_uk.js", "data.json", "watch_public.json", "insights.json", "ukraine.json", "lab_public.json"]

if out.exists():
    shutil.rmtree(out)
out.mkdir()
for f in PUBLIC:
    shutil.copy2(here / f, out / f)

# index.html is authored for the artifact host, which wraps it in a document skeleton; give it its own for standalone hosting
body = (here / "index.html").read_text()
body = body.replace('<meta charset="utf-8">\n', "", 1)
(out / "index.html").write_text(
    '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
    '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
    '<meta name="description" content="CartelNet: ranking Ukrainian public-procurement suppliers by the risk of a future AMCU bid-rigging sanction. Research project; scores are leads, not findings.">\n'
    '<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns=%27http://www.w3.org/2000/svg%27 viewBox=%270 0 22 22%27%3E%3Cpath d=%27M11 1.5 20 6.5V15.5L11 20.5 2 15.5V6.5Z%27 fill=%27none%27 stroke=%27%234c8ff0%27 stroke-width=%272%27/%3E%3Ccircle cx=%2711%27 cy=%2711%27 r=%273%27 fill=%27%234c8ff0%27/%3E%3C/svg%3E">\n'
    "</head>\n<body>\n" + body + "\n</body>\n</html>\n")

# Cloudflare Pages: let the browser revalidate the data files so a redeploy shows up immediately
(out / "_headers").write_text("/*.json\n  Cache-Control: public, max-age=0, must-revalidate\n")

leaks = [p.name for p in out.iterdir() if "named" in p.name or p.name.endswith(".uk.json")]
assert not leaks, leaks
total = sum(p.stat().st_size for p in out.iterdir())
print(f"site/: {len(list(out.iterdir()))} files, {total / 1e6:.1f} MB")
for p in sorted(out.iterdir()):
    print(f"  {p.name:22s} {p.stat().st_size / 1e6:6.2f} MB")
