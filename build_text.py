"""Generate index.md, llms.txt, robots.txt and sitemap.xml from index.html.

Usage: python build_text.py FOLDER. Run it after editing the page text.
Text comes from elements inside [data-text], so people and AI tools read the same facts.
"""

import re
import sys
from datetime import date
from html.parser import HTMLParser
from pathlib import Path

PREFIX = {"h1": "# ", "h2": "## ", "h3": "### ", "li": "- ", "p": "", "summary": "## "}


class PageText(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.lines, self.meta = [], {}
        self._buffer, self._link = None, None
        self._depth = 0  # nesting level inside a [data-text] element

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "meta" and attrs.get("name") == "description":
            self.meta["description"] = attrs["content"]
        if tag == "link" and attrs.get("rel") == "canonical":
            self.meta["url"] = attrs["href"]
        if tag in ("meta", "link", "br", "img", "input"):
            return
        if self._depth or "data-text" in attrs:
            self._depth += 1
            if tag in PREFIX:
                self._buffer = PREFIX[tag]
            if tag == "a" and self._buffer is not None:
                self._link = attrs["href"]
                self._buffer += "["

    def handle_data(self, data):
        if self._buffer is not None:
            self._buffer += data

    def handle_endtag(self, tag):
        if not self._depth:
            return
        self._depth -= 1
        if tag == "a" and self._link:
            self._buffer += f"]({self._link})"
            self._link = None
        if tag in PREFIX and self._buffer is not None:
            self.lines.append(re.sub(r"\s+", " ", self._buffer).strip())
            self._buffer = None


def main() -> None:
    folder = Path(sys.argv[1])
    page = PageText()
    page.feed((folder / "index.html").read_text(encoding="utf-8"))
    url, description = page.meta["url"], page.meta["description"]
    title = next(line[2:] for line in page.lines if line.startswith("# "))
    today = date.today().isoformat()
    files = {
        "index.md": f"---\ntitle: {title}\ndescription: {description}\nurl: {url}\n"
        f"updated: {today}\nlanguage: bn\n---\n\n" + "\n\n".join(page.lines) + "\n",
        "llms.txt": f"# {title}\n\n> {description}\n\nBase URL: {url}\n\n"
        f"## Pages\n\n- [{title}]({url}index.md): the full page as Markdown\n",
        "robots.txt": f"User-agent: *\nAllow: /\n\nSitemap: {url}sitemap.xml\n",
        "sitemap.xml": '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"  <url><loc>{url}</loc><lastmod>{today}</lastmod></url>\n</urlset>\n",
    }
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
    print(f"Wrote {', '.join(files)} in {folder}")


if __name__ == "__main__":
    main()
