#!/usr/bin/env python3
"""Turn a paper's HTML source into a Markdown version for people and AI agents.

Usage: python scripts/paper_md.py papers/<folder>/paper/<source>.html

Writes paper.md next to the HTML. Inline SVG figures are saved as fig<N>_inline.svg beside it
and linked as images, so the Markdown shows every figure on GitHub. Standard library only.
The PDF stays the version of record; run this again after every new version of the HTML.
"""
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

SKIP_CLASSES = {'jhead', 'qr'}          # header band and QR code: layout only
VOID = {'br', 'img', 'wbr', 'meta', 'link', 'hr', 'input'}


class Node:
    def __init__(self, tag, attrs, parent=None):
        self.tag, self.attrs, self.parent, self.kids = tag, dict(attrs), parent, []

    def cls(self):
        return set((self.attrs.get('class') or '').split())


class Tree(HTMLParser):
    def __init__(self, src):
        super().__init__(convert_charrefs=True)
        self.src = src
        self.root = self.cur = Node('root', [])
        self.svg_depth = 0

    def handle_starttag(self, tag, attrs):
        n = Node(tag, attrs, self.cur)
        if tag == 'svg' and self.svg_depth == 0:
            n.start = self.getpos()
        self.cur.kids.append(n)
        if tag == 'svg':
            self.svg_depth += 1
        if tag not in VOID:
            self.cur = n

    def handle_startendtag(self, tag, attrs):
        self.cur.kids.append(Node(tag, attrs, self.cur))

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        n = self.cur
        while n is not self.root and n.tag != tag:
            n = n.parent
        if n is self.root:
            return
        if tag == 'svg':
            self.svg_depth -= 1
            if self.svg_depth == 0:
                n.end = self.getpos()
        self.cur = n.parent

    def handle_data(self, data):
        self.cur.kids.append(data)


def offset(src, pos):
    line, col = pos
    lines = src.split('\n')
    return sum(len(l) + 1 for l in lines[:line - 1]) + col


class Md:
    def __init__(self, tree, outdir):
        self.t, self.outdir, self.svgs, self.figno = tree, outdir, 0, 0

    # ---------- inline ----------
    def inline(self, n):
        if isinstance(n, str):
            return re.sub(r'\s+', ' ', n)
        if n.tag in ('script', 'style') or n.cls() & SKIP_CLASSES:
            return ''
        inner = ''.join(self.inline(k) for k in n.kids)
        if n.tag in ('b', 'strong'):
            return wrap(inner, '**')
        if n.tag in ('i', 'em'):
            return wrap(inner, '*')
        if n.tag == 'code':
            return '`' + inner.strip() + '`'
        if n.tag == 'br':
            return '<br>'
        if n.tag == 'wbr':
            return ''
        if n.tag == 'sub':
            return '<sub>' + inner + '</sub>'
        if n.tag == 'sup':
            return '<sup>' + inner + '</sup>'
        if n.tag == 'a':
            href = n.attrs.get('href', '')
            return f'[{inner.strip()}]({href})' if href and inner.strip() else inner
        if n.tag == 'img':
            return f'![{n.attrs.get("alt", "")}]({n.attrs.get("src", "")})'
        return inner

    def text(self, n):
        return re.sub(r' +', ' ', ''.join(self.inline(k) for k in n.kids)).strip()

    # ---------- blocks ----------
    def block(self, n, out):
        if isinstance(n, str):
            if n.strip():
                out.append(re.sub(r'\s+', ' ', n).strip())
            return
        c = n.cls()
        if n.tag in ('head', 'script', 'style') or c & SKIP_CLASSES:
            return
        if n.tag == 'h1':
            out.append('# ' + self.text(n))
        elif n.tag in ('h2', 'h3', 'h4', 'h5'):
            out.append('#' * int(n.tag[1]) + ' ' + self.text(n))
        elif n.tag == 'p':
            t = self.text(n)
            if not t:
                return
            if 'subtitle' in c:
                t = '*' + t + '*'
            if 'kind' in c:
                t = '**' + t + '**'
            if n.attrs.get('id'):
                t = f'<a id="{n.attrs["id"]}"></a>' + t
            out.append(t)
        elif n.tag in ('ul', 'ol'):
            items = [k for k in n.kids if not isinstance(k, str) and k.tag == 'li']
            out.append('\n'.join((f'{i + 1}. ' if n.tag == 'ol' else '- ') + self.text(li)
                                 for i, li in enumerate(items)))
        elif n.tag == 'table':
            out.append(self.table(n))
        elif n.tag == 'figure':
            self.figure(n, out)
        elif n.tag == 'svg':
            out.append(self.svg(n))
        elif n.tag == 'img':
            out.append(self.inline(n))
        elif 'box' in c:
            out.append('> ' + self.text(n))
        elif n.tag == 'aside':
            self.aside(n, out)
        else:
            for k in n.kids:
                self.block(k, out)

    def aside(self, n, out):
        lines, key = [], None
        for k in n.kids:
            if isinstance(k, str):
                continue
            if k.tag == 'h4':
                key = self.text(k)
            elif k.tag == 'p' and key and 'meta' not in k.cls():
                val = self.text(k).replace('<br>', '; ')
                lines.append(f'- **{key}:** {val}')
                key = None
            elif k.tag == 'p':
                lines.append('- ' + self.text(k))
        if lines:
            out.append('\n'.join(lines))

    def figure(self, n, out):
        cap = None
        caps = [k for k in n.kids if not isinstance(k, str) and k.tag == 'figcaption']
        m = re.search(r'Figure (\d+)', self.text(caps[0])) if caps else None
        self.figno = m[1] if m else None
        for k in n.kids:
            if isinstance(k, str):
                continue
            if k.tag == 'figcaption':
                cap = self.text(k)
            else:
                self.block(k, out)
        if cap:
            out.append(cap)

    def svg(self, n):
        src = self.t.src
        a, b = offset(src, n.start), offset(src, n.end)
        b = src.index('</svg>', b) + len('</svg>')
        self.svgs += 1
        num = self.figno or self.svgs
        name = f'figure{num}.svg'
        (self.outdir / name).write_text(src[a:b] + '\n', encoding='utf8', newline='\n')
        return f'![Figure {num}]({name})'

    def table(self, n):
        rows = []
        for tr in walk(n, 'tr'):
            cells = []
            for td in tr.kids:
                if isinstance(td, str) or td.tag not in ('td', 'th'):
                    continue
                t = self.text(td).replace('|', '\\|')
                span = int(td.attrs.get('colspan', 1))
                if 'grp' in tr.cls() and t:
                    t = '**' + t + '**'
                cells.append((t, span, td.tag == 'th'))
            rows.append(cells)
        width = max(sum(s for _, s, _ in r) for r in rows)
        head = [r for r in rows if r and all(h for _, _, h in r)]
        body = [r for r in rows if r not in head]
        cols = [''] * width
        for r in head:                      # several header rows: join labels per column
            i = 0
            for t, s, _ in r:
                for j in range(i, i + s):
                    cols[j] = (cols[j] + ' – ' + t).strip(' –') if t else cols[j]
                i += s
        if not head:
            cols = [' '] * width
        lines = ['| ' + ' | '.join(c or ' ' for c in cols) + ' |', '|' + '---|' * width]
        for r in body:
            flat = []
            for t, s, _ in r:
                flat += [t] + [''] * (s - 1)
            flat += [''] * (width - len(flat))
            lines.append('| ' + ' | '.join(flat) + ' |')
        return '\n'.join(lines)


def wrap(s, m):
    core = s.strip()
    if not core:
        return s
    lead, trail = s[:len(s) - len(s.lstrip())], s[len(s.rstrip()):]
    return f'{lead}{m}{core}{m}{trail}'


def walk(n, tag):
    for k in n.kids:
        if isinstance(k, str):
            continue
        if k.tag == tag:
            yield k
        else:
            yield from walk(k, tag)


def main(path):
    p = Path(path)
    src = p.read_text(encoding='utf8')
    t = Tree(src)
    t.feed(src)
    md = Md(t, p.parent)
    out = []
    body = next(walk(t.root, 'body'))
    for k in body.kids:
        md.block(k, out)
    pdfs = sorted(p.parent.glob('*.pdf'))
    note = ('> Markdown version of the article, for people and AI agents. The PDF'
            + (f' ([{pdfs[0].name}]({pdfs[0].name}))' if pdfs else '')
            + ' is the version of record; tables and figures here follow it, the layout does not.'
            + f' Generated from `{p.name}` with `scripts/paper_md.py`.')
    if len(out) > 1 and out[1].startswith('# ') and not out[0].startswith('#'):
        out[0], out[1] = out[1], out[0]          # title first, then the kind of paper
    meta = next((i for i, b in enumerate(out) if b.startswith('- **')), 1)
    out.insert(meta + 1, note)
    text = '\n\n'.join(out).replace('­', '')
    (p.parent / 'paper.md').write_text(text.strip() + '\n', encoding='utf8', newline='\n')
    print(f'{p.parent / "paper.md"}: {len(text.splitlines())} lines, {md.svgs} inline figure(s)')


if __name__ == '__main__':
    main(sys.argv[1])
