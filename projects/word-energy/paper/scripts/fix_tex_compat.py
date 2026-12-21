"""Make the section files compile with the local TinyTeX (no enumitem / cleveref multi-key refs).

Idempotent text edits only: strips optional arguments of itemize/enumerate and
splits comma-separated \\Cref/\\cref keys into separate references.
"""
import glob
import re

LIST_OPT = re.compile(r'(\\begin\{(?:itemize|enumerate)\})\[[^\]]*\]')
MULTI_REF = re.compile(r'\\([cC])ref\{([^}]*,[^}]*)\}')


def split_refs(m):
    keys = [k.strip() for k in m.group(2).split(',')]
    first = '\\' + m.group(1) + 'ref{' + keys[0] + '}'
    rest = ['\\ref{' + k + '}' for k in keys[1:]]
    return first + (', ' if len(rest) > 1 else ' and ') + ', '.join(rest) if rest else first


for path in glob.glob('sections/*.tex'):
    with open(path, encoding='utf-8') as fh:
        text = fh.read()
    new = MULTI_REF.sub(split_refs, LIST_OPT.sub(r'\1', text))
    if new != text:
        with open(path, 'w', encoding='utf-8', newline='') as fh:
            fh.write(new)
        print('fixed', path)
