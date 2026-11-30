"""Replay only upstream notebook preparation cells; compare published lexica (Python 3.8–3.12)."""
import argparse
import ast
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unicodedata
from lib2to3.refactor import RefactoringTool

import numpy as np


def sha(data):
    return hashlib.sha256(data).hexdigest()


def charsets(source):
    tree = ast.parse((source / 'nd/dataset/charset.py').read_text())
    return {c.name: ast.literal_eval(a.value) for c in tree.body if isinstance(c, ast.ClassDef)
            for a in c.body if isinstance(a, ast.Assign) and a.targets[0].id == '_CHARS'}


def replay(source):
    nb = json.loads((source / 'notebooks/Linear_b_simplified.ipynb').read_text())
    # Use only creation/cleaning/filtering/join/mapping cells; exclude every file-writing cell.
    cells = [0, 1, 2, 3, 5, 6, 10, 11, 12, 17, 18, 20, 23, 24, 25, 31, 32, 46, 47, 48, 50]
    converter = RefactoringTool(['lib2to3.fixes.fix_print', 'lib2to3.fixes.fix_unicode'])
    state = {}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / 'notebooks').mkdir()
        (path / 'data').mkdir()
        for raw in ('linear_b.el.raw', 'linear_b.minoan.raw'):
            (path / 'data' / raw).write_bytes((source / 'data' / raw).read_bytes())
        previous = Path.cwd()
        try:
            os.chdir(path / 'notebooks')
            with contextlib.redirect_stdout(io.StringIO()):
                for idx in cells:
                    cell = ''.join(nb['cells'][idx]['source']) + '\n'
                    exec(compile(str(converter.refactor_string(cell, str(idx))), str(idx), 'exec'), state)
        finally:
            os.chdir(previous)
    return state


def parse(path):
    rows = [line.split('\t') for line in path.read_text().splitlines()[1:]]
    assert all(len(row) == 2 for row in rows) and len(set(r[0] for r in rows)) == len(rows)
    return {x: set(y.split('|')) - {'_'} for x, y in rows}


def run(source, tamburini=None):
    n = replay(source)
    sets = charsets(source)
    result = {}
    for name, filename, table in [('names', 'linear_b-greek.names.cog', 'names_min2el'),
                                  ('full', 'linear_b-greek.cog', 'min2el')]:
        path = source / 'data' / filename
        pairs = parse(path)
        reconstructed = {x: set(ys) for x, ys in n[table].items()}
        eligible = {x: ys for x, ys in pairs.items() if ys}
        words = sorted(set().union(*eligible.values()))
        signs = set(''.join(pairs))
        chars = set(''.join(words))
        edges = sum(len(ys) for ys in eligible.values())
        delta = set(eligible) ^ set(reconstructed)
        mismatches = [x for x in eligible.keys() & reconstructed.keys() if eligible[x] != reconstructed[x]]
        counts = np.bincount([len(y) for y in words])
        stats = dict(sha256=sha(path.read_bytes()), sources=len(pairs), eligible=len(eligible),
                     known_forms=len(words), gold_edges=edges, variant_rows=sum(len(v)>1 for v in eligible.values()),
                     known_length_counts=counts.tolist(), source_signs=len(signs), target_symbols=len(chars),
                     source_unknown=sorted(signs-set(sets['MinoanCharSet'])),
                     target_unknown=sorted(chars-set(sets['ElCharSet'])),
                     combining=sum(unicodedata.combining(c)!=0 for w in words for c in w),
                     mixed_latin={c:sum(w.count(c) for w in words) for c in sorted(chars) if c.isascii()},
                     absent_from_syllabic_key=sorted(signs-set(n['linb2syl'])),
                     notebook_missing_or_extra_sources=len(delta), notebook_variant_set_differences=len(mismatches),
                     notebook_difference_examples=[(x, sorted(eligible[x]), sorted(reconstructed[x])) for x in sorted(mismatches)[:4]],
                     uniform_target_expected_hits=edges/len(words),
                     uniform_target_expected_accuracy=edges/(len(words)*len(eligible)))
        if tamburini:
            t = (tamburini / filename).read_bytes()
            stats['tamburini_sha256'] = sha(t)
            stats['identical_body_bytes_tamburini'] = path.read_bytes().split(b'\n',1)[1] == t.split(b'\n',1)[1]
        result[name] = stats
    knossos = '𐀒𐀜𐀰'
    result['example_from_notebook'] = dict(glyphs=knossos, syllables=[n['linb2syl'][s] for s in knossos],
                                           greek=sorted(set(n['min2el'][knossos])))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('--tamburini-data', type=Path)
    args = p.parse_args()
    print(json.dumps(run(args.source.resolve(), args.tamburini_data), ensure_ascii=False, indent=2))
