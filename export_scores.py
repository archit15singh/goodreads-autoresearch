"""Export compact development scores for private verification, without text or user IDs."""
import json
import re
import zipfile
from pathlib import Path

from evaluate import ROOT


def export(destination):
    manifest=json.loads((ROOT/'audit.json').read_text())
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED) as out:
        out.writestr('split.sha256',manifest['search']['sha256'])
        for f in sorted(ROOT.glob('*.npz')):
            if not re.fullmatch(r'[a-z0-9.-]+',f.stem):
                raise ValueError(f.name)
            for suffix in ('.npz','.json'):
                part=f.with_suffix(suffix)
                out.write(part,part.name)
    print('Saved',destination,Path(destination).stat().st_size)


if __name__=='__main__':
    import sys
    export(sys.argv[1])
