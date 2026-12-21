"""Stream the UCSD metadata without retaining the 1.9 GB download."""
import gzip
import hashlib
import re
import sys
from pathlib import Path

def main():
    digest = hashlib.sha256()
    count = 0
    with gzip.GzipFile(fileobj=sys.stdin.buffer) as stream, gzip.open('.private/map.gz.tmp','wb') as out:
        for row in stream:
            digest.update(row)
            b = re.search(rb'"book_id":\s*"(\d+)"', row)
            w = re.search(rb'"work_id":\s*"(\d+)"', row)
            if b and w:
                out.write(b[1]+b' '+w[1]+b'\n')
                count += 1
    if count < 2_000_000:
        raise ValueError(count)
    Path('.private/map.gz.tmp').replace('.private/map.gz')
    print(count, digest.hexdigest())

if __name__ == '__main__':
    main()
