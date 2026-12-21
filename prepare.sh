#!/usr/bin/env bash
set -euo pipefail
umask 077
mkdir -p .private
base=https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads
if [ ! -s .private/reviews.gz ]; then
    curl -fLsS --retry 3 "$base/goodreads_reviews_spoiler.json.gz" -o .private/reviews.tmp
    mv .private/reviews.tmp .private/reviews.gz
fi
echo 'd0bbc2106e29dd4ccc5a5bdffdd6a2c84b7dcf60053d774b3e7b8f20d585b80f  .private/reviews.gz' | shasum -a 256 -c -
if [ ! -s .private/map.gz ]; then
    curl -fLsS "$base/goodreads_books.json.gz" | python3 map_books.py
fi
python3 prepare.py
