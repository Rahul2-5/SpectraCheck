#!/bin/bash
# usage: get.sh <rfilename> <sha256>   (resumes, then verifies)
REV=89c4fe9efd0ebc7ce5c7641ef57d578ccd639c69
out=parquet/$(basename "$1")
for i in 1 2 3 4 5; do
  curl -sSL --fail --retry 4 --retry-delay 3 -C - -o "$out" "https://huggingface.co/datasets/TheKernel01/Tiny-GenImage/resolve/$REV/$1" 2>>get.err
  if [ "$(sha256sum "$out" 2>/dev/null | cut -d' ' -f1)" = "$2" ]; then echo "ok $out"; exit 0; fi
  sleep 3
done
echo "FAILED $1"; exit 1
