#!/bin/bash
# Turn text already on disk into int32 id parts for build_head_list.py.
# Usage:
#   collect_head_corpus.sh TOKENIZER GGUF TREE OUT WIKI_IDS PROMPTS_TXT [SEARCH_ROOT ...]
# TREE is this source tree. PROMPTS_TXT is one file or a directory of .txt files.
# SEARCH_ROOT directories are scanned for text that contains Cyrillic, Han, or
# Latin-1 / Latin-Extended letters. The id parts land in OUT/ids.
set -eu
if [ "$#" -lt 6 ]; then
  echo "usage: collect_head_corpus.sh TOKENIZER GGUF TREE OUT WIKI_IDS PROMPTS_TXT [SEARCH_ROOT ...]" >&2
  exit 2
fi
TOK=$1
GG=$2
TREE=$3
OUT=$4
WIKI=$5
PROMPTS=$6
shift 6
mkdir -p "$OUT/lists" "$OUT/ids" "$OUT/prompts"
find_text() {
  local root=$1
  local list=$2
  : > "$list"
  if [ ! -d "$root" ]; then
    return 0
  fi
  find "$root" -type f \( \
      -name '*.cpp' -o -name '*.hpp' -o -name '*.h' -o -name '*.hip' -o \
      -name '*.cc' -o -name '*.cxx' -o -name '*.py' -o -name '*.md' -o \
      -name '*.json' -o -name '*.yaml' -o -name '*.yml' -o -name '*.cmake' -o \
      -name 'CMakeLists.txt' \) ! -path '*/.git/*' -print | sort >> "$list"
}
for part in src docs tools tests; do
  find_text "$TREE/$part" "$OUT/lists/$part.txt"
  echo "LIST $part $(wc -l < "$OUT/lists/$part.txt") files"
  "$TOK" "$GG" --encode "$OUT/lists/$part.txt" "$OUT/ids/$part.bin"
done
cp -f "$WIKI" "$OUT/ids/wiki64k.bin"
echo "LIST wiki64k copied"
: > "$OUT/lists/prompts.txt"
if [ -d "$PROMPTS" ]; then
  find "$PROMPTS" -type f -name '*.txt' | sort >> "$OUT/lists/prompts.txt"
elif [ -f "$PROMPTS" ]; then
  printf '%s\n' "$PROMPTS" >> "$OUT/lists/prompts.txt"
fi
"$TOK" "$GG" --encode "$OUT/lists/prompts.txt" "$OUT/ids/prompts.bin"
: > "$OUT/lists/non_english.txt"
for root in "$@"; do
  if [ -d "$root" ]; then
    grep -rlP '[\x{0400}-\x{04FF}\x{4E00}-\x{9FFF}\x{00C0}-\x{017F}]' \
      --include='*.txt' --include='*.json' --include='*.md' "$root" \
      >> "$OUT/lists/non_english.txt" || true
  fi
done
# The measurement prompts are not part of the list that is being checked.
cat "$OUT/lists/src.txt" "$OUT/lists/docs.txt" "$OUT/lists/tools.txt" \
  "$OUT/lists/tests.txt" "$OUT/lists/prompts.txt" | sort -u > "$OUT/lists/already.txt"
# Text under the folder that holds OUT (earlier corpus runs) is not counted.
grep -vF "$(dirname "$OUT")/" "$OUT/lists/non_english.txt" | sort -u > "$OUT/lists/non_english.sorted"
comm -23 "$OUT/lists/non_english.sorted" "$OUT/lists/already.txt" > "$OUT/lists/non_english.txt"
echo "LIST non_english $(wc -l < "$OUT/lists/non_english.txt") files"
if [ -s "$OUT/lists/non_english.txt" ]; then
  "$TOK" "$GG" --encode "$OUT/lists/non_english.txt" "$OUT/ids/non_english.bin"
else
  : > "$OUT/ids/non_english.bin"
fi
echo "CORPUS_OK $OUT"
