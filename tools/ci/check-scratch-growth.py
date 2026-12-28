#!/usr/bin/env python3
"""A GPU buffer that grows must not keep its old size when it finds no memory.

A buffer that lives longer than one request is often grown like this: free it,
ask for a larger one, write down the new size. When the request finds no memory
in between, the old size stays beside a pointer that is gone, and the next
request, which needs less, takes the buffer for present: the GPU reads address
zero or freed memory and is reset. The size has to be cleared before the new
buffer is asked for.

This check finds a free and a new allocation of the same buffer in one function
with nothing cleared between them.
"""

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
FREE = re.compile(
    r"hip(?:Host)?Free\(\s*(?:std::exchange\(\s*)?([\w.>\-\[\]]+)")
# An allocation whose failure leaves the function at once; where the code tests
# the status itself, it can also clean up.
ALLOCATE = (r"[Cc](?:HECK|heck)\(\s*(?:[\w:]+::)?(?:hip(?:Host)?Malloc(?:Managed)?|AllocateDevice)\(\s*"
            r"(?:reinterpret_cast<void\s*\*\*>\(\s*)?&")
CLEAR = re.compile(r"=\s*(?:0[uUlL]*|0\.0[fF]?|false)\s*;|=\s*\{(?:nullptr, 0)?\}\s*;")
REACH = 24


def faults(text):
    lines = text.split("\n")
    found = []
    for i, line in enumerate(lines):
        free = FREE.search(line)
        if free is None or "~" in "".join(lines[max(0, i - 3):i + 1]):
            continue  # a destructor asks for nothing again
        allocate = re.compile(ALLOCATE + re.escape(free.group(1)) + r"\s*[,)]")
        for j in range(i, min(i + REACH, len(lines))):
            # The end of the function, or of a way out that throws.
            if j > i and (lines[j].startswith("}") or lines[j].strip() == "throw;" or
                          (lines[j].strip() in ("}", "};") and
                           lines[j + 1:j + 2] == [""])):
                break
            if allocate.search("\n".join(lines[j:j + 2])):
                if CLEAR.search("\n".join(lines[max(0, i - 6):j + 1])) is None:
                    found.append((i + 1, free.group(1)))
                break
    return found


BAD = [
    """void Grow(std::size_t need) {
  if (size < need) {
    if (p != nullptr) {
      HIP_CHECK(hipFree(p));
    }
    HIP_CHECK(hipMalloc(&p, need));
    size = need;
  }
}""",
    """void Grow(std::size_t need) {
  if (ready && size >= need) return;
  HIP_CHECK(hipFree(s.prob));
  s.prob = nullptr;
  HIP_CHECK(hipMalloc(&s.prob, need * sizeof(float)));
  size = need;
}""",
    """void Grow(std::size_t need) {
  if (base) (void)hipFree(base);
  HIP_CHECK(AllocateDevice(&base, need));
  capacity = need;
}""",
]
GOOD = [
    """void Grow(std::size_t need) {
  if (size < need) {
    size = 0;
    HIP_CHECK(hipFree(std::exchange(p, nullptr)));
    HIP_CHECK(hipMalloc(&p, need));
    size = need;
  }
}""",
    """void Drop() {
  (void)hipFree(p);
}
void Make() {
  HIP_CHECK(hipMalloc(&p, 4));
}""",
    """bool Grow(std::size_t need) {
  (void)hipFree(b.first);
  b = {nullptr, 0};
  return hipMalloc(&b.first, need) == hipSuccess;
}""",
]


def main():
    for sample in BAD:
        if not faults(sample):
            print("self-test: a fault was not found in\n" + sample)
            return 1
    for sample in GOOD:
        if faults(sample):
            print("self-test: a fault was named in\n" + sample)
            return 1
    print(f"self-test: {len(BAD) + len(GOOD)} of {len(BAD) + len(GOOD)} "
          "samples right")
    bad = files = 0
    for path in sorted((ROOT / "src").rglob("*")):
        if (path.suffix not in (".hip", ".cpp", ".hpp", ".inc") or
                path.stem.endswith("_test")):
            continue
        files += 1
        for line, name in faults(path.read_text(errors="replace")):
            bad += 1
            print(f"{path.relative_to(ROOT)}:{line}: {name} is freed and asked "
                  "for again with its old size still set: clear the size first")
    if bad:
        return 1
    print(f"{files} files, no buffer keeps its old size while it grows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
