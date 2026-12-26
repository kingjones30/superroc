#!/usr/bin/env python3
"""What a run needs, tried before it downloads anything.

A source is tens of gigabytes; a missing tool, a matrix that is gone or a recipe the quantizer does not take
must be found in seconds, not after the download. For a GGUF source the quantize command itself is rehearsed:
its --dry-run reads only the header, so the source's header (a few megabytes) in a sparse file of the full size
stands in for the source."""
import os
import shutil
import subprocess

import sources


def missing_part(plan, fam, quant_bin, converter, will_convert, will_quantize):
    """The reason this run cannot finish on this machine, or None."""
    if will_convert and (plan.get("picked") or {}).get("kind") == "safetensors-set":
        if not (sources.resolve_converter(converter)[0] or plan.get("converter")):
            return ("original-weights source needs a converter: pass --converter 'CMD {srcdir} {out} {outtype}' "
                    "or set SUPERROC_CONVERTER")
    if will_quantize and not (os.path.isfile(quant_bin) and os.access(quant_bin, os.X_OK) or shutil.which(quant_bin)):
        return "no such quantizer: %s" % quant_bin
    return None


def matrix_problem(fam, given, work, fetch):
    """(path or None, reason or None) for the family's importance matrix, fetched by hash when it is published."""
    imp, why = given or sources.find_imatrix(fam), None
    if not imp:
        imp, why = sources.fetch_named_imatrix(fam, work, fetch)
    if sources.wants_computed_imatrix(fam, imp):  # computed from the source, so only the tool can be checked now
        tool, _ = sources.resolve_imatrix_tool()
        if tool["cmd"] and tool["calib"] and os.path.isfile(tool["calib"]):
            return None, None
        return None, sources.compute_imatrix(None, work)[1]
    ok, why2 = sources.check_imatrix(fam, imp)
    return imp, None if ok else (why or why2)


def rehearse(work, files, header_of, fetch_range, argv_of):
    """Run the quantize command with --dry-run on the source's header. (ok, last lines the tool said).
    FILES holds (url, size) of the source, or of each of its parts in order. `header_of(url)` returns the parsed header, `argv_of(inp, out)` the command for these two paths."""
    d = os.path.join(work, "rehearsal")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    try:
        inputs = []
        for url, size in files:
            inputs.append(os.path.join(d, os.path.basename(url.split("?")[0])))
            _, head = fetch_range(url, 0, header_of(url)["header_len"] - 1)
            with open(inputs[-1], "wb") as f:
                f.write(head)
                f.truncate(max(size or 0, len(head)))  # the full size, but only the header is on the disk
        argv = argv_of(inputs[0], os.path.join(d, "out.gguf"))
        r = subprocess.run(argv[:1] + ["--dry-run"] + argv[1:], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900)
        said = [l for l in r.stdout.decode("utf-8", "replace").splitlines() if l.strip()]
        return r.returncode == 0, "; ".join(said[-2:])[-400:]
    finally:
        shutil.rmtree(d, ignore_errors=True)
