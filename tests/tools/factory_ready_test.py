#!/usr/bin/env python3
"""When the model factory says READY FOR REVIEW: whole builds with a stand-in quantizer, hub and server, the way the
guide gives the command. A model that takes images is ready only with its packaged projector, a text-only build says
so, a build is judged by a test of its own bytes, and a fine-tune keeps its own name."""
import hashlib
import json
import os
import shutil
import socket
import stat
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_model_test as t  # noqa: E402  (the stand-in hub and quantizer)
import factory_smoke_test as s  # noqa: E402  (the stand-in server)

check = t.check
PROJ = b"GGUF an image encoder"
IMAGE = ["image-text-to-text"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(*path):
    with open(os.path.join(*path), encoding="utf-8") as f:
        return f.read()


class Factory:
    def __init__(self, tmp):
        self.tmp = tmp
        self.hub = t.Srv().start()
        at = "http://127.0.0.1:%d" % self.hub.port
        self.env = {"BUILD_MODEL_API_BASE": at + "/api/models", "BUILD_MODEL_DL_BASE": at + "/dl", "BUILD_MODEL_SEG_BYTES": "4096",
                    "BUILD_MODEL_RATES": os.path.join(tmp, "rates.json"), "STAND_IN": "good"}
        self.quant, self.server = t.stub_bin(tmp), os.path.join(tmp, "superroc")
        with open(self.server, "w") as f:
            f.write(s.SERVER % sys.executable)
        os.chmod(self.server, 0o755)
        with socket.socket() as k:
            k.bind(("127.0.0.1", 0))
            port = k.getsockname()[1]
        self.check = "%s {smoke} --bin %s --model {model} --out {out} --port %d" % (sys.executable, self.server, port)
        t.Srv.FILES["mmproj-f.gguf"] = PROJ

    def model(self, repo, tags=(), files=()):
        """A model on the hub: one full-precision GGUF named after it."""
        name = repo.replace("/", "-") + "-bf16.gguf"
        path = os.path.join(self.tmp, name)
        t.write_gguf(path, t.ARCH, t.HP, t.TENS, chat="template of " + repo)
        with open(path, "rb") as f:
            blob = f.read()
        t.Srv.FILES[name] = blob
        t.Srv.META[repo] = {"sha": sha(repo.encode())[:40], "tags": list(tags), "cardData": {"license": "apache-2.0"},
                            "siblings": [{"rfilename": n, "size": len(b), "lfs": {"sha256": sha(b)}} for n, b in [(name, blob)] + list(files)]}

    def family(self, folder, mmproj=None, source=None, types=None, imatrix="none"):
        d = os.path.join(self.tmp, folder)
        fam = t.mkfam(d, "f", t.ARCH, t.HP, dict(t.TMAP, **(types or {})), context=32768)
        fam["mmproj"] = dict({"repo": "x/f", "rev": "r", "file": "mmproj-f.gguf", "sha256": sha(PROJ), "size": len(PROJ)}, **mmproj) if mmproj else {"ship": False}
        fam["imatrix"] = {"policy": imatrix}
        fam["source"] = {"repo": source, "file_type": None, "file": None}
        with open(os.path.join(d, "f.json"), "w") as f:
            json.dump(fam, f)
        self.env["BUILD_MODEL_FAMILIES"] = d

    def tool(self, *args, **env):
        return t.run_tool(list(args), env=dict(self.env, **env))

    def batch(self, name, lines, check=True, **env):
        root, lst = os.path.join(self.tmp, name), os.path.join(self.tmp, name + ".txt")
        with open(lst, "w") as f:
            f.write("\n".join(lines) + "\n")
        r = self.tool("batch", lst, "--work", root, "--quant-bin", self.quant, *(["--check-cmd", self.check] if check else []), **env)
        return r, root


def verdict(work):
    return [ln for ln in read(work, "REVIEW.md").splitlines() if ln][-1] if os.path.exists(os.path.join(work, "REVIEW.md")) else "no review"


def loaded(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def test_images(f):
    """Findings 1 and 2: the guide's own batch command on a model with a projector, shipped by us or by others."""
    f.model("o/Seer", IMAGE)
    for name, ship in (("ours", True), ("theirs", False)):
        f.family("fam-" + name, mmproj={"ship": ship})
        r, root = f.batch(name, ["o/Seer"])
        w = os.path.join(root, "Seer")
        check(r.returncode == 0 and verdict(w) == "READY FOR REVIEW", "%s: a model with image input is ready after its image check: rc %s %s %s" % (name, r.returncode, verdict(w), r.stderr[-300:]))
        rec, c = loaded(os.path.join(w, "intake.json"))["models"][0], loaded(os.path.join(w, "check.json"))
        check(rec.get("mmproj") == "upload/mmproj-f.gguf" and "mmproj-f.gguf" in read(w, "upload", "SHA256SUMS")
              and c["vision"]["passed"] and c.get("mmproj_sha256") == sha(PROJ), "%s: the projector that was tested is in the package: %s" % (name, rec.get("mmproj")))
        check(os.path.exists(os.path.join(root, "batch.json")) and "--mmproj upload/mmproj-f.gguf" in read(w, "REVIEW.md")
              and loaded(os.path.join(w, "upload", "superroc-recipe.json"))["file_args"] == {"--mmproj": "mmproj-f.gguf"}, "%s: record, command and recipe name it" % name)
    size = os.path.getsize(os.path.join(w, "quantized.gguf"))
    check("Output size: %d bytes." % size in read(w, "upload", "README.md"), "the card has the size of the built file")
    r, root = f.batch("sharded", ["o/Seer"], BUILD_MODEL_SPLIT_BYTES="600")
    w = os.path.join(root, "Seer")
    parts = [n for n in sorted(os.listdir(os.path.join(w, "upload"))) if "-of-" in n]
    check(r.returncode == 0 and verdict(w) == "READY FOR REVIEW" and len(parts) > 1 and len(loaded(os.path.join(w, "check.json"))["model_sha256"]) == len(parts),
          "a model in parts is tested as it ships: rc %s, %d parts, %s" % (r.returncode, len(parts), verdict(w)))
    r, root = f.batch("blind", ["o/Seer"], STAND_IN="blind")
    check(r.returncode == 1 and verdict(os.path.join(root, "Seer")).startswith("NOT READY") and not os.path.exists(os.path.join(root, "batch.json")),
          "a model that does not see is not ready: rc %s" % r.returncode)


def test_text_only(f):
    """Finding 2: no projector is a decision that somebody takes and everybody can read."""
    f.model("o/Seer", IMAGE)
    f.family("fam-none")
    r, root = f.batch("silent", ["o/Seer"])
    check(r.returncode == 1 and "family f records no image projector: plan it with --text-only" in r.stderr
          and not os.path.exists(os.path.join(root, "Seer", "source")), "without a projector the plan is refused before the download: rc %s %s" % (r.returncode, r.stderr[-300:]))
    f.family("fam-none", source="o/Seer")
    r = f.tool("families-check")
    check(r.returncode == 0 and "TEXT ONLY" not in r.stdout and "builds only as text only" in r.stdout, "families-check tells: rc %s %s" % (r.returncode, r.stdout[-300:]))
    r, root = f.batch("said", ["o/Seer --text-only"])
    w = os.path.join(root, "Seer-text-only")
    check(r.returncode == 0 and verdict(w) == "TEXT ONLY, READY FOR REVIEW WITHOUT IMAGE INPUT", "a text-only build can be ready, in other words: rc %s %s %s" % (r.returncode, verdict(w), r.stderr[-300:]))
    if os.path.isdir(os.path.join(w, "upload")):
        check("this build has no image input and ships no image projector, although its source model takes images" in read(w, "upload", "README.md")
              and "vision" not in loaded(os.path.join(w, "check.json")) and loaded(os.path.join(w, "intake.json"))["models"][0]["metadata"]["text_only"] is True,
              "the package and its record say so")
    # the same folder, first with image input and then without: nothing of the first package stays in the second
    f.family("fam-both", mmproj={"ship": True})
    w, plan = os.path.join(f.tmp, "both"), os.path.join(f.tmp, "both.json")
    for flag, want in (((), "READY FOR REVIEW"), (("--text-only",), "TEXT ONLY, READY FOR REVIEW WITHOUT IMAGE INPUT")):
        f.tool("plan", "o/Seer", "-o", plan, *flag)
        r = f.tool("run", plan, "--work", w, "--quant-bin", f.quant, "--check-cmd", f.check)
        has = os.path.exists(os.path.join(w, "upload", "mmproj-f.gguf"))
        check(r.returncode == 0 and verdict(w) == want and has == (not flag), "%s: rc %s %s, projector in the package: %s" % (flag or "with images", r.returncode, verdict(w), has))


def test_packaged_again(f):
    """One folder, packaged as one file, in parts, in other parts: only the last package is in it."""
    f.model("o/Plain")
    f.family("fam-again")
    for split, more in (("", 0), ("600", 4), ("160000", 2), ("", 0)):
        r, root = f.batch("again", ["o/Plain"], **({"BUILD_MODEL_SPLIT_BYTES": split} if split else {}))
        up = os.path.join(root, "Plain", "upload")
        parts = [n for n in sorted(os.listdir(up)) if n.endswith(".gguf")]
        n = len(parts)
        check(r.returncode == 0 and verdict(os.path.dirname(up)) == "READY FOR REVIEW" and (n > 1 and all("-of-%05d" % n in p for p in parts) if more else n == 1),
              "split at %s bytes: rc %s, %s %s" % (split or "no", r.returncode, parts, verdict(os.path.dirname(up))))


def test_rebuilt(f):
    """Finding 3: the test of the file before says nothing about this one."""
    f.model("o/Plain")
    f.family("fam-re")
    r, root = f.batch("re", ["o/Plain"])
    w = os.path.join(root, "Plain")
    check(r.returncode == 0 and verdict(w) == "READY FOR REVIEW", "the first build is ready: rc %s %s %s" % (r.returncode, verdict(w), r.stderr[-300:]))
    f.family("fam-re", types={"output.weight": "Q8_0"})
    r, root = f.batch("re", ["o/Plain"], check=False)
    check(verdict(w).startswith("NOT READY") and "check.json is about another file" in read(w, "REVIEW.md"), "the rebuilt file was never served: %s" % verdict(w))
    check(f.tool("handoff", w).returncode == 4 and not os.path.exists(os.path.join(root, "batch.json")), "handoff says the same, and the batch record of the first build is gone")
    r, root = f.batch("re", ["o/Plain"])
    check(r.returncode == 0 and verdict(w) == "READY FOR REVIEW", "tested again it is ready again: %s" % verdict(w))
    r = f.tool("run", os.path.join(w, "plan.json"), "--work", w, "--quant-bin", f.quant, "--check-cmd", "true {model}")
    check(verdict(w).startswith("NOT READY"), "a check that writes no result leaves none of an earlier one: %s" % verdict(w))


def test_names(f):
    """Finding 4: two fine-tunes of one base are two models."""
    for repo in ("alice/Medical-Tune", "bob/Pirate-Tune", "carol/Pirate-Tune"):
        f.model(repo, ["base_model:o/Base-Model-it"])
    f.model("someone/Base-Model-it-GGUF")
    f.family("fam-names", source="o/Base-Model-it")
    r, root = f.batch("names", ["alice/Medical-Tune", "bob/Pirate-Tune", "someone/Base-Model-it-GGUF"])
    got = {m["slug"]: m["model"] for m in loaded(os.path.join(root, "batch.json"))["models"]} if os.path.exists(os.path.join(root, "batch.json")) else {}
    check(r.returncode == 0 and got == {"medical-tune": "Medical-Tune/upload/Medical-Tune-Q4_0-ROCmFP4.gguf", "pirate-tune": "Pirate-Tune/upload/Pirate-Tune-Q4_0-ROCmFP4.gguf",
                                        "base-model-it": "Base-Model-it-GGUF/upload/Base-Model-it-Q4_0-ROCmFP4.gguf"}, "each under its own name: rc %s %s" % (r.returncode, got))
    r, root = f.batch("twins", ["bob/Pirate-Tune", "carol/Pirate-Tune"])
    check(sorted(n for n in os.listdir(root) if os.path.isdir(os.path.join(root, n))) == ["bob-Pirate-Tune", "carol-Pirate-Tune"], "two models of one name do not share a folder")
    check(r.returncode == 1 and "slug is used twice" in r.stdout and not os.path.exists(os.path.join(root, "batch.json")), "and a record that names one model twice fails the batch: rc %s" % r.returncode)


def test_plan_elsewhere(f):
    """Finding 5: the plan file may lie anywhere."""
    f.model("o/Seer", IMAGE)
    f.family("fam-plan", mmproj={"ship": True})
    plan, w = os.path.join(f.tmp, "elsewhere.json"), os.path.join(f.tmp, "wp")
    f.tool("plan", "o/Seer", "-o", plan)
    r = f.tool("run", plan, "--work", w, "--quant-bin", f.quant, "--check-cmd", f.check)
    check(r.returncode == 0 and loaded(os.path.join(w, "check.json")).get("vision", {}).get("passed") and verdict(w) == "READY FOR REVIEW",
          "the image check runs: rc %s %s" % (r.returncode, verdict(w)))
    check(os.path.exists(os.path.join(w, "plan.json")) and loaded(os.path.join(w, "plan.json")) == loaded(plan), "the plan in use stays in the folder")
    # an older plan, or one that was edited: a build that cannot have images is refused by the run too
    f.family("fam-plan")
    r = f.tool("run", plan, "--work", os.path.join(f.tmp, "wq"), "--quant-bin", f.quant, "--check-cmd", f.check)
    check(r.returncode == 3 and "--text-only" in r.stderr and not os.path.exists(os.path.join(f.tmp, "wq", "source")), "a run without a projector stops before the download: rc %s %s" % (r.returncode, r.stderr[-200:]))


def test_replaced_tools(f):
    """Finding 7: the quantizer or the matrix is replaced while the source arrives."""
    f.model("o/Plain")
    f.family("fam-tools", imatrix="recompute")
    plan, matrix, tool = (os.path.join(f.tmp, n) for n in ("tools.json", "im.gguf", "quant-that-changes"))
    f.tool("plan", "o/Plain", "-o", plan)
    for victim in (tool, matrix):
        with open(matrix, "wb") as out:
            out.write(b"GGUF matrix")
        change = "if '--input-part' in sys.argv:\n    p = %r\n    old = open(p).read(); os.remove(p); open(p, 'w').write(old + '\\n# newer\\n'); os.chmod(p, 0o755)\n" % victim
        with open(tool, "w") as out:
            out.write(t.STUB.replace("def rd(path):", change + "def rd(path):", 1))
        os.chmod(tool, os.stat(tool).st_mode | stat.S_IXUSR)
        w = os.path.join(f.tmp, "w-" + os.path.basename(victim))
        cmd = ("run", plan, "--work", w, "--quant-bin", tool, "--imatrix", matrix, "--until", "verify")
        r = f.tool(*cmd)
        if not os.path.exists(os.path.join(w, "stages", "03-quantize.json")):
            check(False, "%s: the build ran: rc %s %s" % (os.path.basename(victim), r.returncode, r.stderr[-300:]))
            continue
        rec = loaded(os.path.join(w, "stages", "03-quantize.json"))
        with open(victim, "rb") as now:
            named = sha(now.read()) in [i["sha256"] for i in rec["inputs"]]
        check(r.returncode == 0 and rec.get("during_download") is False and named and "%s was replaced" % os.path.basename(victim) in r.stderr,
              "%s: the build of the old one is made again: rc %s during_download %s" % (os.path.basename(victim), r.returncode, rec.get("during_download")))


def main():
    for fn in (test_images, test_text_only, test_packaged_again, test_rebuilt, test_names, test_plan_elsewhere, test_replaced_tools):
        tmp = tempfile.mkdtemp(prefix="factory-ready-")
        f = Factory(tmp)
        try:
            fn(f)
        except Exception as e:
            check(False, "%s: %s: %s" % (fn.__name__, type(e).__name__, e))
        finally:
            f.hub.stop()
            shutil.rmtree(tmp, ignore_errors=True)
    print("FAILURES %d" % t.FAIL)
    return 1 if t.FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
