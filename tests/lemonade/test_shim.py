"""DRYRUN tests for tools/lemonade/llama-server (the Super Roc shim).

Run from the repo root: python3 -m unittest discover tests/lemonade
"""

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHIM_SRC = ROOT / "tools" / "lemonade" / "llama-server"
SUPERROC_BIN = "/opt/superroc/bin/superroc"
STOCK_BIN = "/stock/llama-server"


def _gguf_string(text):
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def write_gguf(path, arch, width=4096):
    """Minimal GGUF v3 header; arch sits behind other KV types on purpose."""
    kvs = b""
    kvs += _gguf_string("general.name") + struct.pack("<I", 8) + _gguf_string("tiny")
    kvs += _gguf_string("some.count") + struct.pack("<I", 4) + struct.pack("<I", 7)
    kvs += (_gguf_string("some.scores") + struct.pack("<I", 9)
            + struct.pack("<I", 6) + struct.pack("<Q", 2)
            + struct.pack("<ff", 0.5, 1.5))
    kvs += _gguf_string("general.architecture") + struct.pack("<I", 8) + _gguf_string(arch)
    kvs += (_gguf_string(arch + ".embedding_length") + struct.pack("<I", 4)
            + struct.pack("<I", width))
    with open(path, "wb") as fh:
        fh.write(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0)
                 + struct.pack("<Q", 5) + kvs)


def write_raw(path, kv_count, kv_bytes):
    """GGUF v3 shell with caller-supplied kv count + bytes (cap tests)."""
    with open(path, "wb") as fh:
        fh.write(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0)
                 + struct.pack("<Q", kv_count) + kv_bytes)


def _arch_kv(arch):
    return (_gguf_string("general.architecture") + struct.pack("<I", 8)
            + _gguf_string(arch))


def write_gguf_with_tensors(path, arch, types, width=4096):
    """Minimal GGUF v3 header with tensor infos of the given storage types.

    No tensor data is written: the shim reads the header only.
    """
    kvs = b""
    kvs += _gguf_string("general.name") + struct.pack("<I", 8) + _gguf_string("tiny")
    kvs += _gguf_string("general.architecture") + struct.pack("<I", 8) + _gguf_string(arch)
    kvs += (_gguf_string(arch + ".embedding_length") + struct.pack("<I", 4)
            + struct.pack("<I", width))
    infos = b""
    for i, ttype in enumerate(types):
        infos += _gguf_string("blk.0.weight%d" % i)
        infos += struct.pack("<I", 1) + struct.pack("<Q", 32)
        infos += struct.pack("<I", ttype) + struct.pack("<Q", 0)
    with open(path, "wb") as fh:
        fh.write(b"GGUF" + struct.pack("<I", 3)
                 + struct.pack("<Q", len(types))
                 + struct.pack("<Q", 3) + kvs + infos)


class ShimTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shim-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.shim = self.tmp / "llama-server"
        shutil.copy(SHIM_SRC, self.shim)
        (self.tmp / "superroc-models.json").write_text(json.dumps({
            "per-model.gguf": ["--think", "off"],
            "tuned.gguf": ["--think", "off", "-t", "0", "--top-k=5"],
            "unsafe.gguf": ["--think", "off", "--host", "0.0.0.0",
                            "-p", "9999", "--trace", "--api-key", "secret",
                            "--cache-disk=/tmp/cache", "-m", "/evil.gguf"],
        }))
        self.model = self.tmp / "Model-Q4.gguf"
        write_gguf(self.model, "qwen35")

    def run_shim_full(self, args, extra_env=None):
        env = {k: v for k, v in os.environ.items() if not k.startswith("SUPERROC_")}
        env.update({
            "SUPERROC_SHIM_DRYRUN": "1",
            "SUPERROC_BIN": SUPERROC_BIN,
            "SUPERROC_FALLBACK_LLAMA_SERVER": STOCK_BIN,
        })
        if extra_env:
            env.update(extra_env)
        proc = subprocess.run(
            [sys.executable, str(self.shim)] + [str(a) for a in args],
            capture_output=True, text=True, env=env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout), proc.stderr

    def run_shim(self, args, extra_env=None):
        return self.run_shim_full(args, extra_env)[0]

    def superroc_prefix(self, model, served):
        return [SUPERROC_BIN, "serve", "-i", "127.0.0.1", "-p", "8080",
                "-j", "1", "llm", "-m", str(model),
                "--served-model-name", served, "--accept-any-model-name"]

    def test_superroc_basic(self):
        out = self.run_shim(["-m", self.model])
        self.assertEqual(out["mode"], "superroc")
        self.assertEqual(out["argv"], self.superroc_prefix(self.model, "Model-Q4"))

    def test_fallback_gemma3(self):
        gemma = self.tmp / "gemma.gguf"
        write_gguf(gemma, "gemma3")
        out = self.run_shim(["-m", gemma, "--jinja"])
        self.assertEqual(out["mode"], "fallback")
        self.assertEqual(out["argv"], [STOCK_BIN, "-m", str(gemma), "--jinja"])

    def test_plain_qwen_runs_on_the_stock_server(self):
        # superroc cannot load these: its Qwen layers are the hybrid ones.
        for arch in ("qwen2", "qwen3"):
            plain = self.tmp / (arch + ".gguf")
            write_gguf(plain, arch)
            out = self.run_shim(["-m", plain, "--temp", "0.6"])
            self.assertEqual(out["mode"], "fallback")
            self.assertIn(arch, out["reason"])

    def test_fallback_unreadable(self):
        bad = self.tmp / "bad.gguf"
        bad.write_bytes(b"not a gguf file at all")
        self.assertEqual(self.run_shim(["-m", bad])["mode"], "fallback")
        missing = self.tmp / "missing.gguf"
        self.assertEqual(self.run_shim(["-m", missing])["mode"], "fallback")

    def test_mtp_mapping(self):
        out = self.run_shim(["-m", self.model, "--spec-type", "draft-mtp",
                             "--spec-draft-n-max", "3"])
        self.assertEqual(out["argv"],
                         self.superroc_prefix(self.model, "Model-Q4")
                         + ["--speculative", "mtp", "-d", "3"])

    def test_mtp_drafter_path(self):
        out = self.run_shim(["-m", self.model, "--spec-type", "draft-mtp",
                             "--model-draft", "/x/mtp.gguf"])
        argv = out["argv"]
        start = argv.index("--speculative")
        self.assertEqual(argv[start:start + 4],
                         ["--speculative", "mtp", "--mtp-model", "/x/mtp.gguf"])
        plain = self.run_shim(["-m", self.model, "--spec-type", "draft-mtp"])
        self.assertNotIn("--mtp-model", plain["argv"])
        dflash = self.run_shim(["-m", self.model, "--spec-type", "draft-mtp",
                                "--model-draft", "/x/Qwen3.8-27B-DFlash2-Q4_K_M.gguf"])
        self.assertNotIn("--mtp-model", dflash["argv"])

    def test_dflash_mapping(self):
        out = self.run_shim(["-m", self.model, "--spec-type", "draft-dflash",
                             "--model-draft", "/draft.gguf"])
        self.assertEqual(out["argv"],
                         self.superroc_prefix(self.model, "Model-Q4")
                         + ["--speculative", "dflash2",
                            "--dflash-model", "/draft.gguf"])

    def test_ctx_host_port_mmproj(self):
        out = self.run_shim(["-m", self.model, "-c", "32768",
                             "--host", "0.0.0.0", "--port", "18080",
                             "--mmproj", "/mm.gguf"])
        self.assertEqual(out["argv"],
                         [SUPERROC_BIN, "serve", "-i", "0.0.0.0", "-p", "18080",
                          "-j", "1", "llm", "-m", str(self.model),
                          "--served-model-name", "Model-Q4",
                          "--accept-any-model-name",
                          "-c", "32768", "--mmproj", "/mm.gguf"])
        out0 = self.run_shim(["-m", self.model, "-c", "0"])
        self.assertNotIn("-c", out0["argv"])

    def test_parallel_mapping(self):
        out = self.run_shim(["-m", self.model, "--parallel", "4"])
        argv = self.superroc_prefix(self.model, "Model-Q4")
        argv[argv.index("-j") + 1] = "4"
        self.assertEqual(out["argv"], argv)
        out2 = self.run_shim(["-m", self.model, "-np", "2"])
        argv2 = self.superroc_prefix(self.model, "Model-Q4")
        argv2[argv2.index("-j") + 1] = "2"
        self.assertEqual(out2["argv"], argv2)
        out3 = self.run_shim(["-m", self.model, "--parallel=3"])
        argv3 = self.superroc_prefix(self.model, "Model-Q4")
        argv3[argv3.index("-j") + 1] = "3"
        self.assertEqual(out3["argv"], argv3)

    def test_context_split_between_requests(self):
        # What Lemonade starts for 4 requests at once with 32768 tokens each.
        lemonade = ["-m", self.model, "--parallel", "4", "--no-kv-unified",
                    "--ctx-size", "131072"]
        out, err = self.run_shim_full(lemonade)
        self.assertEqual(out["mode"], "superroc", out["reason"])
        argv = out["argv"]
        self.assertEqual(argv[argv.index("-j") + 1], "4")
        self.assertEqual(argv[argv.index("-c") + 1], "32768")
        self.assertIn("4 requests at once, 32768 context tokens each", err)

        def context(*args):
            argv = self.run_shim(["-m", self.model] + list(args))["argv"]
            return argv[argv.index("-c") + 1] if "-c" in argv else None

        # Without the flag, and with its opposite, each request has all of it.
        self.assertEqual(context("-np", "4", "-c", "131072"), "131072")
        self.assertEqual(context("-np", "4", "--kv-unified", "-c", "131072"),
                         "131072")
        self.assertEqual(context("-np", "4", "-no-kvu", "-kvu", "-c", "8192"),
                         "8192")
        # The flag may come first, and one request keeps the total.
        self.assertEqual(context("-no-kvu", "-c", "8192", "-np", "2"), "4096")
        self.assertEqual(context("-no-kvu", "-c", "8192"), "8192")
        # A remainder is rounded down; 0 is the model's own context.
        self.assertEqual(context("-no-kvu", "-c", "10000", "-np", "3"), "3333")
        self.assertIsNone(context("-no-kvu", "-c", "0", "-np", "4"))
        few = self.run_shim(["-m", self.model, "-no-kvu", "-c", "3", "-np", "4"])
        self.assertEqual(few["mode"], "fallback")

    def test_every_flag_lemonade_passes(self):
        # The full command line of a chat model, with the per-architecture
        # defaults Lemonade adds for qwen35.
        out, err = self.run_shim_full([
            "-m", self.model, "--ctx-size", "16384", "--parallel", "2",
            "--no-kv-unified", "--device", "ROCm0", "--port", "8001",
            "--host", "0.0.0.0", "--jinja", "--metrics", "-lv", "4",
            "--mmproj", "/mm.gguf", "--no-mmproj-offload",
            "--temp", "1.0", "--top-p", "0.95", "--top-k", "20",
            "--min-p", "0.00", "--repeat-penalty", "1.0",
            "--chat-template-kwargs", '{"preserve_thinking":true}'])
        self.assertEqual(out["mode"], "superroc", out["reason"])
        self.assertEqual(out["argv"], [
            SUPERROC_BIN, "serve", "-i", "0.0.0.0", "-p", "8001", "-j", "2",
            "llm", "-m", str(self.model), "--served-model-name", "Model-Q4",
            "--accept-any-model-name", "-c", "8192", "--mmproj", "/mm.gguf",
            "--temperature", "1.0", "--top-p", "0.95", "--top-k", "20",
            "--min-p", "0.00", "--repeat-penalty", "1.0",
            "--preserve-thinking", "on"])

    def test_architecture_defaults_do_not_hand_over(self):
        # Lemonade's resources/architecture_defaults.json, release 2026.52.0.
        for line in (
                "--temp 1.0 --top-p 0.95 --top-k 64",
                "--temp 0.6 --top-p 0.95",
                "--temp 0.6 --top-p 0.85 --top-k 20 --min-p 0.0 "
                "--repeat-penalty 1.0",
                "--temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0 "
                "--presence-penalty 1.0"):
            out = self.run_shim(["-m", self.model] + line.split())
            self.assertEqual(out["mode"], "superroc", line)

    def test_sampler_values(self):
        def tail(*args):
            out = self.run_shim(["-m", self.model] + list(args))
            if out["mode"] != "superroc":
                return out["reason"]
            return out["argv"][len(self.superroc_prefix(self.model, "x")):]

        self.assertEqual(tail("--temperature", "0", "-s", "7"),
                         ["--temperature", "0", "--seed", "7"])
        self.assertEqual(tail("--temp", "0.3", "--temp=0.7"),
                         ["--temperature", "0.7"])
        # Zero and below both mean no top-k limit.
        self.assertEqual(tail("--top-k", "-1"), ["--top-k", "0"])
        # superroc serve would refuse to start with these.
        for args in (["--temp", "5"], ["--temp", "nan"], ["--top-p", "1.5"],
                     ["--top-k", "2.5"], ["--min-p", ""],
                     ["--repeat-penalty", "0"], ["--repeat-last-n", "-1"]):
            self.assertIn(args[0], tail(*args))

    def test_chat_template_kwargs(self):
        def tail(*texts):
            args = ["-m", self.model]
            for text in texts:
                args += ["--chat-template-kwargs", text]
            out = self.run_shim(args)
            if out["mode"] != "superroc":
                return out["reason"]
            return out["argv"][len(self.superroc_prefix(self.model, "x")):]

        self.assertEqual(tail('{"enable_thinking": false}'), ["--think", "off"])
        self.assertEqual(tail('{"reasoning_effort": "low"}'),
                         ["--reasoning-effort", "low"])
        self.assertEqual(tail('{"reasoning_effort": "none"}'), ["--think", "off"])
        self.assertEqual(
            tail('{"reasoning_strength": "high"}'),
            ["--chat-template-kwargs", '{"reasoning_strength": "high"}'])
        # A second use adds its keys and replaces the same ones.
        self.assertEqual(
            tail('{"preserve_thinking": true, "enable_thinking": false}',
                 '{"enable_thinking": true}'),
            ["--preserve-thinking", "on", "--think", "on"])
        self.assertEqual(tail("{}"), [])
        for text in ('{"custom_key": 1}', '{"enable_thinking": "yes"}',
                     '{"reasoning_effort": "extreme"}', "[]", "not json",
                     '{"enable_thinking": false, "reasoning_effort": "low"}'):
            self.assertIn("--chat-template-kwargs", tail(text))

    def test_per_model_args_win(self):
        model = self.tmp / "tuned.gguf"
        write_gguf(model, "qwen35")
        out, err = self.run_shim_full([
            "-m", model, "--temp", "1.0", "--top-k", "20", "--min-p", "0.1",
            "--chat-template-kwargs", '{"reasoning_effort": "high"}'])
        self.assertEqual(out["argv"],
                         self.superroc_prefix(model, "tuned")
                         + ["--min-p", "0.1", "--think", "off", "-t", "0",
                            "--top-k=5"])
        self.assertIn("Lemonade's value is not used: --temperature 1.0, "
                      "--top-k 20, --reasoning-effort high", err)

    def test_stock_tuning_flags_have_no_effect(self):
        for args in (["--no-mmap"], ["--mmap"], ["--mlock"], ["--slots"],
                     ["--load-mode", "none"], ["--gpu-layers", "99"],
                     ["--threads", "8"], ["-tb", "8"], ["--flash-attn", "on"],
                     ["-b", "4096", "-ub", "4096"]):
            out = self.run_shim(["-m", self.model] + args)
            self.assertEqual(out["argv"],
                             self.superroc_prefix(self.model, "Model-Q4"), args)

    def test_no_mmproj(self):
        out = self.run_shim(["-m", self.model, "--mmproj", "/mm.gguf",
                             "--no-mmproj"])
        self.assertEqual(out["argv"],
                         self.superroc_prefix(self.model, "Model-Q4"))

    def test_no_mmproj_beside_an_image_file(self):
        # Super Roc looks for the file beside these models only; an older
        # superroc does not know "off", so nobody else is given it.
        (self.tmp / "mmproj-BF16.gguf").write_bytes(b"")
        for arch, width, off in (("qwen4exp", 2560, True),
                                 ("qwen35", 5120, True),
                                 ("qwen35", 4096, False),
                                 ("qwen35moe", 2048, False),
                                 ("lfm2", 1024, False)):
            write_gguf(self.model, arch, width)
            out = self.run_shim(["-m", self.model, "--no-mmproj"])
            self.assertEqual(out["argv"],
                             self.superroc_prefix(self.model, "Model-Q4")
                             + (["--mmproj", "off"] if off else []),
                             (arch, width))
            out = self.run_shim(["-m", self.model])
            self.assertNotIn("--mmproj", out["argv"])

    def test_images_super_roc_does_not_read(self):
        # Super Roc refuses these image files at load; the stock server reads
        # them, so it gets the model.
        for arch, width, mode in (
                ("qwen35", 5120, "superroc"), ("qwen35", 4096, "superroc"),
                ("qwen35", 2560, "fallback"), ("qwen35", 2048, "fallback"),
                ("qwen35moe", 2048, "superroc"),
                ("qwen35moe", 4096, "fallback"), ("qwen4exp", 2560, "superroc"),
                ("bailingmoe3", 2048, "superroc"),
                ("muse-glimmer", 2048, "superroc"),
                ("lfm2", 1024, "fallback"), ("lfm2moe", 2048, "fallback"),
                ("flint", 4096, "fallback"), ("llama", 4096, "fallback"),
                ("deepseek4", 4096, "fallback")):
            write_gguf(self.model, arch, width)
            out = self.run_shim(["-m", self.model, "--mmproj", "/mm.gguf"])
            self.assertEqual(out["mode"], mode, (arch, width))
            if mode == "fallback":
                self.assertIn("does not read images", out["reason"])
            out = self.run_shim(["-m", self.model])
            self.assertEqual(out["mode"], "superroc", arch)

    def test_unused_drafter_is_said(self):
        out, err = self.run_shim_full(["-m", self.model, "--model-draft",
                                       "/x/draft.gguf"])
        self.assertEqual(out["argv"],
                         self.superroc_prefix(self.model, "Model-Q4"))
        self.assertIn("--model-draft draft.gguf is not used", err)

    def test_hand_over_names_the_flag(self):
        # A stock server that prints its arguments: the line must come from
        # the launcher, before it is replaced by that server.
        stock = self.tmp / "stock"
        stock.write_text("#!/bin/sh\necho \"stock $*\"\n")
        stock.chmod(0o755)
        env = {k: v for k, v in os.environ.items() if not k.startswith("SUPERROC_")}
        env.update({"SUPERROC_BIN": "/missing/superroc",
                    "SUPERROC_FALLBACK_LLAMA_SERVER": str(stock)})

        def run(*args):
            return subprocess.run(
                [sys.executable, str(self.shim), "-m", str(self.model)]
                + list(args), capture_output=True, text=True, env=env)

        for args in (["--lora", "/x.gguf"], ["--embeddings"],
                     ["--pooling", "none"], ["--reranking"], ["--temp", "9"],
                     ["--chat-template-kwargs", '{"custom_key": 1}']):
            proc = run(*args)
            self.assertEqual(proc.returncode, 0)
            self.assertEqual(proc.stdout,
                             "stock -m %s %s\n" % (self.model, " ".join(args)))
            lines = proc.stderr.splitlines()
            self.assertEqual(len(lines), 1, proc.stderr)
            self.assertTrue(lines[0].startswith(
                "super-roc shim: not running on Super Roc: "), lines[0])
            self.assertIn(args[0], lines[0])
            self.assertIn(str(stock), lines[0])

    def test_parallel_bad_value_fallback(self):
        for bad in ["0", "-1", "two"]:
            out = self.run_shim(["-m", self.model, "--parallel", bad])
            self.assertEqual(out["mode"], "fallback", bad)

    def test_unknown_flag_fallback(self):
        out = self.run_shim(["-m", self.model, "--some-unknown-flag"])
        self.assertEqual(out["mode"], "fallback")

    def test_embeddings_fallback(self):
        out = self.run_shim(["-m", self.model, "--embeddings"])
        self.assertEqual(out["mode"], "fallback")
        out2 = self.run_shim(["-m", self.model, "--pooling", "none"])
        self.assertEqual(out2["mode"], "fallback")

    def test_per_model_and_extra_args(self):
        pm = self.tmp / "per-model.gguf"
        write_gguf(pm, "qwen35")
        out = self.run_shim(["-m", pm],
                            {"SUPERROC_EXTRA_ARGS": "--foo bar"})
        self.assertEqual(out["argv"],
                         self.superroc_prefix(pm, "per-model")
                         + ["--think", "off", "--foo", "bar"])

    def test_header_caps_fallback(self):
        # kv_count over the 65536 cap, with a valid arch KV after it.
        p = self.tmp / "cap-kv.gguf"
        write_raw(p, 65537, _arch_kv("qwen35"))
        self.assertEqual(self.run_shim(["-m", p])["mode"], "fallback")
        # Key string length over the 1 MiB cap.
        p = self.tmp / "cap-str.gguf"
        write_raw(p, 1, struct.pack("<Q", (1 << 20) + 1) + b"x" * 8)
        self.assertEqual(self.run_shim(["-m", p])["mode"], "fallback")
        # Array element count over the 1<<20 cap, before the arch KV.
        arr = (_gguf_string("some.scores") + struct.pack("<I", 9)
               + struct.pack("<I", 4) + struct.pack("<Q", (1 << 20) + 1))
        p = self.tmp / "cap-arr.gguf"
        write_raw(p, 2, arr + _arch_kv("qwen35"))
        self.assertEqual(self.run_shim(["-m", p])["mode"], "fallback")

    def test_unsafe_args_dropped(self):
        um = self.tmp / "unsafe.gguf"
        write_gguf(um, "qwen35")
        out, err = self.run_shim_full(
            ["-m", um],
            {"SUPERROC_EXTRA_ARGS": "--port 9998 --host=0.0.0.0 --foo bar"})
        self.assertEqual(out["argv"],
                         self.superroc_prefix(um, "unsafe")
                         + ["--think", "off", "--foo", "bar"])
        self.assertIn("dropped unsafe arg --host from superroc-models.json",
                      err)
        self.assertIn("dropped unsafe arg --port from SUPERROC_EXTRA_ARGS",
                      err)

    def test_unsafe_args_all_forms_dropped(self):
        um = self.tmp / "unsafe2.gguf"
        write_gguf(um, "qwen35")
        out, err = self.run_shim_full(
            ["-m", um],
            {"SUPERROC_EXTRA_ARGS": "--api-key-file /tmp/k --api-key-file=/tmp/k "
                                    "--model /tmp/x.gguf -i 0.0.0.0 --foo bar"})
        self.assertEqual(out["argv"],
                         self.superroc_prefix(um, "unsafe2")
                         + ["--foo", "bar"])
        for flag in ("--api-key-file", "--model", "-i"):
            self.assertIn(f"dropped unsafe arg {flag} from SUPERROC_EXTRA_ARGS",
                          err)

    def test_lemonade_api_key_falls_back(self):
        out = self.run_shim(["-m", self.model, "--api-key", "secret"])
        self.assertEqual(out["mode"], "fallback")

    def test_new_families_run_on_super_roc(self):
        for arch in ("inkling2_loop", "nemochonk", "gemma4", "raon1"):
            model = self.tmp / ("%s.gguf" % arch)
            write_gguf(model, arch)
            out = self.run_shim(["-m", model])
            self.assertEqual(out["mode"], "superroc", arch)
            self.assertIn(arch, out["reason"])

    def test_kquant_only_file_goes_to_stock(self):
        # A file with only types the engine never reads (Q6_K dense rows):
        # the stock server reads them, so it gets the model.
        model = self.tmp / "inkling-k.gguf"
        write_gguf_with_tensors(model, "inkling2_loop", [8, 0, 14])
        out = self.run_shim(["-m", model])
        self.assertEqual(out["mode"], "fallback")
        self.assertIn("tensor type 14", out["reason"])

    def test_rocmfp4_file_stays_on_super_roc(self):
        model = self.tmp / "inkling-fp4.gguf"
        write_gguf_with_tensors(model, "inkling2_loop", [8, 0, 100])
        out = self.run_shim(["-m", model])
        self.assertEqual(out["mode"], "superroc")

    def test_mixed_file_stays_on_super_roc(self):
        # A file with an unknown type beside a ROCmFP4 one is one of ours:
        # the engine then names the tensor it cannot read.
        model = self.tmp / "inkling-mix.gguf"
        write_gguf_with_tensors(model, "inkling2_loop", [14, 100])
        out = self.run_shim(["-m", model])
        self.assertEqual(out["mode"], "superroc")

    def test_draft_without_spec_type_maps_dflash(self):
        model = self.tmp / "inkling.gguf"
        write_gguf(model, "inkling2_loop")
        draft = self.tmp / "draft.gguf"
        write_gguf(draft, "dflash")
        out = self.run_shim(["-m", model, "--model-draft", draft])
        start = out["argv"].index("--speculative")
        self.assertEqual(out["argv"][start:start + 4],
                         ["--speculative", "dflash2",
                          "--dflash-model", str(draft)])
        stock = self.tmp / "stock-draft.gguf"
        write_gguf(stock, "qwen3_dflash2")
        out2 = self.run_shim(["-m", model, "--model-draft", stock])
        start2 = out2["argv"].index("--speculative")
        self.assertEqual(out2["argv"][start2:start2 + 4],
                         ["--speculative", "dflash2",
                          "--dflash-model", str(stock)])

    def test_draft_of_unknown_kind_is_unused(self):
        model = self.tmp / "inkling2.gguf"
        write_gguf(model, "inkling2_loop")
        plain = self.tmp / "plain-draft.gguf"
        write_gguf(plain, "qwen35")
        out, err = self.run_shim_full(
            ["-m", model, "--model-draft", plain])
        self.assertEqual(out["mode"], "superroc")
        self.assertNotIn("--speculative", out["argv"])
        self.assertIn("is not used", err)

    def test_missing_recipe_auto_is_dropped(self):
        model = self.tmp / "recipe.gguf"
        write_gguf(model, "qwen35")
        (self.tmp / "superroc-models.json").write_text(json.dumps({
            "recipe.gguf": ["--recipe", "auto", "--think", "off"]}))
        out, err = self.run_shim_full(["-m", model])
        self.assertEqual(out["mode"], "superroc")
        self.assertNotIn("--recipe", out["argv"])
        self.assertIn("--think", out["argv"])
        self.assertIn("dropped --recipe auto", err)

    def test_missing_recipe_path_is_dropped(self):
        model = self.tmp / "recipe2.gguf"
        write_gguf(model, "qwen35")
        (self.tmp / "superroc-models.json").write_text(json.dumps({
            "recipe2.gguf": ["--recipe", "missing.json"]}))
        out, err = self.run_shim_full(["-m", model])
        self.assertNotIn("--recipe", out["argv"])
        self.assertIn("dropped --recipe missing.json", err)

    def test_shipped_recipe_beside_the_script(self):
        model = self.tmp / "recipe4.gguf"
        write_gguf(model, "qwen35")
        (self.tmp / "superroc-models.json").write_text(json.dumps({
            "recipe4.gguf": ["--recipe", "@recipes/recipe4.recipe.json"]}))
        out, err = self.run_shim_full(["-m", model])
        self.assertNotIn("--recipe", out["argv"])      # not installed: said and left out
        self.assertIn("dropped --recipe", err)
        (self.tmp / "recipes").mkdir()
        recipe = self.tmp / "recipes" / "recipe4.recipe.json"
        recipe.write_text("{}")
        out, err = self.run_shim_full(["-m", model])
        at = out["argv"].index("--recipe")
        self.assertEqual(Path(out["argv"][at + 1]).resolve(), recipe.resolve())
        self.assertNotIn("dropped", err)

    def test_draft_head_is_known_by_its_name(self):
        model = self.tmp / "trunk.gguf"
        write_gguf(model, "gemma4")
        head = self.tmp / "mtp-trunk-Q8_0.gguf"
        write_gguf(head, "gemma4")
        out, err = self.run_shim_full(["-m", model, "--model-draft", head])
        at = out["argv"].index("--mtp-model")
        self.assertEqual(out["argv"][at + 1], str(head))
        self.assertEqual(out["argv"][at - 1], "mtp")
        self.assertNotIn("is not used", err)

    def test_present_recipe_auto_is_kept(self):
        model = self.tmp / "recipe3.gguf"
        write_gguf(model, "qwen35")
        (self.tmp / "superroc-recipe.json").write_text("{}")
        (self.tmp / "superroc-models.json").write_text(json.dumps({
            "recipe3.gguf": ["--recipe", "auto"]}))
        out, err = self.run_shim_full(["-m", model])
        self.assertIn("--recipe", out["argv"])
        self.assertNotIn("dropped", err)

    def test_version(self):
        proc = subprocess.run([sys.executable, str(self.shim), "--version"],
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(proc.stdout, "version: 1 (super-roc)\n")


if __name__ == "__main__":
    unittest.main()
