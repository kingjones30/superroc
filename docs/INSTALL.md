# Installing Super Roc

Super Roc ships as a Linux x86_64 archive for AMD gfx1151 hardware (AMD ROCm
7.2), attached to every release with a `SHA256SUMS`, and as a container image
published with every release at `ghcr.io/kingjones30/superroc`. The archive
itself documents its own unpacking in `INSTALL.md`; this page covers the parts
that depend on the distribution you run.

## Check an install before you start a server

`install.sh` lies beside `bin/` in the unpacked archive:

```bash
./install.sh
```

The archives up to 0.27.3 do not hold it. Fetch it for them and name the `bin`
directory:

```bash
curl -fsSLO https://raw.githubusercontent.com/kingjones30/superroc/v0.27.3/install.sh
sh install.sh /path/to/archive/bin
```

It prints one PASS or FAIL line for each of four checks - the GPU is an
AMD gfx1151 part and the kernel driver is up, the ROCm runtime is 7.2 and its
libraries resolve, every library `bin/superroc` needs is found, and total
memory - and for every FAIL it prints the fix command for Ubuntu/Debian,
Fedora and Arch, or the one-line container command. It checks only: it never
installs, configures or downloads anything.

## Other Linux distributions (Fedora, Arch, ...)

The release archive carries the libraries a distribution may name differently
in its own `lib/`, next to `bin/`: ICU 74, libjpeg 8, libpng 16, libwebp and
libsharpyuv, as the Ubuntu 24.04 sonames. `bin/superroc` finds them through an
old-style run path relative to itself, so the archive runs where it is
unpacked and a system-wide install copies the three directories together:

```bash
sudo cp -r superroc-X.Y.Z-linux-x86_64-rocm7.2-gfx1151/{bin,lib,share} /usr/local/
```

The standalone archive (`superroc-X.Y.Z-linux-x86_64-gfx1151-standalone.tar.gz`)
also carries AMD's ROCm libraries, in `lib/rocm/lib`, so nothing of ROCm has to
be installed. Its `INSTALL.md` has the package list for each distribution.

What is still the distribution's job:

- The ROCm 7.2 runtime. On Ubuntu and Debian it comes from AMD's package
  repository (the commands are in `INSTALL.md` inside the archive); Fedora and
  Arch have no distribution package for it, so the container below is the
  supported way to run there.
- `libcurl.so.4`, `libcrypto.so.3`, `libgomp.so.1` and `libz.so.1`. The
  system OpenSSL 3 libraries need to match the system libcurl. On a minimal
  installation, install the dependencies for your distribution
  (`sudo apt install libcurl4t64 libssl3t64 libgomp1 zlib1g`,
  `sudo dnf install libcurl openssl-libs libgomp zlib`,
  `sudo pacman -S --needed curl openssl zlib`).

`install.sh` above is the fastest way to see which of the two it is on your
system: it names the exact missing library rather than the usual
"cannot open shared object file" line.

## The Linux kernel and CVE-2026-143645

Linux 5.14 and later have a fault in the AMD GPU driver
([CVE-2026-143645](https://www.cve.org/CVERecord?id=CVE-2026-143645)). When
memory is short, the kernel moves pages or writes them to swap. If it takes
pages away from two registered memory ranges of one program at the same
moment, the driver waits for the GPU only once, and a copy that is still
running writes to, or reads from, a page that has a new owner. The result is
wrong data without any error message.

It is fixed in 6.1.195, 6.6.165, 6.12.121, 6.18.67, 7.3.8 and 7.4. Kernels of a
distribution have numbers of their own; the fix is in if this prints a line
(Ubuntu and Debian):

```bash
zgrep -h "wait for the queue quiesce in concurrent SVM evictions" \
  /usr/share/doc/linux-image-$(uname -r)/changelog.Debian.gz
```

Super Roc works around it on every kernel. Since 0.20.0 it starts the GPU
runtime with `GPU_PINNED_MIN_XFER_SIZE=1048576` and
`HSA_USERPTR_FOR_PAGED_MEM=0`, so copies go through buffers that the kernel
cannot move. A value you set yourself is kept, and setting either of them gives
the protection up.

Two kinds of memory are left that the kernel can still move: the part of a model
and its conversations that does not fit the memory the GPU driver may use, and
the weights of models that the GPU reads from ordinary memory.
What you can do today: use a kernel with the fix, or keep enough memory free,
so that the kernel has no reason to move pages.

## The container

The image holds the release archive plus the ROCm 7.2 runtime packages the
binary links, on Ubuntu 24.04. It needs the GPU devices, a models volume and,
for rootless podman on SELinux, two extra flags.

Rootless podman (SELinux enforcing, models in `./models`):

```bash
podman run --rm --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --userns=keep-id --security-opt label=disable \
  -p 127.0.0.1:8080:8080 \
  -v ./models:/models:Z \
  ghcr.io/kingjones30/superroc:X.Y.Z \
  serve -i 0.0.0.0 -p 8080 llm -m /models/model.gguf --context 32768
```

Rootful `docker run` (the daemon runs as root, so no SELinux or user
namespace flags; add the render group if the video group is not enough):

```bash
docker run --rm --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  -p 127.0.0.1:8080:8080 \
  -v "$PWD/models:/models" \
  ghcr.io/kingjones30/superroc:X.Y.Z \
  serve -i 0.0.0.0 -p 8080 llm -m /models/model.gguf --context 32768
```

Notes:

- `--device /dev/kfd --device /dev/dri` are the GPU; without them the image
  starts but sees no GPU.
- `--group-add keep-groups` (rootless podman) or `--group-add video
  --group-add render` (rootful) carry the host's device groups into the
  container; rootless podman cannot add a group by name, hence `keep-groups`.
- `--userns=keep-id` and `--security-opt label=disable` are rootless-podman
  flags for SELinux systems: the first keeps your uid, the second skips
  relabelling the models volume (a `:Z` suffix on the volume does the same
  job for that volume alone).
- `-p 127.0.0.1:8080:8080` publishes the server on this computer only (write
  `127.0.0.1`, not `localhost`, which may resolve to `::1`). Inside the
  container the server listens on `-i 0.0.0.0`: the published port reaches
  the container's network interface, not its own loopback, so a server bound
  to `127.0.0.1` inside the container is never reached. The server's warning
  about listening without `--api-key` refers to the container's address; the
  `127.0.0.1:` prefix on `-p` is what keeps the port private.
- The default command of the image is `serve --help`, so
  `podman run --rm ... ghcr.io/kingjones30/superroc:X.Y.Z` prints the server
  options.
