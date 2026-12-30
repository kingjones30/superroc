#ifndef SUPERROC_CORE_HIP_DIRECT_PROGRAM_HPP_
#define SUPERROC_CORE_HIP_DIRECT_PROGRAM_HPP_

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace superroc::hip {

/// What a captured graph does not say by itself. A pass that may become a
/// DirectProgram is captured with one of these alive on its thread; the
/// helpers below then note each copy, and each launch that needs nothing from
/// the launch before it although both use one allocation.
class DirectNotes {
public:
  explicit DirectNotes(hipStream_t stream);
  ~DirectNotes();
  DirectNotes(const DirectNotes&) = delete;
  DirectNotes& operator=(const DirectNotes&) = delete;

  struct Copy {
    std::size_t node;
    void* dst;
    const void* src;
    std::size_t bytes;
  };
  [[nodiscard]] const std::vector<Copy>& copies() const { return copies_; }
  [[nodiscard]] const std::vector<std::size_t>& overlaps() const {
    return overlaps_;
  }

private:
  friend hipError_t DirectMemcpyAsync(void* dst, const void* src,
                                      std::size_t bytes, hipMemcpyKind kind,
                                      hipStream_t stream);
  friend void DirectOverlap();
  [[nodiscard]] std::size_t NextNode() const;

  hipStream_t stream_;
  DirectNotes* previous_;
  std::vector<Copy> copies_;
  std::vector<std::size_t> overlaps_;
};

/// hipMemcpyAsync that leaves a note when its stream is being captured.
hipError_t DirectMemcpyAsync(void* dst, const void* src, std::size_t bytes,
                             hipMemcpyKind kind, hipStream_t stream);

/// The next launch reads nothing that the launch right before it writes, and
/// writes nothing that launch touches: the two may run at the same time.
void DirectOverlap();

/// A captured pass as a ready list of packets on a queue of our own. The HIP
/// graph waits for each launch and drops the GPU's first-level caches before
/// the next one; here launches that share no memory any of them writes run
/// side by side. A replay is one copy of the packets and one doorbell.
class DirectProgram {
public:
  /// SUPERROC_DIRECT_QUEUE: 0 leaves a pass a HIP graph, 1 keeps the graph's
  /// order, 2 (the default) schedules the launches by data dependence.
  [[nodiscard]] static unsigned Mode();

  /// Translates `graph`, captured on `stream` under `notes`. Returns null and
  /// says why when any node is not fully understood: a program is complete or
  /// it does not exist. On gfx1151 the step is also kept as one command list
  /// started by a single vendor packet; steps a list cannot express keep the
  /// packets, and so does SUPERROC_DIRECT_PM4=0.
  [[nodiscard]] static std::unique_ptr<DirectProgram> Build(
      hipGraph_t graph, const DirectNotes& notes, hipStream_t stream,
      std::string* why);
  ~DirectProgram();
  DirectProgram(const DirectProgram&) = delete;
  DirectProgram& operator=(const DirectProgram&) = delete;

  /// Starts the pass after every program launched earlier. The caller has
  /// drained the HIP streams this pass depends on.
  [[nodiscard]] bool Launch(std::string* error);
  /// Blocks until this program's last launch has finished.
  [[nodiscard]] bool Wait(std::string* error);
  [[nodiscard]] std::size_t size() const;
  /// Launches that wait for all earlier ones; the others run beside one.
  [[nodiscard]] std::size_t groups() const;

private:
  struct Impl;
  explicit DirectProgram(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

/// Launches and groups of a pass whose graph has its real dependencies.
struct GraphGroups {
  std::size_t launches{0};
  std::size_t groups{0};
};

/// True where passes run as graphs with their real dependencies: on AMD's HRX
/// runtime, unless SUPERROC_GRAPH_GROUPS=0 or SUPERROC_DIRECT_QUEUE is 0 or 1.
[[nodiscard]] bool GroupsGraphs();

/// Replaces the one chain of a captured `graph` by the dependencies its
/// launches really have, with the rule DirectProgram uses. The runtime then
/// runs launches of one group side by side. Call it before the graph is
/// instantiated. On false `why` says why; the graph is unchanged when
/// `out->launches` is 0 and must not run otherwise.
[[nodiscard]] bool GroupGraph(hipGraph_t graph, const DirectNotes& notes,
                              hipStream_t stream, GraphGroups* out,
                              std::string* why);

}  // namespace superroc::hip
#endif  // ENGINE_ENABLE_HIP

#endif  // SUPERROC_CORE_HIP_DIRECT_PROGRAM_HPP_
