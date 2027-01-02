#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "qfn_mmq.h"
#include "src/core/hip/managed_alloc.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/models/qwen38_flash_next/batch_switches.hpp"
#include "src/models/qwen38_flash_next/draft_vocab.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/executor.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/mtp_sampling.hpp"

namespace superroc::models::qwen38_flash_next::rocm {
namespace {

constexpr std::uint32_t kBatchSessions = 8;
constexpr std::uint32_t kDecodeRows = 8;
constexpr std::uint32_t kOnceRows = kBatchSessions * kDecodeRows;
constexpr std::uint32_t kOnceExpertRows = 32;
/// Key-tile splits of a narrow attention row, as in Executor::Attention.
constexpr std::uint32_t kBatchAttentionSplits = 8;

/// SUPERROC_FN_BATCH_ATTENTION: the attention steps of all requests share one
/// launch each instead of one per request. A row keeps its bits.
bool BatchAttention(const Config& c) {
  return BatchOn(BatchSwitch::kAttention, c.hidden_size);
}

/// The geometry BatchedAttention is written for.
bool BatchAttentionGeometry(const Config& c) {
  return c.compress_ratio == 4 && c.head_dim == 256 && c.num_kv_heads != 0 &&
         c.num_heads % c.num_kv_heads == 0 &&
         (c.num_heads / c.num_kv_heads) % 4 == 0 && c.indexer_heads == 4 &&
         c.indexer_head_dim == 128;
}

/// SUPERROC_FN_BATCH_ONCE: a pass of nine to 64 rows takes one launch per
/// weight matrix instead of one per eight rows, so each weight is read once
/// for all requests. A row keeps the bits of the eight-row launches.
bool BatchOnce(const Config& c) {
  return BatchOn(BatchSwitch::kOnce, c.hidden_size);
}

bool IsFp4(const DeviceTensor& w) {
  return w.type == core::GgmlType::kQ4_0_ROCMFP4 ||
         w.type == core::GgmlType::kQ4_0_ROCMFP4_FAST;
}

bool Fail(std::string* error, const std::string& message) {
  if (error != nullptr) {
    *error = message;
  }
  return false;
}

bool Check(hipError_t status, std::string* error) {
  return status == hipSuccess || Fail(error, std::string("batched forward: ") +
                                                 hipGetErrorString(status));
}

// A cancelled row stops touching its private state. Shared projections retain
// their row layout so cancellation cannot change a peer's arithmetic/order.
template<class Item>
bool AnyActive(std::span<const Item> items) {
  bool active = false;
  for (const auto& item : items)
    active |= item.session->CheckCancellation(nullptr);
  return active;
}

WeightType EmbeddingType(core::GgmlType type) {
  switch (type) {
    case core::GgmlType::kBF16:
      return WeightType::kBF16;
    case core::GgmlType::kF16:
      return WeightType::kF16;
    case core::GgmlType::kQ8_0:
      return WeightType::kQ8_0;
    case core::GgmlType::kF32:
      return WeightType::kF32;
    default:
      throw std::logic_error("unsupported Flash-Next embedding format");
  }
}

}  // namespace

Executor::Scratch Executor::RowScratch(const Scratch& b,
                                       std::uint32_t offset) const {
  const Config& c = config();
  const std::size_t r = offset;
  auto s = b;
  s.tokens += r;
  s.res += r * c.HcDim();
  s.xn += r * c.HcDim();
  s.xn_half += r * c.HcDim();
  s.lo += r * c.hc_low_rank;
  s.hc_gate += r * c.HcDim();
  s.mixed += r * c.hidden_size;
  s.inject += r * c.hc_count * HcInjectParts(c.hidden_size);
  s.block_out += r * c.hidden_size;
  s.qkv += r * c.SsmConvChannels();
  s.z += r * c.SsmValueDim();
  s.qkvz += r * (c.SsmConvChannels() + c.SsmValueDim());
  s.alpha_beta += r * 2 * c.ssm_num_v_heads;
  s.qn += r * c.SsmKeyDim();
  s.kn += r * c.SsmKeyDim();
  s.gdn_raw += r * c.SsmValueDim();
  s.gdn_out += r * c.SsmValueDim();
  s.qg += r * (2 * c.AttentionQDim() + 2 * c.AttentionKvDim());
  s.q += r * c.AttentionQDim();
  s.attn_gate += r * c.AttentionQDim();
  s.k += r * c.AttentionKvDim();
  s.v += r * c.AttentionKvDim();
  s.iq += r * c.indexer_heads * c.indexer_head_dim;
  s.ik += r * c.indexer_head_dim;
  s.mask += r * mask_words_;
  s.ctx += r * c.AttentionQDim();
  if (c.ple_layer >= 0) {
    s.ple_emb += r * c.PleEmbeddingDim();
    s.ple_key += r * c.HcDim();
    s.ple_value += r * c.hidden_size;
    s.ple_query += r * c.HcDim();
    s.ple_gated += r * c.HcDim();
    s.ple_norm += r * c.HcDim();
    s.ple_conv += r * c.HcDim();
  }
  s.router += r * (c.num_experts + 1);
  s.ids += r * c.num_experts_used;
  s.weights += r * c.num_experts_used;
  s.gate_e += r * c.num_experts_used * c.expert_ff;
  s.up_e += r * c.num_experts_used * c.expert_ff;
  s.down_e += r * c.num_experts_used * c.hidden_size;
  s.shexp_gate += r * c.shared_expert_ff;
  s.shexp_up += r * c.shared_expert_ff;
  s.shexp_out += r * c.hidden_size;
  s.shexp_half += r * c.shared_expert_ff;
  if (has_mtp()) {
    s.mtp_h += r * c.HcDim();
    s.mtp_embd += r * c.hidden_size;
    // This allocation aliases qkvz, but has a different row stride.
    s.mtp_eproj += r * c.hidden_size;
    s.mtp_res += r * c.HcDim();
  }
  // Activation staging, attention partials and convolution staging have
  // one consumer at a time on stream_. They remain at the allocation base.
  return s;
}

void Executor::UseScratch(const Scratch& scratch) const {
  s_ = scratch;
  q8t_src_ = nullptr;
  half_src_ = nullptr;
  xn_half_ = false;
  moe_pending_ = false;
  moe_fuse_pending_ = false;
  moe8_fuse_pending_ = false;
}

bool Executor::AllocateBatch(std::string* error) const {
  return batch_logits_ != nullptr ||
         Check(hip::AllocateDevice(
                   &batch_logits_,
                   static_cast<std::size_t>(kBatchSessions) *
                       std::min(kDecodeRows, options_.max_logit_rows) *
                       config().vocab_size * sizeof(float)),
               error);
}

std::size_t Executor::BatchAttentionBytes() const {
  const auto& c = config();
  if (batch_attention_counts_ != nullptr || !BatchAttention(c) ||
      !BatchAttentionGeometry(c))
    return 0;
  const std::size_t rows = std::min(kOnceRows, options_.max_batch);
  return std::size_t{c.num_layers + 1} * kBatchSessions *
             sizeof(*batch_attention_) +
         rows *
             (std::size_t{c.num_heads} * kBatchAttentionSplits *
                  (c.head_dim + 2) * sizeof(float) +
              (c.indexer_top_k / c.compress_ratio + 1) * sizeof(std::uint32_t));
}

bool Executor::AllocateBatchAttention() const {
  if (batch_attention_counts_ != nullptr)
    return true;
  const auto& c = config();
  const std::size_t items = std::size_t{c.num_layers + 1} * kBatchSessions *
                            sizeof(*batch_attention_);
  const std::size_t rows = std::min(kOnceRows, options_.max_batch);
  const std::size_t budget = c.indexer_top_k / c.compress_ratio;
  // `counts` goes last: it marks the set complete.
  const bool complete =
      (batch_attention_host_ != nullptr ||
       host_allocations_.Allocate(&batch_attention_host_, items) ==
           hipSuccess) &&
      (batch_attention_ != nullptr ||
       hip::AllocateDevice(&batch_attention_, items) == hipSuccess) &&
      (batch_attention_partials_ != nullptr ||
       hip::AllocateDevice(&batch_attention_partials_,
                           rows * c.num_heads * kBatchAttentionSplits *
                               (c.head_dim + 2) * sizeof(float)) ==
           hipSuccess) &&
      (batch_attention_lists_ != nullptr ||
       hip::AllocateDevice(&batch_attention_lists_,
                           rows * budget * sizeof(std::uint32_t)) ==
           hipSuccess) &&
      hip::AllocateDevice(&batch_attention_counts_,
                          rows * sizeof(std::uint32_t)) == hipSuccess;
  // The caller goes on without the shared launch. The error would stay set and
  // fail the next checked launch.
  if (!complete)
    (void)hipGetLastError();
  return complete;
}

bool Executor::PlanBatchAttention(
    std::uint32_t slot, std::span<const BatchAttentionRequest> requests,
    BatchAttentionShape* shape) const {
  const auto& c = config();
  *shape = {};
  if (requests.size() < 2 || requests.size() > kBatchSessions)
    return false;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    // Requests past the depth gate select through the bounded prefilter.
    if (r.state == nullptr || r.state->k_cache == nullptr ||
        r.state->v_cache == nullptr || r.state->index_k == nullptr ||
        r.state->block_k == nullptr || r.state->block_k8 != nullptr ||
        r.first != shape->rows)
      return false;
    batch_attention_host_[slot * kBatchSessions + i] = {
        r.state->k_cache,
        r.state->v_cache,
        r.state->index_k,
        r.state->block_k,
        r.state->rope,
        r.first,
        r.rows,
        r.position,
        r.position - r.first,
        std::bit_ceil(
            std::min(r.max_context, c.indexer_top_k + options_.max_batch)),
        shape->pool_blocks,
        r.pool,
        r.blocks - shape->pool_blocks,
        r.sparse ? 1U : 0U};
    shape->rows += r.rows;
    shape->pool_blocks += r.pool;
    if (r.sparse)
      shape->live_blocks = std::max(shape->live_blocks,
                                    (r.position + r.rows) / c.compress_ratio);
  }
  const auto stride = (shape->live_blocks + 31) / 32 * 32;
  return shape->rows <= std::min(kOnceRows, options_.max_batch) &&
         stride <= mask_words_ * 32 &&
         std::size_t{stride} * shape->rows <= select_score_floats_;
}

bool Executor::UploadBatchAttention(std::uint32_t first, std::uint32_t count,
                                    std::string* error) const {
  const auto at = std::size_t{first} * kBatchSessions;
  return Check(hipMemcpyAsync(batch_attention_ + at, batch_attention_host_ + at,
                              std::size_t{count} * kBatchSessions *
                                  sizeof(*batch_attention_),
                              hipMemcpyHostToDevice, stream_),
               error);
}

bool Executor::RunBatchAttention(const DeviceLayer& l, std::uint32_t slot,
                                 const BatchAttentionShape& shape,
                                 std::uint32_t count, std::uint32_t active,
                                 std::string* error) const {
  const auto& c = config();
  const auto rows = shape.rows;
  const bool sparse = shape.live_blocks != 0;
  // The indexer keys and queries read the mixed rows of every request.
  bool shared = false;
  if (sparse && BatchOnce(config()) && rows > kDecodeRows &&
      IsFp4(l.indexer_k) && IsFp4(l.indexer_q) &&
      l.indexer_k.cols == c.hidden_size && l.indexer_q.cols == c.hidden_size) {
    const std::int8_t* xq = nullptr;
    const float* xd = nullptr;
    if (!QuantizeOnce(s_.mixed, rows, c.hidden_size, &xq, &xd, error))
      return false;
    for (const auto& [w, out] :
         {std::pair{&l.indexer_k, s_.ik}, std::pair{&l.indexer_q, s_.iq}})
      if (superroc_fp4_gemv_q8_tiles(static_cast<int>(w->type), w->data, xq, xd,
                                     out, w->cols, w->rows, rows, stream_) != 0)
        return Fail(error, "read-once indexer projection failed");
    shared = true;
  }
  if (!shared &&
      (!DenseBatch(l.indexer_k, s_.mixed, s_.ik, rows, error) ||
       (sparse && !DenseBatch(l.indexer_q, s_.mixed, s_.iq, rows, error))))
    return false;
  const bool stacked = !l.attn_qkv.empty();
  BatchedAttentionPlan p{};
  p.batch = {batch_attention_ + std::size_t{slot} * kBatchSessions, count,
             active};
  p.rows = rows;
  p.qg = s_.qg;
  p.qg_stride = stacked ? static_cast<std::uint32_t>(l.attn_qkv.rows)
                        : 2 * c.AttentionQDim();
  p.k_in = stacked ? nullptr : s_.k;
  p.v_in = stacked ? nullptr : s_.v;
  p.q_gamma = l.attn_q_norm.f32();
  p.k_gamma = l.attn_k_norm.f32();
  p.q = s_.q;
  p.gate = s_.attn_gate;
  p.index_rows = s_.ik;
  p.index_queries = s_.iq;
  p.index_q_gamma = l.indexer_q_norm.f32();
  p.index_k_gamma = l.indexer_k_norm.f32();
  p.scores = s_.scores;
  p.score_stride = (shape.live_blocks + 31) / 32 * 32;
  p.live_blocks = shape.live_blocks;
  p.pool_blocks = shape.pool_blocks;
  p.mask = s_.mask;
  p.mask_words = mask_words_;
  p.lists = batch_attention_lists_;
  p.counts = batch_attention_counts_;
  p.budget = c.indexer_top_k / c.compress_ratio;
  p.dense_below = c.indexer_top_k;
  p.partials = batch_attention_partials_;
  p.splits = kBatchAttentionSplits;
  p.out = s_.ctx;
  p.heads = c.num_heads;
  p.kv_heads = c.num_kv_heads;
  p.d = c.head_dim;
  p.rotary_dim = c.rotary_dim;
  p.indexer_heads = c.indexer_heads;
  p.indexer_dim = c.indexer_head_dim;
  p.ratio = c.compress_ratio;
  p.theta = c.rope_theta;
  p.eps = c.rms_eps;
  return BatchedAttention(p, stream_) ||
         Fail(error, "batched attention launch failed");
}

template<class Items>
bool Executor::ClearInactiveContext(const Items& items,
                                    std::span<const std::uint32_t> offsets,
                                    std::uint32_t active,
                                    std::string* error) const {
  const std::size_t row = config().AttentionQDim();
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (((active >> i) & 1U) == 0 &&
        !Check(hipMemsetAsync(s_.ctx + offsets[i] * row, 0,
                              items[i].tokens.size() * row * sizeof(float),
                              stream_),
               error))
      return false;
  }
  return true;
}

bool Executor::HcMixBatch(const DeviceMixer& m, const float* res, bool normed,
                          float* mixed, float* inject, std::uint32_t rows,
                          std::string* error) const {
  const auto& c = config();
  xn_half_ = false;
  DropReadyQ8();  // the batched route rewrites xn and mixed unfused
  if (!normed)
    RmsNormRows(res, m.norm.f32(), s_.xn, rows, c.HcDim(), c.hc_count,
                c.rms_eps, stream_);
  if (!DenseBatch(m.down, s_.xn, s_.lo, rows, error))
    return false;
  SiluScale(s_.lo, 1.0F / static_cast<float>(c.hc_count),
            std::size_t{rows} * c.hc_low_rank, stream_);
  if (!DenseBatch(m.up, s_.lo, s_.hc_gate, rows, error))
    return false;
  const bool fused_inject = inject != nullptr && !m.inject.empty() &&
                            m.inject.type == core::GgmlType::kF32;
  q8t_src_ = nullptr;
  half_src_ = nullptr;
  // Keep each row's scalar epilogue/reduction independently of the total
  // row count, including prompt replay and concatenated decode batches.
  HcMixEpilogue(s_.xn, s_.hc_gate, fused_inject ? m.inject.f32() : nullptr,
                mixed, inject, rows, c.hidden_size, c.hc_count, stream_);
  inject_parts_ = fused_inject ? HcInjectParts(c.hidden_size) : 1;
  if (inject != nullptr && !m.inject.empty() && !fused_inject) {
    if (!DenseBatch(m.inject, s_.xn, inject, rows, error))
      return false;
  }
  return true;
}

void Executor::CombineBatch(float* res, const float* gamma,
                            std::uint32_t rows) const {
  const auto& c = config();
  DropReadyQ8();
  HcCombine(res, s_.block_out, s_.inject, inject_parts_, gamma, s_.xn, rows,
            c.hidden_size, c.hc_count, c.rms_eps, stream_, true);
}

bool Executor::MtpForwardBatch(std::span<const MtpBatchItem> items,
                               std::string* error, bool cache_only) const {
  const Config& c = config();
  DropReadyQ8();
  if (!has_mtp() || items.empty() || items.size() > kBatchSessions) {
    return Fail(error, "invalid MTP body batch");
  }
  std::array<std::uint32_t, kBatchSessions> offsets{};
  std::array<std::uint32_t, kBatchSessions> final_rows{};
  std::uint32_t rows = 0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    const auto n = item.tokens.size();
    if (item.session == nullptr || item.session->owner_ != this ||
        !item.session->mtp_enabled_ || n == 0 || n > kDecodeRows ||
        (item.hidden_row < 0 &&
         (n != 1 || !item.session->mtp_.residual_valid)) ||
        (item.hidden_row >= 0 &&
         static_cast<std::uint32_t>(item.hidden_row) + n >
             options_.max_speculative) ||
        item.session->mtp_.position + n > item.session->max_context_) {
      return Fail(error, "invalid MTP body request");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (items[j].session == item.session)
        return Fail(error, "MTP body requests must be independent");
    }
    for (const auto token : item.tokens) {
      if (token < 0 || static_cast<std::uint32_t>(token) >= c.vocab_size)
        return Fail(error, "MTP token out of range");
    }
    offsets[i] = rows;
    rows += n;
    final_rows[i] = rows - 1;
  }
  if (rows > options_.max_batch)
    return Fail(error, "MTP body batch exceeds executor capacity");
  if (!AnyActive(items))
    return true;
  // Each session's depth-gated paths follow its stored context.
  for (const auto& item : items) {
    if (!UpdateDepthGate(*item.session, error))
      return false;
  }
  if (items.size() == 1) {
    const auto& item = items.front();
    return MtpForward(*item.session, item.tokens, item.hidden_row, {}, error);
  }
  if (c.num_experts_used != c.num_experts_file) {
    // The draft head routes the file's expert count (ActiveExperts) while
    // the batched MoE and its row scratch stride by the trunk's count. Run
    // each session alone so a reduced trunk count leaves drafts unchanged.
    for (const auto& item : items) {
      if (!item.session->Cancelled() &&
          !MtpForward(*item.session, item.tokens, item.hidden_row, {}, error))
        return false;
    }
    return true;
  }
  // Each session's drafter selection row (SUPERROC_FN_MTP_REUSE_SELECT)
  // follows the single-session rule: a chain step reuses the row its own
  // previous drafter pass wrote, and every sparse pass writes it.
  std::array<bool, kBatchSessions> reuse_now{};
  std::array<bool, kBatchSessions> writes_mask{};
  for (std::size_t i = 0; i < items.size(); ++i) {
    auto& session = *items[i].session;
    const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
    const bool sparse = MtpSparse(session.mtp_.position + n);
    reuse_now[i] = MtpReuseNow(session, items[i].hidden_row, n, sparse);
    writes_mask[i] = MtpWritesMask(session, sparse, false);
    session.mtp_mask_at_ = Session::kNoMtpMask;
  }
  for (const auto& item : items) {
    auto& session = *item.session;
    if (!session.Cancelled() && session.continuation_hooks_) {
      const auto end = session.mtp_.position +
                       static_cast<std::uint32_t>(item.tokens.size());
      session.continuation_hooks_->BeforeWrite(
          true, session.mtp_.position, end, session.mtp_.blocks,
          end > c.indexer_top_k ? end / c.compress_ratio : session.mtp_.blocks);
    }
  }
  for (const auto& item : items)
    if (!item.session->Cancelled())
      item.session->PreserveSnapshots(item.session->position_,
                                      item.session->mtp_.position);
  if (!AllocateBatch(error) ||
      (batch_controls_ == nullptr &&
       !Check(host_allocations_.Allocate(
                  &batch_controls_, kBatchSessions * sizeof(Session::Control)),
              error))) {
    return false;
  }
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    const auto& session = *item.session;
    batch_controls_[i] = {session.position_, session.blocks_,
                          session.mtp_.position, item.hidden_row,
                          session.mtp_.blocks};
    std::copy(item.tokens.begin(), item.tokens.end(),
              tokens_host_ + offsets[i]);
  }
  const Scratch base = s_;
  const auto& l = model_->mtp();
  // The draft block's descriptors follow the trunk layers' in the table.
  const auto attention_state = [](const Session& session) {
    Session::AttentionState attention;
    attention.rope = session.vision_input_.rope();
    attention.k_cache = session.mtp_.k_cache;
    attention.v_cache = session.mtp_.v_cache;
    attention.index_k = session.mtp_.index_k;
    attention.block_k = session.mtp_.block_k;
    attention.block_k8 = session.mtp_.block_k8;
    attention.block_meta = session.mtp_.block_meta;
    return attention;
  };
  BatchAttentionShape attention_shape;
  bool batch_attention =
      BatchAttention(config()) && rows <= kOnceRows &&
      BatchAttentionGeometry(c) &&
      (l.attn_qkv.empty() ||
       l.attn_qkv.rows == 2 * (c.AttentionQDim() + c.AttentionKvDim())) &&
      std::none_of(items.begin(), items.end(),
                   [](const auto& item) { return item.session->mtp_reuse_; });
  batch_attention = batch_attention && AllocateBatchAttention();
  if (batch_attention) {
    std::array<Session::AttentionState, kBatchSessions> states;
    std::array<BatchAttentionRequest, kBatchSessions> requests;
    for (std::size_t i = 0; i < items.size(); ++i) {
      const auto& session = *items[i].session;
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      const bool sparse = MtpSparse(session.mtp_.position + n);
      const auto complete = (session.mtp_.position + n) / c.compress_ratio;
      states[i] = attention_state(session);
      requests[i] = {&states[i],
                     session.max_context_,
                     offsets[i],
                     n,
                     session.mtp_.position,
                     session.mtp_.blocks,
                     sparse ? complete - session.mtp_.blocks : 0,
                     sparse};
    }
    batch_attention = PlanBatchAttention(
        c.num_layers, std::span(requests).first(items.size()),
        &attention_shape);
  }
  const auto body = [&]() {
    if (!AnyActive(items))
      return true;
    if (batch_attention && !UploadBatchAttention(c.num_layers, 1, error))
      return false;
    if (!Check(hipMemcpyAsync(base.tokens, tokens_host_,
                              rows * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream_),
               error))
      return false;
    EmbedTokens(model_->token_embd().data,
                EmbeddingType(model_->token_embd().type), base.tokens,
                base.mtp_embd, rows, c.hidden_size, 1, stream_);
    RmsNormRows(base.mtp_embd, l.nextn_enorm.f32(), base.mtp_embd, rows,
                c.hidden_size, 1, c.rms_eps, stream_);
    for (std::size_t i = 0; i < items.size(); ++i) {
      auto& session = *items[i].session;
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      UseScratch(RowScratch(base, offsets[i]));
      if (!Check(hipMemcpyAsync(session.control_, batch_controls_ + i,
                                sizeof(Session::Control), hipMemcpyHostToDevice,
                                stream_),
                 error))
        return false;
      MtpHidden(session.mtp_.target_hidden, session.mtp_.h,
                &session.control_->hidden_row, s_.mtp_h, n, c.HcDim(), stream_);
    }
    // The same per-stream or pooled norm as the single-session drafter.
    RmsNormRows(base.mtp_h, l.nextn_hnorm.f32(), base.mtp_h, rows, c.HcDim(),
                MtpHnormGroups(), c.rms_eps, stream_);
    UseScratch(base);
    // Persistent draft KV uses the same projections for every prompt split,
    // catch-up length and number of independent sessions.
    if (!DenseBatch(l.nextn_fc_embedding, base.mtp_embd, base.mtp_eproj, rows,
                    error) ||
        !DenseBatch(l.nextn_fc_hidden, base.mtp_h, base.mtp_res,
                    rows * c.hc_count, error))
      return false;
    MtpAddEmbedding(base.mtp_eproj, base.mtp_res, rows, c.hidden_size,
                    c.hc_count, stream_);
    if (!HcMixBatch(l.hc_attn, base.mtp_res, false, base.mixed, base.inject,
                    rows, error))
      return false;
    if (!l.attn_qkv.empty()) {
      if (!DenseBatch(l.attn_qkv, base.mixed, base.qg, rows, error))
        return false;
    } else if (!DenseBatch(l.attn_q, base.mixed, base.qg, rows, error) ||
               !DenseBatch(l.attn_k, base.mixed, base.k, rows, error) ||
               !DenseBatch(l.attn_v, base.mixed, base.v, rows, error)) {
      return false;
    }
    if (batch_attention) {
      std::uint32_t active = 0;
      for (std::size_t i = 0; i < items.size(); ++i) {
        auto& session = *items[i].session;
        if (!session.CheckCancellation(nullptr))
          continue;
        active |= 1U << i;
        ++session.mutation_epoch_;
        session.mtp_.residual_valid = false;
      }
      if (active != 0 &&
          !RunBatchAttention(l, c.num_layers, attention_shape,
                             static_cast<std::uint32_t>(items.size()), active,
                             error))
        return false;
      if (!ClearInactiveContext(items, offsets, active, error))
        return false;
    }
    for (std::size_t i = 0; i < items.size() && !batch_attention; ++i) {
      auto& session = *items[i].session;
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      auto view = RowScratch(base, offsets[i]);
      if (l.attn_qkv.empty())
        view.qg = base.qg + std::size_t{offsets[i]} * 2 * c.AttentionQDim();
      UseScratch(view);
      if (!session.CheckCancellation(nullptr)) {
        if (!Check(hipMemsetAsync(
                       s_.ctx, 0,
                       std::size_t{n} * c.AttentionQDim() * sizeof(float),
                       stream_),
                   error))
          return false;
        continue;
      }
      ++session.mutation_epoch_;
      session.mtp_.residual_valid = false;
      auto attention = attention_state(session);
      const bool sparse = MtpSparse(session.mtp_.position + n);
      const auto complete = (session.mtp_.position + n) / c.compress_ratio;
      const auto pool = sparse ? complete - session.mtp_.blocks : 0;
      struct MtpAttentionScope {
        const Executor* e;
        ~MtpAttentionScope() {
          e->mtp_attention_ = false;
          e->mtp_reuse_now_ = false;
          e->mtp_mask_ = nullptr;
        }
      } mtp_scope{this};
      mtp_attention_ = session.mtp_reuse_;
      mtp_reuse_now_ = reuse_now[i];
      mtp_mask_ = session.mtp_mask_;
      if (!Attention(l, attention, s_.mixed, s_.block_out, n,
                     &session.control_->mtp_position,
                     &session.control_->mtp_blocks, session.mtp_.position, pool,
                     session.max_context_, sparse, error, false, true, false))
        return false;
    }
    // On an all-DFlash pass only the attention caches and indexer
    // state survive. The next catch-up starts from verified target rows.
    if (cache_only)
      return true;
    // Attention retains every catch-up KV row. Only each final residual
    // contributes to the next proposal, so compact those rows before the
    // output projection and FFN. A one-row tail in the original eight-row
    // projection has different scalar rounding.
    const bool compact_tail = rows > kDecodeRows && rows % kDecodeRows != 1;
    Scratch tail = base;
    if (compact_tail) {
      tail.mtp_res = base.res;
      tail.ctx = base.qg;
      // In place, like mtp_res: final_rows[i] >= i, and the copies run one
      // after another. Not in mtp_h: that is xn, which the first combine
      // writes while its later work groups still read their partials.
      tail.inject = base.inject;
      for (std::size_t i = 0; i < items.size(); ++i) {
        const auto r = final_rows[i];
        const auto copy = [&](float* dst, const float* src, std::size_t width) {
          // The first rows often stand in their place already.
          if (dst == src && r == i)
            return true;
          return Check(hipMemcpyAsync(dst + i * width, src + r * width,
                                      width * sizeof(float),
                                      hipMemcpyDeviceToDevice, stream_),
                       error);
        };
        if (!copy(tail.mtp_res, base.mtp_res, c.HcDim()) ||
            !copy(tail.ctx, base.ctx, c.AttentionQDim()) ||
            !copy(tail.inject, base.inject, c.hc_count * inject_parts_))
          return false;
      }
    }
    const auto tail_rows =
        compact_tail ? static_cast<std::uint32_t>(items.size()) : rows;
    UseScratch(tail);
    if (!DenseBatch(l.attn_out, tail.ctx, tail.block_out, tail_rows, error))
      return false;
    CombineBatch(tail.mtp_res, l.hc_ffn.norm.f32(), tail_rows);
    if (!HcMixBatch(l.hc_ffn, tail.mtp_res, true, tail.mixed, tail.inject,
                    tail_rows, error))
      return false;
    if (!AnyActive(items))
      return true;
    if (!MoeBatch(l, tail.mixed, tail.block_out, tail_rows, error))
      return false;
    CombineBatch(tail.mtp_res, nullptr, tail_rows);
    for (std::size_t i = 0; i < items.size(); ++i) {
      if (!items[i].session->CheckCancellation(nullptr))
        continue;
      if (!Check(
              hipMemcpyAsync(
                  items[i].session->mtp_.h,
                  tail.mtp_res + (compact_tail ? i : final_rows[i]) * c.HcDim(),
                  c.HcDim() * sizeof(float), hipMemcpyDeviceToDevice, stream_),
              error))
        return false;
    }
    return true;
  };
  bool ok = false;
  try {
    ok = body();
  } catch (...) {
    (void)hipStreamSynchronize(stream_);
    UseScratch(base);
    throw;
  }
  const auto status = hipStreamSynchronize(stream_);
  UseScratch(base);
  if (!ok || !Check(status, error))
    return false;
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    if (item.session->Cancelled())
      continue;
    if (writes_mask[i])
      item.session->mtp_mask_at_ = static_cast<std::uint32_t>(
          item.session->mtp_.position + item.tokens.size() - 1);
    item.session->mtp_.position += item.tokens.size();
    item.session->mtp_.residual_valid = !cache_only;
    if (MtpSparse(item.session->mtp_.position))
      item.session->mtp_.blocks =
          item.session->mtp_.position / c.compress_ratio;
  }
  return true;
}

bool Executor::MtpHeads(std::span<const MtpHeadItem> items,
                        std::string* error) const {
  selected_logits_ = nullptr;
  if (!has_mtp() || items.empty() || items.size() > kBatchSessions ||
      items.size() > options_.max_batch) {
    return Fail(error, "invalid MTP head batch");
  }
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    if (item.session == nullptr || item.session->owner_ != this ||
        !item.session->mtp_enabled_ || item.session->mtp_.position == 0 ||
        !item.session->mtp_.residual_valid || item.output.kv_only ||
        item.output.trace != nullptr ||
        (item.output.token == nullptr && item.output.candidates == nullptr)) {
      return Fail(error, "invalid MTP head request");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (items[j].session == item.session) {
        return Fail(error, "MTP head requests must be independent");
      }
    }
  }
  const auto& head = model_->mtp().nextn_head;
  if (!AnyActive(items))
    return true;
  if (items.size() == 1) {
    for (const auto& item : items) {
      if (!item.session->CheckCancellation(nullptr))
        continue;
      if (!MtpHead(head, item.session->mtp_.h, item.output.token != nullptr,
                   item.output.candidates != nullptr,
                   UseDraftSubset(*item.session, item.output.draft_subset)
                       ? item.session
                       : nullptr,
                   error) ||
          !Check(hipStreamSynchronize(stream_), error)) {
        return false;
      }
      if (item.output.token != nullptr)
        *item.output.token = *mtp_token_host_;
      if (item.output.candidates != nullptr)
        *item.output.candidates = *mtp_candidates_host_;
    }
    return true;
  }
  if (!AllocateBatch(error)) {
    return false;
  }
  if (batch_candidates_host_ == nullptr) {
    if (!Check(host_allocations_.Allocate(
                   &batch_candidates_host_,
                   kBatchSessions * sizeof(MtpCandidateLogits)),
               error))
      return false;
    for (std::uint32_t i = 0; i < kBatchSessions; ++i)
      std::construct_at(batch_candidates_host_ + i);
  }
  const auto n = static_cast<std::uint32_t>(items.size());
  // Each request keeps the head it chose. A small-head row's logits are the
  // prefix rows then the table rows, kSmall wide. When every row reads the
  // small head they go through one projection over the shared prefix, then
  // one over each request's own table. A mixed batch reads the full head
  // anyway, so all rows go through it once (main's cost) and each small-head
  // row gathers its table rows from its own full logits.
  const auto& prefix_head = model_->draft_output();
  // Both are draft reads: the full proposals and the table rows gathered out
  // of them come from the same head the single-session path uses.
  const auto& full_head = model_->draft_head();
  const std::size_t vocab = full_head.rows;
  const std::size_t prefix = prefix_head.rows;
  const std::size_t kSmall = prefix + kMtpDraftExtraRows;
  std::array<std::uint32_t, kBatchSessions> slot{};
  std::uint32_t subset_rows = 0;
  for (std::uint32_t i = 0; i < n; ++i)
    subset_rows +=
        UseDraftSubset(*items[i].session, items[i].output.draft_subset);
  // The prefix projection lands in the buffer's tail, then moves to its rows.
  if (subset_rows != 0 &&
      subset_rows * (kSmall + prefix) + (n - subset_rows) * vocab >
          kBatchSessions * vocab)
    subset_rows = 0;
  const bool mixed = subset_rows != 0 && subset_rows != n;
  for (std::uint32_t i = 0, a = 0, b = subset_rows; i < n; ++i)
    slot[i] = subset_rows != 0 && UseDraftSubset(*items[i].session,
                                                 items[i].output.draft_subset)
                  ? a++
                  : b++;
  const auto rows_of = [&](std::uint32_t i) {
    return static_cast<std::uint32_t>(slot[i] < subset_rows ? kSmall : vocab);
  };
  const auto logits_of = [&](std::uint32_t i) {
    if (mixed)
      return batch_logits_ + slot[i] * vocab;
    return slot[i] < subset_rows ? batch_logits_ + slot[i] * kSmall
                                 : batch_logits_ + subset_rows * kSmall +
                                       (slot[i] - subset_rows) * vocab;
  };
  const Scratch base = s_;
  const auto body = [&]() {
    if (!AnyActive(items))
      return true;
    for (std::uint32_t i = 0; i < n; ++i) {
      RmsNormRows(items[i].session->mtp_.h, head.norm.f32(),
                  base.xn + std::size_t{slot[i]} * config().HcDim(), 1,
                  config().HcDim(), config().hc_count, config().rms_eps,
                  stream_);
    }
    UseScratch(base);
    if (!HcMixBatch(head, nullptr, true, base.mixed, nullptr, n, error))
      return false;
    if (!AnyActive(items))
      return true;
    static_assert(kMtpDraftExtraRows <= 1024, "GatherDraftLogits is one block");
    if (mixed) {
      if (!DenseBatch(full_head, base.mixed, batch_logits_, n, error))
        return false;
      for (std::uint32_t i = 0; i < n; ++i) {
        if (slot[i] < subset_rows)
          GatherDraftLogits(logits_of(i), items[i].session->mtp_.draft_ids,
                            static_cast<std::uint32_t>(prefix),
                            kMtpDraftExtraRows, stream_);
      }
    } else if (subset_rows != 0) {
      float* staged = batch_logits_ + kBatchSessions * vocab -
                      std::size_t{subset_rows} * prefix;
      if (!DenseBatch(prefix_head, base.mixed, staged, subset_rows, error) ||
          !Check(
              hipMemcpy2DAsync(batch_logits_, kSmall * sizeof(float), staged,
                               prefix * sizeof(float), prefix * sizeof(float),
                               subset_rows, hipMemcpyDeviceToDevice, stream_),
              error))
        return false;
      for (std::uint32_t i = 0; i < n; ++i) {
        if (slot[i] >= subset_rows)
          continue;
        const Session& session = *items[i].session;
        if (!Dense(DraftTable(session),
                   base.mixed + std::size_t{slot[i]} * full_head.cols,
                   logits_of(i) + prefix, 1, error))
          return false;
        MaskDraftLogits(logits_of(i) + prefix, session.mtp_.draft_ids,
                        kMtpDraftExtraRows, stream_);
      }
    }
    if (subset_rows == 0 &&
        !DenseBatch(full_head, base.mixed, batch_logits_, n, error))
      return false;
    for (std::uint32_t i = 0; i < n; ++i) {
      if (!items[i].session->CheckCancellation(nullptr))
        continue;
      const auto rows = rows_of(i);
      const std::int32_t* table =
          slot[i] < subset_rows ? items[i].session->mtp_.draft_ids : nullptr;
      if (items[i].output.candidates == nullptr) {
        Argmax(logits_of(i), s_.mtp_argmax, s_.mtp_token, 1, rows, stream_);
        if (table != nullptr)
          RemapDraftIds(reinterpret_cast<std::uint32_t*>(s_.mtp_token), 1,
                        static_cast<std::uint32_t>(prefix), table, stream_);
        if (!Check(hipMemcpyAsync(batch_candidates_host_[i].ids.data(),
                                  s_.mtp_token, sizeof(std::int32_t),
                                  hipMemcpyDeviceToHost, stream_),
                   error))
          return false;
        continue;
      }
      // DecodeBatchImpl requests both outputs only for gated greedy rows.
      // Sampled rows need the full candidate distribution even in a mixed
      // cohort. The one-row fallback above keeps its original token path.
      const bool gate10 = BatchOn(BatchSwitch::kGate, config().hidden_size);
      const bool gate_only = gate10 && items[i].output.token != nullptr;
      const auto count = std::min<std::size_t>(
          rows, gate_only ? kMtpGateCandidates : kMtpCandidates);
      if (gate_only) {
        static const bool logged = [] {
          std::fprintf(stderr, "SUPERROC_FN_GATE10 1 (batched greedy head)\n");
          return true;
        }();
        (void)logged;
        MtpTopGateCandidates(logits_of(i), s_.mtp_ids, s_.mtp_scratch_ids,
                             s_.mtp_scores, rows, stream_);
      } else {
        MtpTopCandidates(logits_of(i), s_.mtp_ids, s_.mtp_scratch_ids,
                         s_.mtp_scores, rows, stream_);
      }
      if (table != nullptr)
        RemapDraftIds(s_.mtp_ids, static_cast<std::uint32_t>(count),
                      static_cast<std::uint32_t>(prefix), table, stream_);
      if (!Check(hipMemcpyAsync(batch_candidates_host_ + i, s_.mtp_ids,
                                offsetof(MtpCandidateLogits, logits) +
                                    count * sizeof(float),
                                hipMemcpyDeviceToHost, stream_),
                 error)) {
        return false;
      }
      batch_candidates_host_[i].size = count;
    }
    return true;
  };
  bool ok = false;
  try {
    ok = body();
  } catch (...) {
    (void)hipStreamSynchronize(stream_);
    UseScratch(base);
    throw;
  }
  const auto status = hipStreamSynchronize(stream_);
  UseScratch(base);
  if (!ok || !Check(status, error))
    return false;
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (items[i].session->Cancelled())
      continue;
    if (items[i].output.token != nullptr)
      *items[i].output.token = batch_candidates_host_[i].ids[0];
    if (items[i].output.candidates != nullptr) {
      auto& result = batch_candidates_host_[i];
      // The packed score offset is always 64 IDs. Discard workspace and
      // prior-call data beyond the valid prefix before returning this row.
      if (result.size < kMtpCandidates) {
        std::fill(result.ids.begin() + result.size, result.ids.end(), 0);
        std::fill(result.logits.begin() + result.size, result.logits.end(),
                  0.f);
      }
      *items[i].output.candidates = result;
    }
  }
  return true;
}

bool Executor::QuantizeBatch(const float* x, std::uint32_t rows,
                             std::uint32_t cols, std::string* error) const {
  // Quantize once for all independent rows. The prefill staging allocation
  // is idle during batch decoding; borrow it without adding another buffer.
  const auto padded = (rows + kDecodeRows - 1) / kDecodeRows * kDecodeRows;
  const auto bytes = qfn_mmq_q8_1_bytes(padded, cols);
  if (bytes > Q8TiledBytes(options_.max_batch, model_->max_q8_cols()))
    return Fail(error, "batched projection exceeds activation scratch");
  void* quantized = s_.x_q8t;
  q8t_src_ = nullptr;
  if (padded != rows &&
      !Check(
          hipMemsetAsync(static_cast<std::uint8_t*>(quantized) +
                             qfn_mmq_q8_1_bytes(rows, cols),
                         0, qfn_mmq_q8_1_bytes(padded - rows, cols), stream_),
          error))
    return false;
  return qfn_mmq_quantize_q8_1(x, quantized, rows, cols, stream_) == 0 ||
         Fail(error, "batched activation quantization failed");
}

bool Executor::DenseOnce(const DeviceTensor& w, const DeviceTensor* gate,
                         const float* x, float* out, std::uint32_t rows,
                         bool* done, std::string* error) const {
  *done = false;
  if (!BatchOnce(config()) || rows <= kDecodeRows || rows > kOnceRows ||
      !w.data || w.experts != 1 || w.row_group != 1)
    return true;
  const bool fp4 = !gate && IsFp4(w);
  const bool q8 = w.type == core::GgmlType::kQ8_0 &&
                  // These shapes have matrix kernels of their own.
                  !(w.cols == 2560 && w.rows >= 1024) &&
                  !(w.cols == 320 && w.rows == 10240) &&
                  !(w.cols == 10240 && w.rows == 320);
  const bool head = !gate && w.type == core::GgmlType::kQ6_K &&
                    w.rows == 248320 && (w.cols == 2048 || w.cols == 2560);
  if (gate && (gate->type != w.type || !gate->data || gate->rows != w.rows ||
               gate->cols != w.cols))
    return true;
  if (!fp4 && !q8 && !head)
    return true;
  if (fp4) {
    const std::int8_t* xq = nullptr;
    const float* xd = nullptr;
    if (!QuantizeOnce(x, rows, w.cols, &xq, &xd, error))
      return false;
    if (superroc_fp4_gemv_q8_tiles(static_cast<int>(w.type), w.data, xq, xd,
                                   out, w.cols, w.rows, rows, stream_) != 0)
      return Fail(error, "read-once FP4 projection failed");
  } else {
    if (!QuantizeRows(x, rows, w.cols, error))
      return false;
    if (qfn_mmq_dense_tiles_preq(static_cast<int>(w.type), w.data,
                                 gate ? gate->data : nullptr, s_.x_q8t, out,
                                 w.rows, rows, w.cols, stream_) != 0)
      return Fail(error, "read-once projection failed");
  }
  *done = true;
  return true;
}

bool Executor::QuantizeRows(const float* x, std::uint32_t rows,
                            std::uint32_t cols, std::string* error) const {
  if (qfn_mmq_q8_1_bytes(rows, cols) >
      Q8TiledBytes(options_.max_batch, model_->max_q8_cols()))
    return Fail(error, "batched projection exceeds activation scratch");
  q8t_src_ = nullptr;
  return qfn_mmq_quantize_q8_1(x, s_.x_q8t, rows, cols, stream_) == 0 ||
         Fail(error, "batched activation quantization failed");
}

bool Executor::QuantizeOnce(const float* x, std::uint32_t rows,
                            std::uint32_t cols, const std::int8_t** xq,
                            const float** xd, std::string* error) const {
  if (std::size_t{rows} * (cols + cols / 8) >
      Q8TiledBytes(options_.max_batch, model_->max_q8_cols()))
    return Fail(error, "batched projection exceeds activation scratch");
  q8t_src_ = nullptr;
  return superroc_fp4_quant_tiles(x, rows, cols, s_.x_q8t, stream_, xq, xd) ==
             0 ||
         Fail(error, "batched FP4 activation quantization failed");
}

bool Executor::DenseBatch(const DeviceTensor& w, const float* x, float* out,
                          std::uint32_t rows, std::string* error) const {
  if (rows <= kDecodeRows)
    return Dense(w, x, out, rows, error);
  bool done = false;
  if (!DenseOnce(w, nullptr, x, out, rows, &done, error) || done)
    return done;
  // Pair two 8-row waves on the same vocabulary row. QuantizeBatch
  // reserves and clears partial rows up to the next eight-token boundary.
  static const bool head129 = [] {
    const char* v = std::getenv("SUPERROC_Q4_HEAD129");
    const char* h = std::getenv("SUPERROC_Q4_HEAD68");
    return v && *v == '1' && !v[1] && h && *h == '3' && !h[1];
  }();
  if (head129 && rows >= 12 && rows <= 16 && w.type == core::GgmlType::kQ6_K &&
      w.rows == 248320 && w.cols == 2048 && &w == &model_->output()) {
    if (!QuantizeBatch(x, rows, w.cols, error))
      return false;
    return qfn_mmq_q6_K_dense_vec_preq(w.data, s_.x_q8t, out, w.rows, rows,
                                       w.cols, stream_) == 0 ||
           Fail(error, "paired Q6_K vocabulary projection failed");
  }
  // A Q6_K head kept on device (see device_model.cpp) and
  // the ROCmFP4 projections (types 100/101) have no GEMM here -- the
  // fallback below hands their bytes to EmbeddingType/SmallGemm, which
  // rejects both. (The Q6_K head is the lfx1a regression; the FP4 ones were
  // already broken for rows > 8 on main, which is why check 1 --
  // "rows = 9..64 completes" -- cannot pass without this too.) Run them in
  // <= 8-row pieces through Dense, the way the Q8_0 branch below chunks:
  // each piece takes the same GEMV the single-session decode path uses, so
  // batching cannot change a row's logits. Other types keep the SmallGemm
  // fallback.
  // Qwen4 Q4_K_M's dense Q4_K/Q5_K projections take the same pieces (the
  // MTP block's eh_proj halves run here at draft rows x streams).
  if (w.type == core::GgmlType::kQ6_K || w.type == core::GgmlType::kQ4_K ||
      w.type == core::GgmlType::kQ5_K ||
      w.type == core::GgmlType::kQ4_0_ROCMFP4 ||
      w.type == core::GgmlType::kQ4_0_ROCMFP4_FAST) {
    for (std::uint32_t r = 0; r < rows; r += kDecodeRows) {
      const auto n = std::min(kDecodeRows, rows - r);
      if (!Dense(w, x + static_cast<std::size_t>(r) * w.cols,
                 out + static_cast<std::size_t>(r) * w.rows, n, error))
        return false;
    }
    return true;
  }
  if (w.type != core::GgmlType::kQ8_0) {
    // F32/F16/BF16 projections (Qwen4's beta|alpha) take the same <= 8-row
    // pieces: past eight rows SmallGemm switches to its grouped kernel, whose
    // accumulation order differs from the whole-pass kernel a single
    // session's verify chain runs, so a row's values would depend on how
    // many rows the other sessions add.
    for (std::uint32_t r = 0; r < rows; r += kDecodeRows) {
      const auto n = std::min(kDecodeRows, rows - r);
      if (!Dense(w, x + static_cast<std::size_t>(r) * w.cols,
                 out + static_cast<std::size_t>(r) * w.rows, n, error))
        return false;
    }
    return true;
  }
  if (!QuantizeBatch(x, rows, w.cols, error))
    return false;
  const auto project = [&](std::uint32_t first, std::uint32_t count) {
    const auto* input = static_cast<const std::uint8_t*>(s_.x_q8t) +
                        qfn_mmq_q8_1_bytes(first, w.cols);
    return qfn_mmq_q8_0_dense_vec_preq(
               w.data, nullptr, input,
               out + static_cast<std::size_t>(first) * w.rows, w.rows, count,
               w.cols, stream_) == 0 ||
           Fail(error, "batched Q8 projection failed");
  };
  // Long Qwen4 prompt catch-up. Quantize once, then project the same Q8
  // blocks in a 2-D grid. Keep all incomplete groups on the stock path.
  static const bool group_2048 = [] {
    const auto* v = std::getenv("SUPERROC_Q4_CATCHUP_GRID");
    return v && v[0] == '1' && !v[1];
  }();
  if (group_2048 && rows >= 128 && w.cols == 2048 && w.rows >= 1024) {
    const auto full = rows / 32 * 32;
    static const bool first = [=] {
      std::fprintf(stderr, "Q4_CATCHUP_GRID k=2048 m=%u rows=%u full=%u\n",
                   static_cast<unsigned>(w.rows), static_cast<unsigned>(rows),
                   static_cast<unsigned>(full));
      return true;
    }();
    (void)first;
    if (!project(0, full))
      return false;
    for (auto r = full; r < rows; r += kDecodeRows)
      if (!project(r, std::min(kDecodeRows, rows - r)))
        return false;
    return true;
  }
  if (w.rows == 320 && w.cols == 10240) {
    const auto full = rows / kDecodeRows * kDecodeRows;
    return project(0, full) && (full == rows || project(full, rows - full));
  }
  // Three matrix tiles help 33–48 rows; four tiles cost more than two
  // 32-row launches. Small outputs with long K sweeps stay at eight.
  const auto chunk =
      ((w.cols == 2560 && w.rows >= 1024) || (w.cols == 320 && w.rows == 10240))
          ? (w.cols == 2560 && w.rows >= 8192 && rows > 32 && rows <= 48 ? 48U
                                                                         : 32U)
          : kDecodeRows;
  if (chunk == 32 && rows >= 64) {
    const auto full = rows / 32 * 32;
    return project(0, full) && (full == rows || project(full, rows - full));
  }
  for (std::uint32_t r = 0; r < rows; r += chunk) {
    if (!project(r, std::min(chunk, rows - r)))
      return false;
  }
  return true;
}

bool Executor::GatedDenseBatch(const DeviceTensor& up, const DeviceTensor& gate,
                               const float* x, float* out, std::uint32_t rows,
                               std::string* error) const {
  bool done = false;
  if (!DenseOnce(up, &gate, x, out, rows, &done, error) || done)
    return done;
  const Scratch base = s_;
  const bool q8 = up.type == core::GgmlType::kQ8_0 &&
                  gate.type == core::GgmlType::kQ8_0 && up.rows == gate.rows &&
                  up.cols == gate.cols;
  if (q8 && !QuantizeBatch(x, rows, up.cols, error))
    return false;
  for (std::uint32_t r = 0; r < rows; r += kDecodeRows) {
    const auto n = std::min(kDecodeRows, rows - r);
    if (q8) {
      const auto* input = static_cast<const std::uint8_t*>(base.x_q8t) +
                          qfn_mmq_q8_1_bytes(r, up.cols);
      if (qfn_mmq_q8_0_dense_vec_preq(up.data, gate.data, input,
                                      out + std::size_t{r} * up.rows, up.rows,
                                      n, up.cols, stream_) != 0)
        return Fail(error, "batched gated Q8 projection failed");
    } else {
      UseScratch(RowScratch(base, r));
      const bool ok =
          GatedDense(up, gate, x + std::size_t{r} * up.cols,
                     out + std::size_t{r} * up.rows, n, nullptr, error);
      UseScratch(base);
      if (!ok)
        return false;
    }
  }
  return true;
}

bool Executor::PlansExperts(const DeviceLayer& l) const {
  // A pass of up to eight rows must use the same read-once, split-down kernels.
  const auto flag = [](const char* key, char value) {
    const char* v = std::getenv(key);
    return v && v[0] == value && !v[1];
  };
  static const bool split_down = flag("SUPERROC_Q4_WIDE65", '3') &&
                                 flag("SUPERROC_Q4_VERIFY83", '2') &&
                                 !std::getenv("SUPERROC_MOE_ONCE_MIN_ROWS") &&
                                 (!std::getenv("SUPERROC_MOE_READ_ONCE") ||
                                  flag("SUPERROC_MOE_READ_ONCE", '1'));
  const auto fast128 = [](const DeviceTensor& w, unsigned m, unsigned k) {
    return w.type == core::GgmlType::kQ4_0_ROCMFP4_FAST && w.data &&
           w.rows == m && w.cols == k && w.row_group == 2 && w.experts == 256;
  };
  const auto& c = config();
  return split_down && c.num_layers == 40 && c.hidden_size == 2048 &&
         c.expert_ff == 512 && c.num_experts == 256 &&
         c.num_experts_used == 8 && c.num_experts_file >= 8 &&
         fast128(l.ffn_gate_exps, 512, 2048) &&
         fast128(l.ffn_up_exps, 512, 2048) &&
         fast128(l.ffn_down_exps, 2048, 512);
}

bool Executor::BatchReadsExpertsOnce() const {
  return BatchStepOnce(BatchSwitch::kExperts, config().hidden_size) &&
         !model_->layers().empty() && PlansExperts(model_->layers().front());
}

bool Executor::MoeBatch(const DeviceLayer& l, const float* x, float* out,
                        std::uint32_t rows, std::string* error) const {
  // CombineBatch, not Combine, consumes this route's block output, so
  // MoeExperts must not leave its epilogue for a combine here.
  struct NoMoeFuse {
    const Executor* self;
    bool previous;
    explicit NoMoeFuse(const Executor* e)
        : self(e), previous(e->moe_fuse_allowed_) {
      e->moe_fuse_allowed_ = false;
    }
    ~NoMoeFuse() { self->moe_fuse_allowed_ = previous; }
  } no_moe_fuse(this);
  const auto& c = config();
  // The wide route and RowScratch stride by the trunk's routed count.
  if (ActiveExperts() != c.num_experts_used)
    return Fail(error, "batched MoE needs the trunk's routed expert count");
  if (rows <= kDecodeRows)
    return Moe(l, x, out, rows, error);
  const Scratch base = s_;
  // The router and the shared expert's gate and up read the same rows.
  const auto q8 = [](const DeviceTensor& w) {
    return w.type == core::GgmlType::kQ8_0 && w.data && w.experts == 1 &&
           w.row_group == 1;
  };
  const bool shared_once =
      BatchOnce(config()) && rows <= kOnceRows && c.hidden_size == 2048 &&
      q8(l.router) && q8(l.shexp_up) && q8(l.shexp_gate) &&
      l.router.cols == c.hidden_size && l.shexp_up.cols == c.hidden_size &&
      l.shexp_gate.cols == c.hidden_size &&
      l.shexp_gate.rows == l.shexp_up.rows;
  if (shared_once) {
    if (!QuantizeRows(x, rows, c.hidden_size, error))
      return false;
    const int type = static_cast<int>(l.router.type);
    if (qfn_mmq_dense_tiles_preq(type, l.router.data, nullptr, base.x_q8t,
                                 base.router, l.router.rows, rows,
                                 c.hidden_size, stream_) != 0 ||
        qfn_mmq_dense_tiles_preq(type, l.shexp_up.data, l.shexp_gate.data,
                                 base.x_q8t, base.shexp_up, l.shexp_up.rows,
                                 rows, c.hidden_size, stream_) != 0)
      return Fail(error, "read-once router and shared expert failed");
  } else if (!DenseBatch(l.router, x, base.router, rows, error)) {
    return false;
  }
  RouterTopK(base.router, c.num_experts + 1, base.ids, base.weights, rows,
             c.num_experts, c.num_experts_used, c.num_experts_file, stream_);
  if ((!shared_once && !GatedDenseBatch(l.shexp_up, l.shexp_gate, x,
                                        base.shexp_up, rows, error)) ||
      !DenseBatch(l.shexp_down, base.shexp_up, base.shexp_out, rows, error))
    return false;
  // Share one expert plan without widening a session's recurrent state.
  const bool requested = BatchOn(BatchSwitch::kExperts, c.hidden_size);
  static const bool deep129 = [] {
    const char* v = std::getenv("SUPERROC_MTP_DEEP129");
    return v && *v == '1' && !v[1];
  }();
  const bool once =
      BatchStepOnce(BatchSwitch::kExperts, c.hidden_size) && rows <= kOnceRows;
  if ((once || (requested && rows >= 12 && rows <= (deep129 ? 24u : 16u))) &&
      rows <= options_.max_batch && &l != &model_->mtp() && PlansExperts(l)) {
    // Only the opt-in trunk upload can populate all three views.
    // Wider speculative plans and every partial layout stay on expert128.
    const bool panel129 = rows <= 16 && l.gate129 && l.up129 && l.down129;
    const auto verify = panel129 ? superroc_fp4_q4_batch_panel129
                                 : superroc_fp4_q4_batch_expert128;
    // One plan covers 32 rows. Longer passes take equal parts.
    const auto parts = (rows + kOnceExpertRows - 1) / kOnceExpertRows;
    for (std::uint32_t part = 0, first = 0; part < parts; ++part) {
      const auto count = (rows - first + parts - part - 1) / (parts - part);
      const auto at = std::size_t{first};
      if (verify(panel129 ? l.gate129 : l.ffn_gate_exps.data,
                 panel129 ? l.up129 : l.ffn_up_exps.data,
                 panel129 ? l.down129 : l.ffn_down_exps.data,
                 x + at * c.hidden_size, base.ids + at * c.num_experts_used,
                 base.weights + at * c.num_experts_used, count, base.gate_e,
                 base.up_e, base.down_e, stream_) != 0)
        return Fail(error, "Q4 batched expert verification failed");
      MoeEpilogue(base.gate_e, base.up_e, base.shexp_out + at * c.hidden_size,
                  base.router + at * (c.num_experts + 1) + c.num_experts,
                  c.num_experts + 1, out + at * c.hidden_size, count, 1,
                  c.hidden_size, stream_);
      first += count;
    }
    fp4_x_ready_ = nullptr;
    if (panel129) {
      static const int trace =
          std::fprintf(stderr, "SUPERROC_Q4_PANEL129 active rows=%u\n", rows);
      (void)trace;
    }
    static const int once = std::fprintf(
        stderr, "SUPERROC_Q4_BATCH_EXPERT128 active rows=%u\n", rows);
    (void)once;
    return true;
  }
  if (l.ffn_gate_exps.type == core::GgmlType::kQ4_K &&
      l.ffn_up_exps.type == core::GgmlType::kQ4_K) {
    // Share expert weights across request boundaries while retaining the
    // scalar Q8 activation quantization and dot-product reduction.
    if (qfn_mmq_moe_gated_vec(static_cast<int>(l.ffn_gate_exps.type),
                              l.ffn_gate_exps.data, l.ffn_up_exps.data, x,
                              base.ids, base.gate_e, c.expert_ff, c.hidden_size,
                              rows, c.num_experts, c.num_experts_used,
                              stream_) != 0 ||
        qfn_mmq_moe_vec(
            static_cast<int>(l.ffn_down_exps.type), l.ffn_down_exps.data,
            base.gate_e, base.ids, base.down_e, c.hidden_size, c.expert_ff,
            rows * c.num_experts_used, c.num_experts, 1, stream_) != 0)
      return Fail(error, "batched routed vector projection failed");
    MoeEpilogue(base.down_e, base.weights, base.shexp_out,
                base.router + c.num_experts, c.num_experts + 1, out, rows,
                c.num_experts_used, c.hidden_size, stream_);
    return true;
  }
  for (std::uint32_t r = 0; r < rows; r += kDecodeRows) {
    UseScratch(RowScratch(base, r));
    const bool ok = MoeExperts(l, x + std::size_t{r} * c.hidden_size,
                               out + std::size_t{r} * c.hidden_size,
                               std::min(kDecodeRows, rows - r), error);
    UseScratch(base);
    if (!ok)
      return false;
  }
  return true;
}

bool Executor::ForwardBatch(std::span<const BatchItem> items,
                            std::string* error) const {
  selected_logits_ = nullptr;
  batch_rows_ = 0;
  batch_verify_lengths_.fill(0);
  selected_dflash_ = nullptr;
  batch_dflash_valid_ = false;
  dflash_rows_ = 0;
  DropReadyQ8();
  const Config& c = config();
  if (items.empty() || items.size() > kBatchSessions) {
    return Fail(error, "decode batch must contain 1..8 sessions");
  }
  std::array<std::uint32_t, kBatchSessions> offsets{};
  std::array<bool, kBatchSessions> sparse{};
  std::array<std::uint32_t, kBatchSessions> complete{};
  std::uint32_t rows = 0;
  std::uint32_t max_tokens = 0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    if (item.session == nullptr || item.session->owner_ != this ||
        item.tokens.empty() || item.tokens.size() > kDecodeRows ||
        item.tokens.size() > options_.max_logit_rows ||
        (item.speculative && item.tokens.size() > options_.max_speculative) ||
        item.session->position_ + item.tokens.size() >
            item.session->max_context_) {
      return Fail(error, "invalid session or chain in decode batch");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (items[j].session == item.session) {
        return Fail(error, "decode batch contains a duplicate session");
      }
    }
    for (const auto token : item.tokens) {
      if (token < 0 || static_cast<std::uint32_t>(token) >= c.vocab_size) {
        return Fail(error, "token out of range");
      }
    }
    offsets[i] = rows;
    rows += static_cast<std::uint32_t>(item.tokens.size());
    max_tokens =
        std::max(max_tokens, static_cast<std::uint32_t>(item.tokens.size()));
    const auto end = item.session->position_ + item.tokens.size();
    sparse[i] = c.compress_ratio > 0 && end > c.indexer_top_k;
    complete[i] = c.compress_ratio > 0 ? end / c.compress_ratio : 0;
  }
  if (rows > options_.max_batch) {
    return Fail(error, "decode batch exceeds executor capacity");
  }
  if (!AnyActive(items))
    return true;
  const bool batch_verify = BatchOn(BatchSwitch::kVerify, c.hidden_size);
  constexpr std::uint32_t max_verify = kBatchSessions * kDecodeRows;
  static_assert(max_verify <= kArgmaxParts && max_verify <= kMtpCandidates);
  static_assert(max_verify <=
                std::tuple_size_v<decltype(batch_verify_lengths_)>);
  const auto* first = items.front().sampler;
  // Heterogeneous settings keep the per-session verifier. A homogeneous
  // batch shares kernel parameters, never the token history.
  const bool precompute =
      batch_verify && first && s_.mtp_ids && items.size() > 1 &&
      std::all_of(items.begin(), items.end(),
                  [&](const auto& item) {
                    if (!item.sampler || item.sampler->logprobs_enabled())
                      return false;
                    const auto& a = first->config();
                    const auto& b = item.sampler->config();
                    return !b.shapes_rows() && !b.reasoning_budget &&
                           !item.sampler->LoopGuardCanForce() &&
                           b.temperature == 0.F &&
                           b.repeat_penalty == a.repeat_penalty &&
                           b.presence_penalty == a.presence_penalty &&
                           b.frequency_penalty == a.frequency_penalty;
                  }) &&
      std::any_of(items.begin(), items.end(), [](const auto& item) {
        return item.speculative && item.tokens.size() > 1;
      });
  if (precompute && !batch_verify_host_) {
    if (!Check(host_allocations_.Allocate(&batch_verify_host_,
                                          max_verify * sizeof(ArgmaxCandidate)),
               error))
      return false;
    for (unsigned i = 0; i < max_verify; ++i)
      std::construct_at(batch_verify_host_ + i);
  }
  bool predictions_queued = false;
  batch_verify_penalized_ = precompute && first->config().penalties_enabled();
  std::vector<sampling::TokenPenalty> penalties;
  std::array<std::uint32_t, max_verify + 1> starts{};
  if (batch_verify_penalized_) {
    // FinishDecode accepts the anchor before checking row zero. Mirror that
    // order on private copies, adding one tentative draft per later row.
    std::uint32_t at = 0;
    for (const auto& item : items) {
      auto state = item.sampler->WithoutConstraint();
      for (auto token : item.tokens) {
        state.Accept(static_cast<sampling::TokenId>(token));
        const auto counts = state.penalties();
        if (counts.size() > UINT32_MAX - penalties.size())
          return Fail(error, "batched penalty history overflow");
        penalties.insert(penalties.end(), counts.begin(), counts.end());
        starts[++at] = static_cast<std::uint32_t>(penalties.size());
      }
    }
    if (penalties.size() > verification_penalty_capacity_) {
      const auto capacity =
          std::max(penalties.size(), 2 * verification_penalty_capacity_);
      sampling::TokenPenalty* allocated = nullptr;
      if (!Check(hip::AllocateDevice(&allocated, capacity * sizeof(*allocated)),
                 error))
        return false;
      (void)hipFree(verification_penalties_);
      verification_penalties_ = allocated;
      verification_penalty_capacity_ = capacity;
    }
  }
  // Decide once from the submitted chains, independent of the previous
  // single-session forward or a different session's reset/desync.
  const bool capture =
      std::any_of(items.begin(), items.end(),
                  [](const auto& item) { return item.capture_dflash; });
  if (capture && !dflash_features_)
    return Fail(error, "DFlash capture has no target taps");
  if (capture && !batch_dflash_) {
    constexpr auto max_rows = kBatchSessions * kDecodeRows;
    static_assert(max_rows <=
                  std::tuple_size_v<decltype(batch_dflash_lengths_)>);
    // SetDFlashLayers already checked the product up to options_.max_batch.
    const auto bytes = std::size_t{std::min(max_rows, options_.max_batch)} *
                       dflash_taps_ * c.hidden_size * sizeof(float);
    if (!Check(hip::AllocateDevice(&batch_dflash_, bytes), error))
      return false;
  }
  for (const auto& item : items) {
    if (!UpdateDepthGate(*item.session, error))
      return false;
  }
  for (const auto& item : items) {
    auto& session = *item.session;
    if (!session.Cancelled() && session.continuation_hooks_) {
      const auto end =
          session.position_ + static_cast<std::uint32_t>(item.tokens.size());
      session.continuation_hooks_->BeforeWrite(
          false, session.position_, end, session.blocks_,
          end > c.indexer_top_k ? end / c.compress_ratio : session.blocks_);
    }
  }
  for (const auto& item : items) {
    if (!item.session->Cancelled())
      item.session->PreserveSnapshots(item.session->position_,
                                      item.session->mtp_.position);
    if (item.speculative &&
        !EnsureRollback(*item.session, item.tokens.size() - 1, error))
      return false;
  }
  if (!AllocateBatch(error)) {
    return false;
  }
  if (batch_controls_ == nullptr &&
      !Check(host_allocations_.Allocate(
                 &batch_controls_, kBatchSessions * sizeof(Session::Control)),
             error)) {
    return false;
  }
  // With row logs each request has a launch of its own.
  const bool batch_gdn = items.size() > 1 && c.ssm_head_dim == 128 &&
                         c.ssm_conv_kernel == 4 && !KeepsRowLog();
  if (batch_gdn) {
    const std::size_t bytes =
        std::size_t{c.num_layers} * kBatchSessions * sizeof(GdnBatchItem);
    if ((batch_gdn_host_ == nullptr &&
         !Check(host_allocations_.Allocate(&batch_gdn_host_, bytes,
                                           hipHostMallocMapped),
                error)) ||
        (batch_gdn_ == nullptr &&
         !Check(hipHostGetDevicePointer(reinterpret_cast<void**>(&batch_gdn_),
                                        batch_gdn_host_, 0),
                error)))
      return false;
  }
  if (ple_pending_ && !WaitPle(error)) {
    return false;
  }
  FinishPrefetch();
  ngram_owners_.clear();
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    auto& session = *item.session;
    ++session.mutation_epoch_;
    session.spec_base_ = session.position_;
    session.spec_tokens_ = item.speculative ? item.tokens.size() : 0;
    batch_controls_[i] = {session.position_,     session.blocks_,
                          session.mtp_.position, -1,
                          session.mtp_.blocks,   {}};
    if (!BeginRecurrence(session,
                         static_cast<std::uint32_t>(item.tokens.size()),
                         &batch_controls_[i].recurrent, error))
      return false;
    std::copy(item.tokens.begin(), item.tokens.end(),
              tokens_host_ + offsets[i]);
    if (c.ple_layer >= 0) {
      ngram_owners_.push_back(
          {item.tokens.size() * c.ple_heads, &session.ngram_counters_});
      for (std::size_t t = 0; t < item.tokens.size(); ++t) {
        HashNgramRows(
            c, session.ngram_, item.tokens.subspan(t, 1),
            std::span(host_rows_)
                .subspan((offsets[i] + t) * c.ple_heads, c.ple_heads));
        if (item.speculative && t + 1 < item.tokens.size()) {
          session.ngram_snapshots_[t] = session.ngram_;
        }
      }
    }
  }
  if (c.ple_layer >= 0) {
    if (ngram_ != nullptr) {
      FinishWarm();
    }
    if (ngram_ == nullptr ||
        !ngram_->StartRead(std::span(host_rows_).first(rows * c.ple_heads),
                           std::span(host_emb_, static_cast<std::size_t>(rows) *
                                                    c.PleEmbeddingDim()),
                           ngram_owners_)) {
      return Fail(error, "batched n-gram read could not start");
    }
    ple_pending_ = true;
  }

  // One descriptor table for the pass. Requests keep their positions and
  // selection state for all layers; only the caches differ.
  bool batch_attention = BatchAttention(config()) && items.size() > 1 &&
                         rows <= kOnceRows && BatchAttentionGeometry(c) &&
                         AllocateBatchAttention();
  BatchAttentionShape attention_shape;
  for (std::uint32_t il = 0; il < c.num_layers && batch_attention; ++il) {
    const auto& l = model_->layers()[il];
    if (l.linear)
      continue;
    std::array<BatchAttentionRequest, kBatchSessions> requests;
    for (std::size_t i = 0; i < items.size(); ++i) {
      const auto& session = *items[i].session;
      requests[i] = {&session.attention_[il],
                     session.max_context_,
                     offsets[i],
                     static_cast<std::uint32_t>(items[i].tokens.size()),
                     session.position_,
                     session.blocks_,
                     sparse[i] && complete[i] > session.blocks_
                         ? complete[i] - session.blocks_
                         : 0,
                     sparse[i]};
    }
    batch_attention =
        PlanBatchAttention(il, std::span(requests).first(items.size()),
                           &attention_shape) &&
        (l.attn_qkv.empty() ||
         l.attn_qkv.rows == 2 * (c.AttentionQDim() + c.AttentionKvDim()));
  }

  const Scratch base = s_;
  // Every exit restores the ordinary single-session scratch view. Enqueued
  // work is drained before a caller can reuse its pinned staging buffers.
  const auto body = [&]() -> bool {
    if (!AnyActive(items))
      return true;
    for (std::size_t i = 0; i < items.size(); ++i) {
      if (!Check(hipMemcpyAsync(items[i].session->control_, batch_controls_ + i,
                                sizeof(Session::Control), hipMemcpyHostToDevice,
                                stream_),
                 error)) {
        return false;
      }
    }
    if (!Check(hipMemcpyAsync(base.tokens, tokens_host_,
                              rows * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream_),
               error)) {
      return false;
    }
    if (batch_attention && !UploadBatchAttention(0, c.num_layers, error))
      return false;
    EmbedTokens(model_->token_embd().data,
                EmbeddingType(model_->token_embd().type), base.tokens, base.res,
                rows, c.hidden_size, c.hc_count, stream_);
    for (std::size_t i = 0; i < items.size(); ++i) {
      items[i].session->vision_input_.Inject(
          base.res + std::size_t{offsets[i]} * c.HcDim(),
          items[i].session->position_, items[i].tokens.size(), c.hidden_size,
          c.hc_count, stream_);
    }
    // The split Qwen4 projections read the same mixed rows. The FP4
    // quantizer owns one pair of buffers per stream, so consume every
    // projection of a tile before the next tile overwrites that pair.
    const bool reuse = BatchOn(BatchSwitch::kReuse, c.hidden_size) &&
                       items.size() > 1 && c.hidden_size == 2048;
    const int gain = BatchLevel(BatchSwitch::kGain, c.hidden_size);
    const int gain129 = gain <= 3 ? gain : 0;
    const bool pair129 = gain129 && reuse && rows >= 9 && rows <= 16 &&
                         rows <= options_.max_batch && c.num_layers == 40 &&
                         c.num_experts == 256;
    const auto match129 = [](const DeviceTensor& w, unsigned m, unsigned k,
                             bool fast) {
      return w.data && w.rows == m && w.cols == k && w.experts == 1 &&
             w.row_group == 1 &&
             w.type == (fast ? core::GgmlType::kQ4_0_ROCMFP4_FAST
                             : core::GgmlType::kQ4_0_ROCMFP4);
    };
    struct Projection {
      const DeviceTensor& weight;
      float* output;
    };
    const auto project_split = [&](const auto& projections) {
      const auto compatible = [&](const Projection& projection) {
        const auto& w = projection.weight;
        return !w.empty() && w.rows && w.cols == c.hidden_size &&
               w.experts == 1 &&
               (w.type == core::GgmlType::kQ4_0_ROCMFP4 ||
                w.type == core::GgmlType::kQ4_0_ROCMFP4_FAST);
      };
      if (!reuse || !std::ranges::all_of(projections, compatible)) {
        for (const auto& [weight, output] : projections)
          if (!DenseBatch(weight, base.mixed, output, rows, error))
            return false;
        return true;
      }
      if (BatchOnce(config()) && rows > kDecodeRows && rows <= kOnceRows &&
          std::ranges::all_of(projections, [](const Projection& projection) {
            return projection.weight.row_group == 1;
          })) {
        const std::int8_t* xq = nullptr;
        const float* xd = nullptr;
        if (!QuantizeOnce(base.mixed, rows, c.hidden_size, &xq, &xd, error))
          return false;
        for (const auto& [weight, output] : projections)
          if (superroc_fp4_gemv_q8_tiles(
                  static_cast<int>(weight.type), weight.data, xq, xd, output,
                  weight.cols, weight.rows, rows, stream_) != 0)
            return Fail(error, "read-once split projection failed");
        return true;
      }
      // Keep DenseBatch's tile order within each projection, including
      // partial tiles. No quantized state escapes this group or session call.
      for (std::uint32_t first = 0; first < rows; first += kDecodeRows) {
        const auto count = std::min(kDecodeRows, rows - first);
        const auto offset = std::size_t{first};
        Q8Input input{};
        if (!QuantizeFp4(base.mixed + offset * c.hidden_size, count,
                         c.hidden_size, &input, error))
          return false;
        for (const auto& [weight, output] : projections)
          if (!Dense(weight, input, output + offset * weight.rows, error))
            return false;
        if (input.fp4_q != nullptr) {
          static const bool logged = [&] {
            std::fprintf(stderr,
                         "SUPERROC_FN_BATCH_REUSE 1 projections=%zu rows=%u\n",
                         projections.size(), count);
            return true;
          }();
          (void)logged;
        }
      }
      return true;
    };
    const auto& layers = model_->layers();
    bool normed = false;
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      if (!AnyActive(items))
        return true;
      const auto& l = layers[il];
      if (c.IsPleLayer(il) && !WaitPle(error))
        return false;
      for (std::size_t i = 0; i < items.size(); ++i) {
        const auto& item = items[i];
        const auto n = static_cast<std::uint32_t>(item.tokens.size());
        UseScratch(RowScratch(base, offsets[i]));
        if (!item.session->Cancelled() && c.IsPleLayer(il) &&
            !Ple(l, *item.session, n, s_.res, item.speculative, error, true)) {
          return false;
        }
      }
      UseScratch(base);
      if (!HcMixBatch(l.hc_attn, base.res, normed, base.mixed, base.inject,
                      rows, error))
        return false;
      // Mirror ForwardBody: tap a completed block at the next attention
      // mixer, after PLE. The packed rows keep their original offsets,
      // including cancelled and speculative rows, until SelectBatchLogits.
      if (capture && il > 0) {
        const auto tap = dflash_slots_[il - 1];
        if (tap < dflash_taps_) {
          auto* out = batch_dflash_ + std::size_t{tap} * c.hidden_size;
          if (dflash_mixed_)
            DFlashMixedRows(base.mixed, out, rows, c.hidden_size, dflash_taps_,
                            stream_);
          else
            DFlashStreamMean(base.res, nullptr, out, rows, c.hidden_size,
                             dflash_taps_, stream_);
        }
      }
      const int dense = BatchLevel(BatchSwitch::kDense, c.hidden_size);
      const int dense129 = dense <= 2 ? dense : 0;
      const auto& ab = l.ssm_alpha_beta;
      const bool once = BatchOnce(c) && rows <= kOnceRows;
      if (dense129 && (once || (reuse && rows <= 24)) && l.linear &&
          l.dense69 && l.ssm_in.empty() && rows > 8 &&
          rows <= options_.max_batch && c.hidden_size == 2048 &&
          c.num_layers == 40 && c.num_experts == 256 &&
          c.num_experts_used == 8 && c.expert_ff == 512 &&
          l.ssm_qkv.row_group == 1 && l.ssm_gate.row_group == 1 &&
          ab.type == core::GgmlType::kF16 && ab.rows == 64 && ab.cols == 2048 &&
          ab.experts == 1 && ab.row_group == 1 && ab.data && base.gdn_out &&
          c.SsmValueDim() == 4096 &&
          (reinterpret_cast<std::uintptr_t>(ab.data) |
           reinterpret_cast<std::uintptr_t>(base.mixed) |
           reinterpret_cast<std::uintptr_t>(base.gdn_out)) %
                  16 ==
              0) {
        // The loader validates the packed QKV and gate geometry. The
        // pending GDN output buffer has 4096 floats per row, 576 needed.
        if (dense129 == 2 && (once || rows <= 16)) {
          if (superroc_fp4_q4_dense129(l.dense69, base.mixed, base.gdn_out,
                                       base.qkv, base.z, ab.data,
                                       base.alpha_beta, rows, stream_) != 0)
            return Fail(error, "batched Qwen4 interleaved input failed");
        } else {
          for (std::uint32_t first = 0; first < rows; first += kDecodeRows) {
            const auto count = std::min(kDecodeRows, rows - first);
            const auto* x = base.mixed + first * 2048;
            Q8Input q{};
            if (!QuantizeFp4(x, count, 2048, &q, error))
              return false;
            if (superroc_fp4_q4_dense69(
                    l.dense69, q.fp4_q, q.fp4_d, base.qkv + first * 8192,
                    base.z + first * 4096, ab.data, x,
                    base.alpha_beta + first * 64, count, stream_) != 0)
              return Fail(error, "batched Qwen4 packed input failed");
          }
        }
        static const int logged = std::fprintf(
            stderr, "SUPERROC_Q4_DENSE129 active mode=%d once=%d rows=%u\n",
            dense129, once, rows);
        (void)logged;
      } else if (l.linear) {
        if ((!l.ssm_in.empty()
                 ? !DenseBatch(l.ssm_in, base.mixed, base.qkvz, rows, error)
                 : !project_split(
                       std::array{Projection{l.ssm_qkv, base.qkv},
                                  Projection{l.ssm_gate, base.z}})) ||
            !DenseBatch(l.ssm_alpha_beta, base.mixed, base.alpha_beta, rows,
                        error)) {
          return false;
        }
      } else if (!l.attn_qkv.empty()) {
        if (!DenseBatch(l.attn_qkv, base.mixed, base.qg, rows, error)) {
          return false;
        }
      } else if (!once && pair129 && (gain129 & 2) &&
                 match129(l.attn_q, 8192, 2048, true) &&
                 match129(l.attn_k, 512, 2048, false) &&
                 match129(l.attn_v, 512, 2048, false)) {
        // block_out is a dedicated hidden-width allocation. It is dead
        // until this layer projects the completed attention output.
        if (superroc_fp4_q4_gain129(l.attn_q.data, l.attn_k.data, l.attn_v.data,
                                    base.mixed, base.block_out, base.qg, base.k,
                                    base.v, rows, stream_) != 0)
          return Fail(error, "paired Qwen4 attention input failed");
        static const int once =
            std::fprintf(stderr, "SUPERROC_Q4_GAIN129 input rows=%u\n", rows);
        (void)once;
      } else {
        // Separate Q/gate has a shorter row stride than the stacked buffer.
        // This model normally stacks QKV; keep the separate shape explicit.
        if (!project_split(std::array{Projection{l.attn_q, base.qg},
                                      Projection{l.attn_k, base.k},
                                      Projection{l.attn_v, base.v}})) {
          return false;
        }
      }
      std::uint32_t gdn_active = 0;
      if (!l.linear && batch_attention) {
        std::uint32_t active = 0;
        for (std::size_t i = 0; i < items.size(); ++i)
          active |= items[i].session->CheckCancellation(nullptr) ? 1U << i : 0U;
        UseScratch(base);
        if (active != 0 &&
            !RunBatchAttention(l, il, attention_shape,
                               static_cast<std::uint32_t>(items.size()), active,
                               error))
          return false;
        if (!ClearInactiveContext(items, offsets, active, error))
          return false;
        static const int logged = std::fprintf(
            stderr, "SUPERROC_FN_BATCH_ATTENTION active requests=%zu\n",
            items.size());
        (void)logged;
      }
      for (std::size_t i = 0;
           i < items.size() && (l.linear || !batch_attention); ++i) {
        const auto& item = items[i];
        auto& session = *item.session;
        const auto n = static_cast<std::uint32_t>(item.tokens.size());
        auto view = RowScratch(base, offsets[i]);
        if (!l.linear && l.attn_qkv.empty()) {
          view.qg = base.qg + static_cast<std::size_t>(offsets[i]) * 2 *
                                  c.AttentionQDim();
        }
        UseScratch(view);
        if (!session.CheckCancellation(nullptr)) {
          auto* output = l.linear ? s_.gdn_out : s_.ctx;
          const auto width = l.linear ? c.SsmValueDim() : c.AttentionQDim();
          if (!Check(hipMemsetAsync(output, 0,
                                    std::size_t{n} * width * sizeof(float),
                                    stream_),
                     error))
            return false;
          continue;
        }
        if (l.linear) {
          if (batch_gdn) {
            const auto& state = session.linear_[il];
            batch_gdn_host_[il * kBatchSessions + i] = {
                l.ssm_in.empty() ? view.qkv : view.qkvz,
                l.ssm_in.empty() ? view.z : view.qkvz + c.SsmConvChannels(),
                view.alpha_beta, state.conv_state,
                // Short convolution saves history in registers, so each
                // request needs only its own token rows of staging.
                base.conv_scratch +
                    std::size_t{offsets[i]} * c.SsmConvChannels(),
                view.qn, view.kn, view.gdn_raw, state.state, view.gdn_out,
                item.speculative ? state.state_snapshots : RollbackRows{},
                item.speculative ? state.conv_snapshots : RollbackRows{}, n,
                item.speculative ? state.state_next : nullptr};
            gdn_active |= 1U << i;
          } else if (!LinearAttention(l, session.linear_[il], s_.mixed,
                                      s_.block_out, n, item.speculative, error,
                                      true, false)) {
            return false;
          }
        } else {
          const auto pool = sparse[i] && complete[i] > session.blocks_
                                ? complete[i] - session.blocks_
                                : 0;
          if (!Attention(l, session.attention_[il], s_.mixed, s_.block_out, n,
                         &session.control_->position, &session.control_->blocks,
                         session.position_, pool, session.max_context_,
                         sparse[i], error, false, true, false)) {
            return false;
          }
        }
      }
      if (l.linear && batch_gdn && gdn_active != 0) {
        const auto offset = il * kBatchSessions;
        if (!GatedDeltaNetBatch(
                batch_gdn_ + offset, items.size(), max_tokens, gdn_active,
                l.ssm_in.empty() ? c.SsmConvChannels() : l.ssm_in.rows,
                l.ssm_in.empty() ? c.SsmValueDim() : l.ssm_in.rows,
                l.ssm_conv1d.f32(), l.ssm_a.f32(), l.ssm_dt.f32(),
                l.ssm_norm.f32(), c.ssm_num_k_heads, c.ssm_num_v_heads,
                c.rms_eps, stream_))
          return Fail(error, "batched GatedDeltaNet launch failed");
      }
      UseScratch(base);
      const auto& output129 = l.linear ? l.ssm_out : l.attn_out;
      const auto* source129 = l.linear ? base.gdn_out : base.ctx;
      if (!once && pair129 && (gain129 & 1) &&
          match129(output129, 2048, 4096, true)) {
        // The attention input is now dead. mixed has 2048 floats per row
        // and is written anew by the FFN mixer after CombineBatch.
        if (superroc_fp4_q4_gain129(output129.data, nullptr, nullptr, source129,
                                    base.mixed, base.block_out, nullptr,
                                    nullptr, rows, stream_) != 0)
          return Fail(error, "paired Qwen4 attention output failed");
        static const int once =
            std::fprintf(stderr, "SUPERROC_Q4_GAIN129 output rows=%u\n", rows);
        (void)once;
      } else if (!DenseBatch(output129, source129, base.block_out, rows,
                             error)) {
        return false;
      }
      CombineBatch(base.res, l.hc_ffn.norm.f32(), rows);
      if (!HcMixBatch(l.hc_ffn, base.res, true, base.mixed, base.inject, rows,
                      error))
        return false;
      if (!MoeBatch(l, base.mixed, base.block_out, rows, error))
        return false;
      const float* next_norm =
          il + 1 < c.num_layers
              ? (c.IsPleLayer(il + 1) ? nullptr
                                      : layers[il + 1].hc_attn.norm.f32())
              : model_->hc_head().norm.f32();
      UseScratch(base);
      CombineBatch(base.res, next_norm, rows);
      normed = next_norm != nullptr;
    }
    if (capture && dflash_slots_.back() < dflash_taps_) {
      // Mixed taps on this final block were refused by SetDFlashLayers.
      auto* out =
          batch_dflash_ + std::size_t{dflash_slots_.back()} * c.hidden_size;
      DFlashStreamMean(base.res, nullptr, out, rows, c.hidden_size,
                       dflash_taps_, stream_);
    }
    for (std::size_t i = 0; i < items.size(); ++i) {
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      UseScratch(RowScratch(base, offsets[i]));
      if (!items[i].session->Cancelled() && items[i].session->mtp_enabled_ &&
          !Check(hipMemcpyAsync(
                     items[i].session->mtp_.target_hidden, s_.res,
                     static_cast<std::size_t>(n) * c.HcDim() * sizeof(float),
                     hipMemcpyDeviceToDevice, stream_),
                 error)) {
        return false;
      }
    }
    UseScratch(base);
    if (!HcMixBatch(model_->hc_head(), base.res, false, base.mixed, nullptr,
                    rows, error) ||
        !DenseBatch(model_->output(), base.mixed, batch_logits_, rows, error))
      return false;
    if (batch_verify_penalized_) {
      if (!penalties.empty() &&
          !Check(hipMemcpyAsync(verification_penalties_, penalties.data(),
                                penalties.size() * sizeof(penalties.front()),
                                hipMemcpyHostToDevice, stream_),
                 error))
        return false;
      const auto& config = first->config();
      const auto chunk_rows = std::min(7U, options_.max_speculative);
      for (std::uint32_t r = 0; r < rows; r += chunk_rows) {
        const auto count = std::min(chunk_rows, rows - r);
        GreedyPenaltyRows chunk{};
        chunk.penalties = penalties.empty()
                              ? verification_penalties_
                              : verification_penalties_ + starts[r];
        for (unsigned i = 1; i <= count; ++i)
          chunk.offsets[i] = starts[r + i] - starts[r];
        PenalizedArgmax(
            batch_logits_ + std::size_t{r} * c.vocab_size, chunk,
            config.repeat_penalty, config.frequency_penalty,
            config.presence_penalty,
            reinterpret_cast<PenaltyArgmaxCandidate*>(base.mtp_scratch_ids),
            base.mtp_argmax + r, count, c.vocab_size, stream_);
      }
    } else if (precompute) {
      // All proposal heads have finished. Use their scratch and the same
      // full-vocabulary reduction as GreedyMtpPredictions, including each
      // chain's frontier. One pinned download joins this pass's normal drain.
      superroc::hip::LaunchBatchedGPUArgmax(
          batch_logits_, base.mtp_ids, rows, c.vocab_size,
          {reinterpret_cast<float*>(base.mtp_scratch_ids),
           MtpCandidateWorkspaceSize(c.vocab_size)},
          stream_);
      GatherArgmaxCandidates(batch_logits_, base.mtp_ids, base.mtp_argmax, rows,
                             c.vocab_size, stream_);
    }
    if (precompute) {
      if (!Check(hipMemcpyAsync(batch_verify_host_, base.mtp_argmax,
                                rows * sizeof(ArgmaxCandidate),
                                hipMemcpyDeviceToHost, stream_),
                 error))
        return false;
      predictions_queued = true;
    }
    return true;
  };
  bool ok = false;
  try {
    ok = body();
  } catch (...) {
    (void)hipStreamSynchronize(stream_);
    UseScratch(base);
    throw;
  }
  const auto status = hipStreamSynchronize(stream_);
  UseScratch(base);
  if (!ok || !Check(status, error)) {
    return false;
  }
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (items[i].session->Cancelled())
      continue;
    items[i].session->position_ += items[i].tokens.size();
    if (sparse[i]) {
      items[i].session->blocks_ = complete[i];
    }
  }
  if (predictions_queued) {
    for (std::size_t i = 0; i < items.size(); ++i)
      if (items[i].speculative && !items[i].session->Cancelled())
        batch_verify_lengths_[offsets[i]] =
            static_cast<std::uint8_t>(items[i].tokens.size());
  }
  batch_rows_ = rows;
  if (capture) {
    batch_dflash_lengths_.fill(0);
    for (std::size_t i = 0; i < items.size(); ++i)
      if (!items[i].session->Cancelled())
        batch_dflash_lengths_[offsets[i]] =
            static_cast<std::uint8_t>(items[i].tokens.size());
    batch_dflash_valid_ = true;
  }
  return true;
}

bool Executor::SelectBatchLogits(std::uint32_t offset, std::uint32_t rows,
                                 float* logits, std::string* error) const {
  selected_dflash_ = nullptr;
  dflash_rows_ = 0;
  if (rows == 0 || rows > options_.max_logit_rows || offset > batch_rows_ ||
      rows > batch_rows_ - offset) {
    return Fail(error, "logit rows outside the completed decode batch");
  }
  if (batch_dflash_valid_ && batch_dflash_lengths_[offset] != rows)
    return Fail(error, "DFlash selection must match a complete active chain");
  const std::size_t count =
      static_cast<std::size_t>(rows) * config().vocab_size;
  selected_logits_ =
      batch_logits_ + static_cast<std::size_t>(offset) * config().vocab_size;
  if (logits != nullptr) {
    if (!Check(hipMemcpyAsync(logits_host_, selected_logits_,
                              count * sizeof(float), hipMemcpyDeviceToHost,
                              stream_),
               error) ||
        !Check(hipStreamSynchronize(stream_), error)) {
      return false;
    }
    std::copy_n(logits_host_, count, logits);
  }
  if (batch_dflash_valid_) {
    selected_dflash_ = batch_dflash_ + std::size_t{offset} * dflash_taps_ *
                                           config().hidden_size;
    dflash_rows_ = rows;
  }
  return true;
}

}  // namespace superroc::models::qwen38_flash_next::rocm
