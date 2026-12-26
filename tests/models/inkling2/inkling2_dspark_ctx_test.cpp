// Markov-context drafter file (dflash.has_markov_context): a float64 host
// reference of one draft block from real target taps against the device
// session's block. Needs the variant sidecar, the target model and a tap
// capture directory (INKT v1 taps + gold ids of a real prompt):
//   inkling2_dspark_ctx_test <drafter.gguf> <target.gguf> <tapdir> [seq] [n]
// (or SUPERROC_INK_DSPARK_GGUF / SUPERROC_INK_GGUF / SUPERROC_INK_TAP_DUMP).
// Exit 77 when a path is missing. Gate: the top-1 token of every link equals
// the reference's at every drafted position, and the relative L2 error of
// each link's logit row is at most 1e-3.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/inkling2/dspark/dspark_forward.hpp"
#include "src/models/inkling2/dspark/dspark_gpu.hpp"
#include "src/models/inkling2/dspark/dspark_weights.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace {

namespace fs = std::filesystem;

constexpr int kSkipped = 77;
constexpr std::uint32_t kGoldMagic = 0x444C4F47U;
constexpr int kHidden = 2304;
constexpr int kHeads = 24;
constexpr int kKvHeads = 8;
constexpr int kDim = 128;
constexpr int kQ = kHeads * kDim;
constexpr int kKvDim = kKvHeads * kDim;
constexpr int kFf = 9216;
constexpr int kRank = 256;
constexpr int kBlock = 8;
constexpr int kJoint = 2 * kRank + 2 * kHidden;
constexpr int kY = 3 * kRank;
constexpr std::uint32_t kVocab = 200058;
constexpr double kRelGate = 1e-3;

void Fail(const std::string& msg) {
  std::cerr << "FAIL inkling2_dspark_ctx_test: " << msg << "\n";
  std::exit(1);
}

std::string ArgOrEnv(int argc, char** argv, int index, const char* env_key) {
  if (argc > index && argv[index] != nullptr && argv[index][0] != '\0') {
    return argv[index];
  }
  if (const char* env = std::getenv(env_key);
      env != nullptr && env[0] != '\0') {
    return env;
  }
  return {};
}

std::uint32_t ArgU32(int argc, char** argv, int index, std::uint32_t fallback) {
  if (argc <= index || argv[index][0] == '\0') {
    return fallback;
  }
  return static_cast<std::uint32_t>(std::strtoul(argv[index], nullptr, 10));
}

struct Gold {
  std::uint32_t prompt_len = 0;
  std::vector<std::uint32_t> ids;
};

Gold ReadGold(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    Fail("cannot open " + path.string());
  }
  std::uint32_t header[4] = {};
  in.read(reinterpret_cast<char*>(header), sizeof(header));
  if (!in || header[0] != kGoldMagic || header[3] > 256) {
    Fail("bad gold header " + path.string());
  }
  in.seekg(header[3], std::ios::cur);
  Gold gold;
  gold.prompt_len = header[1];
  gold.ids.resize(static_cast<std::size_t>(header[1]) + header[2]);
  in.read(
      reinterpret_cast<char*>(gold.ids.data()),
      static_cast<std::streamsize>(gold.ids.size() * sizeof(std::uint32_t)));
  if (!in) {
    Fail("gold truncated " + path.string());
  }
  return gold;
}

// ---- float64 reference ----------------------------------------------------

double HalfToDouble(std::uint16_t h) {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1F;
  const std::uint32_t mant = h & 0x3FF;
  if (exp == 0) {
    if (mant == 0) {
      return (h & 0x8000) ? -0.0 : 0.0;
    }
    const double f =
        (static_cast<double>(mant) / 1024.0) * std::ldexp(1.0, -14);
    return (h & 0x8000) ? -f : f;
  }
  if (exp == 31) {
    // A Q8_0 scale is finite; keep the sign for a diagnostic.
    return (h & 0x8000) ? -std::ldexp(1.0, 1000) : std::ldexp(1.0, 1000);
  }
  std::uint32_t bits = sign | ((exp + 112) << 23) | (mant << 13);
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return static_cast<double>(f);
}

double Bf16ToDouble(std::uint16_t h) {
  const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return static_cast<double>(f);
}

const std::uint8_t* Q8Row(const superroc::models::QwenTensorRef& w, int k,
                          std::size_t row) {
  return static_cast<const std::uint8_t*>(w.data) +
         row * static_cast<std::size_t>(k / 32) * 34U;
}

// One Q8_0 row dequantized exactly (d * q is exact in double).
void DeqQ8Row(const superroc::models::QwenTensorRef& w, int k, std::size_t row,
              std::vector<double>* out) {
  out->resize(static_cast<std::size_t>(k));
  const std::uint8_t* p = Q8Row(w, k, row);
  for (int b = 0; b < k / 32; ++b) {
    std::uint16_t h;
    std::memcpy(&h, p, 2);
    const double d = HalfToDouble(h);
    for (int i = 0; i < 32; ++i) {
      (*out)[static_cast<std::size_t>(b * 32 + i)] =
          d * static_cast<double>(static_cast<std::int8_t>(p[2 + i]));
    }
    p += 34;
  }
}

// out[r] = dot(W[row r], x) for rows [0, rows), dequantizing on the fly.
void Q8Matvec(const superroc::models::QwenTensorRef& w, int k, int rows,
              const std::vector<double>& x, std::vector<double>* out) {
  out->assign(static_cast<std::size_t>(rows), 0.0);
  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) {
    hw = 1;
  }
  hw = std::min(hw, 16U);
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < hw; ++t) {
    const std::size_t begin = static_cast<std::size_t>(rows) * t / hw;
    const std::size_t end = static_cast<std::size_t>(rows) * (t + 1) / hw;
    pool.emplace_back([&, begin, end] {
      std::vector<double> rowv;
      for (std::size_t r = begin; r < end; ++r) {
        DeqQ8Row(w, k, r, &rowv);
        double sum = 0.0;
        for (int i = 0; i < k; ++i) {
          sum += rowv[static_cast<std::size_t>(i)] *
                 x[static_cast<std::size_t>(i)];
        }
        (*out)[r] = sum;
      }
    });
  }
  for (auto& th : pool) {
    th.join();
  }
}

// Rows [0, rows) of a BF16 [rows][k] tensor as doubles.
std::vector<double> Bf16Rows(const superroc::models::QwenTensorRef& w, int k,
                             std::size_t rows) {
  std::vector<double> out(rows * static_cast<std::size_t>(k));
  const std::uint16_t* p = static_cast<const std::uint16_t*>(w.data);
  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i] = Bf16ToDouble(p[i]);
  }
  return out;
}

std::vector<double> F32Row(const superroc::models::QwenTensorRef& w) {
  const float* p = static_cast<const float*>(w.data);
  std::vector<double> out(w.num_elements);
  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i] = static_cast<double>(p[i]);
  }
  return out;
}

void RmsNorm(std::vector<double>* row, const std::vector<double>& gain,
             double eps) {
  const std::size_t n = row->size();
  double sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    sum += (*row)[i] * (*row)[i];
  }
  const double inv = 1.0 / std::sqrt(sum / static_cast<double>(n) + eps);
  for (std::size_t i = 0; i < n; ++i) {
    (*row)[i] = (*row)[i] * inv * gain[i];
  }
}

void HeadRms(std::vector<double>* heads, int n_heads,
             const std::vector<double>& gain, double eps) {
  for (int h = 0; h < n_heads; ++h) {
    std::vector<double> part(heads->begin() + h * kDim,
                             heads->begin() + (h + 1) * kDim);
    RmsNorm(&part, gain, eps);
    std::copy(part.begin(), part.end(), heads->begin() + h * kDim);
  }
}

void Rope(std::vector<double>* heads, int n_heads, double pos, double theta) {
  for (int h = 0; h < n_heads; ++h) {
    double* x = heads->data() + h * kDim;
    for (int i = 0; i < kDim / 2; ++i) {
      const double inv = 1.0 / std::pow(theta, 2.0 * i / kDim);
      const double angle = pos * inv;
      const double c = std::cos(angle);
      const double s = std::sin(angle);
      const double x0 = x[i];
      const double x1 = x[i + kDim / 2];
      x[i] = x0 * c - x1 * s;
      x[i + kDim / 2] = x0 * s + x1 * c;
    }
  }
}

// The markov-context sidecar's forward in double: the same inject and draft
// contract as the engine session, written from the file's tensors.
class Reference {
public:
  Reference(const superroc::models::InkDsparkWeights& draft,
            const superroc::models::InkDsparkTargetHead& head)
      : draft_(draft), head_(head) {
    mix_.resize(4);
    norm_.resize(4);
    for (int j = 0; j < 4; ++j) {
      mix_[j] = F32Row(draft.mix_row[static_cast<std::size_t>(j)]);
    }
    for (int j = 0; j < 3; ++j) {
      norm_[static_cast<std::size_t>(j)] =
          F32Row(draft.layers[static_cast<std::size_t>(j)].dflare_norm);
    }
    norm_[3] = F32Row(draft.dspark_norm);
    mask_ = F32Row(draft.mask_embd);
    mask_.resize(kHidden);
    token_norm_ = F32Row(head.token_embd_norm);
    out_norm_ = F32Row(draft.output_norm);
    joint_w_ = Bf16Rows(draft.joint_proj, kJoint, kY);
    joint_b_ = F32Row(draft.joint_proj_bias);
    w2_bias_ = F32Row(draft.markov_w2_bias);
    cache_k_.resize(3);
    cache_v_.resize(3);
  }

  void Inject(std::uint32_t position, const float* taps) {
    std::vector<std::vector<double>> mixed(4);
    for (int j = 0; j < 4; ++j) {
      mixed[static_cast<std::size_t>(j)].assign(kHidden, 0.0);
      for (int i = 0; i < 4; ++i) {
        const double a =
            mix_[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)];
        for (int c = 0; c < kHidden; ++c) {
          mixed[static_cast<std::size_t>(j)][static_cast<std::size_t>(c)] +=
              a *
              static_cast<double>(taps[static_cast<std::size_t>(i) * kHidden +
                                       static_cast<std::size_t>(c)]);
        }
      }
      RmsNorm(&mixed[static_cast<std::size_t>(j)],
              norm_[static_cast<std::size_t>(j)], eps());
    }
    for (int layer_i = 0; layer_i < 3; ++layer_i) {
      const auto& layer = draft_.layers[static_cast<std::size_t>(layer_i)];
      std::vector<double> k;
      std::vector<double> v;
      Q8Matvec(layer.attn_k_ctx, kHidden, kKvDim,
               mixed[static_cast<std::size_t>(layer_i)], &k);
      Q8Matvec(layer.attn_v_ctx, kHidden, kKvDim,
               mixed[static_cast<std::size_t>(layer_i)], &v);
      const std::vector<double> knorm = F32Row(layer.attn_k_ctx_norm);
      HeadRms(&k, kKvHeads, knorm, eps());
      Rope(&k, kKvHeads, position, draft_.config.rope_theta);
      cache_k_[static_cast<std::size_t>(layer_i)].insert(
          cache_k_[static_cast<std::size_t>(layer_i)].end(), k.begin(),
          k.end());
      cache_v_[static_cast<std::size_t>(layer_i)].insert(
          cache_v_[static_cast<std::size_t>(layer_i)].end(), v.begin(),
          v.end());
    }
    context_ = mixed[3];
    ++n_pos_;
  }

  // Greedy chain of `n_new` links at pos0; logits[link] over the vocabulary.
  void Draft(std::uint32_t pos0, std::uint32_t id_last, int n_new,
             std::vector<std::uint32_t>* ids,
             std::vector<std::vector<double>>* logits) {
    ids->assign(static_cast<std::size_t>(n_new), 0);
    logits->assign(static_cast<std::size_t>(n_new),
                   std::vector<double>(kVocab, 0.0));
    std::vector<std::vector<double>> rows(kBlock,
                                          std::vector<double>(kHidden, 0.0));
    DeqQ8Row(head_.token_embd, kHidden, id_last, &rows[0]);
    RmsNorm(&rows[0], token_norm_, head_.rms_eps);
    for (int r = 1; r < kBlock; ++r) {
      rows[static_cast<std::size_t>(r)] = mask_;
    }
    const double scale = 1.0 / std::sqrt(static_cast<double>(kDim));
    for (int layer_i = 0; layer_i < 3; ++layer_i) {
      const auto& layer = draft_.layers[static_cast<std::size_t>(layer_i)];
      std::vector<std::vector<double>> normed(kBlock);
      const std::vector<double> anorm = F32Row(layer.attn_norm);
      for (int r = 0; r < kBlock; ++r) {
        normed[static_cast<std::size_t>(r)] = rows[static_cast<std::size_t>(r)];
        RmsNorm(&normed[static_cast<std::size_t>(r)], anorm, eps());
      }
      std::vector<std::vector<double>> q(kBlock), k(kBlock), v(kBlock);
      for (int r = 0; r < kBlock; ++r) {
        Q8Matvec(layer.attn_q, kHidden, kQ, normed[static_cast<std::size_t>(r)],
                 &q[static_cast<std::size_t>(r)]);
        Q8Matvec(layer.attn_k, kHidden, kKvDim,
                 normed[static_cast<std::size_t>(r)],
                 &k[static_cast<std::size_t>(r)]);
        Q8Matvec(layer.attn_v, kHidden, kKvDim,
                 normed[static_cast<std::size_t>(r)],
                 &v[static_cast<std::size_t>(r)]);
        const std::vector<double> qnorm = F32Row(layer.attn_q_norm);
        const std::vector<double> knorm = F32Row(layer.attn_k_norm);
        HeadRms(&q[static_cast<std::size_t>(r)], kHeads, qnorm, eps());
        HeadRms(&k[static_cast<std::size_t>(r)], kKvHeads, knorm, eps());
        Rope(&q[static_cast<std::size_t>(r)], kHeads,
             static_cast<double>(pos0 + static_cast<std::uint32_t>(r)),
             draft_.config.rope_theta);
        Rope(&k[static_cast<std::size_t>(r)], kKvHeads,
             static_cast<double>(pos0 + static_cast<std::uint32_t>(r)),
             draft_.config.rope_theta);
      }
      std::vector<std::vector<double>> attn(kBlock,
                                            std::vector<double>(kQ, 0.0));
      const bool local =
          draft_.config.local_layer[static_cast<std::size_t>(layer_i)] != 0;
      const std::uint32_t window = draft_.config.runtime_window;
      for (int r = 0; r < kBlock; ++r) {
        for (int h = 0; h < kHeads; ++h) {
          const int kvh = h / (kHeads / kKvHeads);
          const double* qp = q[static_cast<std::size_t>(r)].data() + h * kDim;
          std::vector<double> scores;
          std::vector<const double*> values;
          auto push = [&](const double* kp, const double* vp) {
            double dot = 0.0;
            for (int d = 0; d < kDim; ++d) {
              dot += qp[d] * kp[d];
            }
            scores.push_back(dot * scale);
            values.push_back(vp);
          };
          for (std::uint32_t pos = 0; pos < pos0; ++pos) {
            if (local && pos0 - pos >= window) {
              continue;
            }
            const std::size_t off = static_cast<std::size_t>(pos) * kKvDim +
                                    static_cast<std::size_t>(kvh) * kDim;
            push(cache_k_[static_cast<std::size_t>(layer_i)].data() + off,
                 cache_v_[static_cast<std::size_t>(layer_i)].data() + off);
          }
          for (int p = 0; p < kBlock; ++p) {
            const std::size_t off = static_cast<std::size_t>(kvh) * kDim;
            push(k[static_cast<std::size_t>(p)].data() + off,
                 v[static_cast<std::size_t>(p)].data() + off);
          }
          double m = scores[0];
          for (double s : scores) {
            m = std::max(m, s);
          }
          double denom = 0.0;
          for (double& s : scores) {
            s = std::exp(s - m);
            denom += s;
          }
          const double inv = 1.0 / denom;
          double* out = attn[static_cast<std::size_t>(r)].data() + h * kDim;
          for (int d = 0; d < kDim; ++d) {
            double acc = 0.0;
            for (std::size_t s = 0; s < scores.size(); ++s) {
              acc += scores[s] * values[s][d];
            }
            out[d] = acc * inv;
          }
        }
      }
      std::vector<double> proj;
      const std::vector<double> fnorm = F32Row(layer.ffn_norm);
      for (int r = 0; r < kBlock; ++r) {
        Q8Matvec(layer.attn_output, kQ, kHidden,
                 attn[static_cast<std::size_t>(r)], &proj);
        for (int c = 0; c < kHidden; ++c) {
          rows[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] +=
              proj[static_cast<std::size_t>(c)];
        }
      }
      for (int r = 0; r < kBlock; ++r) {
        normed[static_cast<std::size_t>(r)] = rows[static_cast<std::size_t>(r)];
        RmsNorm(&normed[static_cast<std::size_t>(r)], fnorm, eps());
      }
      std::vector<double> gate, up;
      for (int r = 0; r < kBlock; ++r) {
        Q8Matvec(layer.ffn_gate, kHidden, kFf,
                 normed[static_cast<std::size_t>(r)], &gate);
        Q8Matvec(layer.ffn_up, kHidden, kFf,
                 normed[static_cast<std::size_t>(r)], &up);
        for (int i = 0; i < kFf; ++i) {
          const double g = gate[static_cast<std::size_t>(i)];
          gate[static_cast<std::size_t>(i)] =
              (g > 80.0 ? g : (g < -80.0 ? 0.0 : g / (1.0 + std::exp(-g)))) *
              up[static_cast<std::size_t>(i)];
        }
        Q8Matvec(layer.ffn_down, kFf, kHidden, gate, &proj);
        for (int c = 0; c < kHidden; ++c) {
          rows[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] +=
              proj[static_cast<std::size_t>(c)];
        }
      }
    }
    std::vector<std::vector<double>> h(kBlock);
    for (int r = 0; r < kBlock; ++r) {
      h[static_cast<std::size_t>(r)] = rows[static_cast<std::size_t>(r)];
      RmsNorm(&h[static_cast<std::size_t>(r)], out_norm_, eps());
    }
    // base[r] = head[r] . h_i per link; the head is the target's output.
    std::vector<double> state(kRank, 0.0);
    std::uint32_t prev = id_last;
    for (int link = 0; link < n_new; ++link) {
      std::vector<double> joint(kJoint, 0.0);
      for (int j = 0; j < kRank; ++j) {
        joint[static_cast<std::size_t>(j)] = state[static_cast<std::size_t>(j)];
      }
      const std::uint16_t* w1row =
          static_cast<const std::uint16_t*>(draft_.markov_w1.data) +
          static_cast<std::size_t>(prev) * kRank;
      for (int j = 0; j < kRank; ++j) {
        joint[static_cast<std::size_t>(kRank + j)] = Bf16ToDouble(w1row[j]);
      }
      for (int c = 0; c < kHidden; ++c) {
        joint[static_cast<std::size_t>(2 * kRank + c)] =
            h[static_cast<std::size_t>(link + 1)][static_cast<std::size_t>(c)];
        joint[static_cast<std::size_t>(2 * kRank + kHidden + c)] =
            context_[static_cast<std::size_t>(c)];
      }
      std::vector<double> y(kY, 0.0);
      for (int r = 0; r < kY; ++r) {
        double sum = 0.0;
        const double* wr =
            joint_w_.data() + static_cast<std::size_t>(r) * kJoint;
        for (int c = 0; c < kJoint; ++c) {
          sum += wr[c] * joint[static_cast<std::size_t>(c)];
        }
        y[static_cast<std::size_t>(r)] =
            sum + joint_b_[static_cast<std::size_t>(r)];
      }
      std::vector<double> lat(kRank, 0.0);
      for (int j = 0; j < kRank; ++j) {
        const double g =
            1.0 / (1.0 + std::exp(-y[static_cast<std::size_t>(j)]));
        const double c = std::tanh(y[static_cast<std::size_t>(kRank + j)]);
        state[static_cast<std::size_t>(j)] =
            c + g * (state[static_cast<std::size_t>(j)] - c);
        lat[static_cast<std::size_t>(j)] =
            std::tanh(y[static_cast<std::size_t>(2 * kRank + j)]);
      }
      std::vector<double> base;
      Q8Matvec(head_.output, kHidden, static_cast<int>(kVocab),
               h[static_cast<std::size_t>(link + 1)], &base);
      const std::uint16_t* w2 =
          static_cast<const std::uint16_t*>(draft_.markov_w2.data);
      std::vector<double>& row = (*logits)[static_cast<std::size_t>(link)];
      double best = -1.0e300;
      std::uint32_t best_id = 0;
      for (std::uint32_t t = 0; t < kVocab; ++t) {
        double acc = 0.0;
        const std::uint16_t* wr = w2 + static_cast<std::size_t>(t) * kRank;
        for (int j = 0; j < kRank; ++j) {
          acc += Bf16ToDouble(wr[j]) * lat[static_cast<std::size_t>(j)];
        }
        const double raw = base[t] + acc + w2_bias_[t];
        const double l =
            draft_.config.softcap * std::tanh(raw / draft_.config.softcap);
        row[t] = l;
        if (l > best) {
          best = l;
          best_id = t;
        }
      }
      (*ids)[static_cast<std::size_t>(link)] = best_id;
      prev = best_id;
    }
  }

private:
  [[nodiscard]] double eps() const { return draft_.config.rms_eps; }

  const superroc::models::InkDsparkWeights& draft_;
  const superroc::models::InkDsparkTargetHead& head_;
  std::vector<std::vector<double>> mix_;
  std::vector<std::vector<double>> norm_;
  std::vector<double> mask_;
  std::vector<double> token_norm_;
  std::vector<double> out_norm_;
  std::vector<double> joint_w_;
  std::vector<double> joint_b_;
  std::vector<double> w2_bias_;
  std::vector<std::vector<double>> cache_k_;
  std::vector<std::vector<double>> cache_v_;
  std::vector<double> context_;
  std::uint32_t n_pos_ = 0;
};

double RelL2(const std::vector<double>& ref, const float* gpu) {
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double d = static_cast<double>(gpu[i]) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return std::sqrt(num / den);
}

}  // namespace

int main(int argc, char** argv) {
  ::setenv("SUPERROC_INK_GPU_FUSE", "0", 0);
  ::setenv("SUPERROC_INK_GPU_GEMM", "fp32", 0);
  ::setenv("SUPERROC_INK_GPU_GRAPH", "0", 0);
  ::setenv("SUPERROC_INK_GPU_BASIS", "f16", 0);
  ::setenv("SUPERROC_INK_DSPARK_SHORTLIST", "0", 0);
  const std::string draft_path =
      ArgOrEnv(argc, argv, 1, "SUPERROC_INK_DSPARK_GGUF");
  const std::string target_path = ArgOrEnv(argc, argv, 2, "SUPERROC_INK_GGUF");
  const std::string tap_dir = ArgOrEnv(argc, argv, 3, "SUPERROC_INK_TAP_DUMP");
  const std::uint32_t seq = ArgU32(argc, argv, 4, 0);
  const std::uint32_t want = ArgU32(argc, argv, 5, 20);
  if (draft_path.empty() || target_path.empty() || tap_dir.empty()) {
    std::cerr << "SKIP inkling2_dspark_ctx_test: need drafter, target, taps\n";
    return kSkipped;
  }
  if (!fs::is_regular_file(draft_path) || !fs::is_regular_file(target_path) ||
      !fs::is_directory(tap_dir)) {
    std::cerr << "SKIP inkling2_dspark_ctx_test: a path is missing\n";
    return kSkipped;
  }

  std::string error;
  const auto draft_reader = superroc::core::GgufReader::OpenFile(
      draft_path, &error, superroc::core::GgufReader::FileRole::kSidecar);
  if (draft_reader == nullptr) {
    Fail("open drafter: " + error);
  }
  error.clear();
  const auto target_reader = superroc::core::GgufReader::OpenFile(
      target_path, &error, superroc::core::GgufReader::FileRole::kSidecar);
  if (target_reader == nullptr) {
    Fail("open target: " + error);
  }
  error.clear();
  auto draft =
      superroc::models::InkDsparkWeights::LoadFromGguf(*draft_reader, &error);
  if (!draft.has_value()) {
    Fail("load drafter: " + error);
  }
  if (!draft->config.has_markov_context) {
    Fail("the drafter is not the markov-context variant");
  }
  error.clear();
  auto head = superroc::models::InkDsparkTargetHead::Bind(*target_reader,
                                                          *draft, &error);
  if (!head.has_value()) {
    Fail("bind target head: " + error);
  }
  std::cout << "CTX file has_markov_context=1 window="
            << draft->config.runtime_window
            << " markov_rows=" << draft->config.markov_rows
            << " vocab=" << draft->config.vocab_unpadded << " basis="
            << (std::getenv("SUPERROC_INK_GPU_BASIS") != nullptr
                    ? std::getenv("SUPERROC_INK_GPU_BASIS")
                    : "fp32")
            << " shortlist="
            << (std::getenv("SUPERROC_INK_DSPARK_SHORTLIST") != nullptr
                    ? std::getenv("SUPERROC_INK_DSPARK_SHORTLIST")
                    : "unset")
            << "\n";
  std::cout.flush();

  char name[32];
  std::snprintf(name, sizeof(name), "seq%03u.gold", seq);
  const Gold gold = ReadGold(fs::path(tap_dir) / name);
  std::snprintf(name, sizeof(name), "seq%03u.inkt", seq);
  std::vector<superroc::models::InkDsparkTapRecord> records;
  if (!superroc::models::LoadInkDsparkTapFile(fs::path(tap_dir) / name,
                                              draft->config.hidden, 4, &records,
                                              &error)) {
    Fail(error);
  }
  if (records.size() + 1 != gold.ids.size()) {
    Fail("tap length disagrees with gold");
  }

  std::unique_ptr<superroc::models::InkDsparkGpuSession> gpu;
  try {
    gpu =
        std::make_unique<superroc::models::InkDsparkGpuSession>(*draft, *head);
  } catch (const std::exception& ex) {
    Fail(std::string("create session: ") + ex.what());
  }
  if (gpu->shortlist()) {
    Fail("this gate runs the full-vocabulary head; unset the shortlist");
  }
  if (gpu->logit_row_width() != kVocab) {
    Fail("row width is not the vocabulary");
  }

  Reference ref(*draft, *head);
  const std::uint32_t first = gold.prompt_len;
  const std::uint32_t last = static_cast<std::uint32_t>(records.size());
  // `want` draft positions spread over the generated span, each with its
  // anchor = the gold token at pos0 - 1 and the taps below it injected.
  std::vector<std::uint32_t> positions;
  if (last > first) {
    const std::uint32_t span = last - first;
    const std::uint32_t n = std::min(want, span);
    for (std::uint32_t i = 0; i < n; ++i) {
      positions.push_back(first + span * i / n);
    }
  }
  if (positions.empty()) {
    Fail("no draft position inside the capture");
  }

  constexpr std::uint32_t kNew = 7;
  std::vector<std::uint32_t> gpu_ids(kNew);
  std::vector<float> gpu_rows(static_cast<std::size_t>(kNew) * kVocab);
  std::size_t next = 0;
  std::uint32_t blocks = 0;
  std::uint32_t top1_ok = 0;
  std::uint32_t first_ok = 0;
  double rel_max = 0.0;
  double abs_max = 0.0;
  bool failed = false;
  for (std::uint32_t i = 0; i < records.size(); ++i) {
    // Position i's taps go in first; a block drafted at pos0 = i + 1 then has
    // the anchor token gold.ids[i] and the context of position i.
    ref.Inject(i, records[i].taps.data());
    if (!gpu->Inject(i, records[i].taps.data(), nullptr, &error)) {
      Fail("inject: " + error);
    }
    if (next < positions.size() && positions[next] == i + 1U) {
      const std::uint32_t pos0 = i + 1U;
      const std::uint32_t anchor = gold.ids[i];
      std::vector<std::uint32_t> ref_ids;
      std::vector<std::vector<double>> ref_rows;
      ref.Draft(pos0, anchor, static_cast<int>(kNew), &ref_ids, &ref_rows);
      if (!gpu->DraftBlock(pos0, anchor, kNew, gpu_ids.data(), nullptr,
                           gpu_rows.data(), nullptr, &error)) {
        Fail("DraftBlock: " + error);
      }
      bool block_ok = true;
      double block_rel = 0.0;
      std::cout << "CTX pos0=" << pos0 << " anchor=" << anchor << " ref=";
      for (std::uint32_t link = 0; link < kNew; ++link) {
        const double rel =
            RelL2(ref_rows[link],
                  gpu_rows.data() + static_cast<std::size_t>(link) * kVocab);
        double amax = 0.0;
        for (std::uint32_t t = 0; t < kVocab; ++t) {
          amax = std::max(
              amax,
              OrInf(std::abs(
                  static_cast<double>(
                      gpu_rows[static_cast<std::size_t>(link) * kVocab + t]) -
                  ref_rows[link][t])));
        }
        rel_max = std::max(rel_max, OrInf(rel));
        abs_max = std::max(abs_max, amax);
        block_rel = std::max(block_rel, OrInf(rel));
        if (link == 0) {
          std::cout << ref_ids[0];
        }
        if (gpu_ids[link] == ref_ids[link]) {
          ++top1_ok;
        } else {
          block_ok = false;
        }
      }
      if (gpu_ids[0] == ref_ids[0]) {
        ++first_ok;
      }
      std::cout << " gpu=" << gpu_ids[0] << " links_eq=" << (block_ok ? 1 : 0)
                << " rel_l2_max=" << block_rel << "\n";
      std::cout.flush();
      if (!block_ok || block_rel > kRelGate) {
        failed = true;
        std::cout << "CTX-MISS ref_ids=";
        for (std::uint32_t link = 0; link < kNew; ++link) {
          std::cout << (link ? "," : "") << ref_ids[link];
        }
        std::cout << " gpu_ids=";
        for (std::uint32_t link = 0; link < kNew; ++link) {
          std::cout << (link ? "," : "") << gpu_ids[link];
        }
        std::cout << "\n";
      }
      ++blocks;
      ++next;
    }
  }
  const std::uint32_t links = blocks * kNew;
  std::cout << "CTX-SUMMARY blocks=" << blocks << " links=" << links
            << " top1_equal=" << top1_ok << "/" << links
            << " first_link_equal=" << first_ok << "/" << blocks
            << " rel_l2_max=" << rel_max << " abs_max=" << abs_max
            << " gate_rel=" << kRelGate << "\n";
  std::cout.flush();
  if (failed || top1_ok != links || blocks == 0) {
    std::cout << "FAIL inkling2_dspark_ctx_test\n";
    return 1;
  }
  std::cout << "PASS inkling2_dspark_ctx_test\n";
  return 0;
}
