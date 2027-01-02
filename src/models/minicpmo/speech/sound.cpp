#include <chrono>
#include <random>

#include "src/models/minicpmo/speech/sound_ops.hpp"
#include "src/models/minicpmo/speech/token2wav.hpp"

namespace superroc::models::minicpmo::speech {
using namespace sound;
namespace {
using std::string;
using std::to_string;
constexpr Part enc = Part::kEncoder, dit = Part::kFlow, voc = Part::kHiFT;
struct State {
  Vec kv, first, second;
};

void Append(Vec& x, View y) {
  x.insert(x.end(), y.begin(), y.end());
}

Vec Repeat(View x, int width, int rate) {
  Vec output;
  output.reserve(x.size() * rate);
  for (std::size_t i = 0; i < x.size(); i += width)
    for (int r = 0; r < rate; ++r)
      Append(output, x.subspan(i, width));
  return output;
}

void Add(Vec& x, View y, View gate = {}) {
  if (x.size() != y.size())
    throw std::runtime_error("Sound residual shape mismatch.");
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] += y[i] * (gate.empty() ? 1.F : gate[i % 512]);
}

Vec Normalize(View x, int width, float eps, View scale, View bias) {
  Vec y(x.size());
  for (std::size_t i = 0; i < x.size(); i += width) {
    double sum = 0, ss = 0;
    for (int j = 0; j < width; ++j)
      sum += x[i + j];
    float mean = float(sum / width);
    for (int j = 0; j < width; ++j) {
      float d = x[i + j] - mean;
      ss += d * d;
    }
    float inv = 1.F / std::sqrt(float(ss / width) + eps);
    for (int j = 0; j < width; ++j)
      y[i + j] = (x[i + j] - mean) * inv * scale[j] + bias[j];
  }
  return y;
}

Vec Modulate(View x, View mod) {
  Vec scale(512);
  for (int j = 0; j < 512; ++j)
    scale[j] = 1 + mod[512 + j];
  return Normalize(x, 512, 1e-6F, scale, mod.first(512));
}

Vec Silu(Vec x) {
  for (float& f : x)
    f /= 1 + std::exp(-f);
  return x;
}

void Leaky(Vec& x, float slope = .01F) {
  for (float& f : x)
    if (f < 0)
      f *= slope;
}

Vec UnpackKV(View data, int prompt, int frames) {
  Vec kv(frames * 1024);
  for (int h = 0; h < 8; ++h)
    for (int i = 0; i < frames; ++i)
      std::copy_n(data.data() + (h * prompt + i) * 128, 128,
                  kv.data() + (i * 8 + h) * 128);
  return kv;
}
}  // namespace

struct SoundStream::Impl {
  const Token2Wav& model;
  std::unique_ptr<Ops> ops;
  std::unique_ptr<DeviceStream> device;
  std::array<State, 10> encoder;
  const int steps = model.VoiceSteps(), prompt = model.VoiceFrames();
  std::vector<State> flow = std::vector<State>(steps * 16 * 2);
  Vec look, up, speaker, normal, uniform;
  std::mt19937 random;
  std::uniform_real_distribution<float> draw;
  Transform transform;
  std::array<double, bins> phase{};
  Vec mels, source;
  int offset = 0, emitted = 0, generated = 0;
  bool closed = false, first = true;
  SoundTrace* trace = nullptr;

  Impl(const Token2Wav& m, bool gpu, unsigned seed) : model(m), random(seed) {
    if (gpu) {
#ifdef ENGINE_ENABLE_HIP
      {
        std::lock_guard lock(m.upload_);
        if (!m.device_)
          m.device_ = Upload(m);
      }
      device = m.device_->Start(seed);
      return;
#else
      throw std::runtime_error("Sound HIP support is disabled.");
#endif
    } else
      ops = std::make_unique<Ops>();
    auto cache = [&](string key, int size) {
      return model.Tensor(Part::kPrompt, "prompt_cache." + key, size);
    };
    auto cnn = cache("conformer_cnn_cache", 6 * 512);
    Append(look, cnn.first(2 * 512));
    Append(up, cnn.subspan(2 * 512));
    auto att = cache("conformer_att_cache", 10 * prompt * 1024);
    for (int i = 0; i < 10; ++i)
      encoder[i].kv = UnpackKV(att.subspan(i * prompt * 1024), prompt,
                               i < 6 ? prompt / 2 : prompt);
    auto ac = cache("estimator_att_cache", 2 * steps * 16 * prompt * 1024);
    auto cc = cache("estimator_cnn_cache", 2 * steps * 16 * 2 * 1024);
    for (int step = 0; step < steps; ++step)
      for (int branch = 0; branch < 2; ++branch)
        for (int i = 0; i < 16; ++i) {
          State& s = flow[(step * 2 + branch) * 16 + i];
          int index = (branch * steps + step) * 16 + i;
          s.kv = UnpackKV(ac.subspan(index * prompt * 1024), prompt, prompt);
          for (int j = 0; j < 2; ++j) {
            auto row = cc.subspan((2 * index + j) * 1024, 1024);
            Append(s.first, row.first(512));
            Append(s.second, row.last(512));
          }
        }
    Vec spk;
    Append(spk, model.CachedSpeaker());
    float ss = 0;
    for (auto f : spk)
      ss += f * f;
    for (auto& f : spk)
      f /= std::max(1e-12F, std::sqrt(ss));
    speaker = model.SpeakerAffine(spk);
    std::normal_distribution<float> gaussian;
    normal.resize(80 * 30000);
    for (float& f : normal)
      f = gaussian(random);
  }

  using Clock = std::chrono::steady_clock;
  void Mark(const string& stage, Clock::time_point& start) {
    auto end = Clock::now();
    if (trace)
      trace->milliseconds[stage] +=
          std::chrono::duration<double, std::milli>(end - start).count();
    start = end;
  }

  void Save(const string& key, View value) {
    if (trace)
      trace->stages[key].assign(value.begin(), value.end());
  }

  Vec Linear(Part p, const string& name, View x, int in, int out,
             bool bias = true) {
    if (x.empty() || x.size() % in)
      throw std::runtime_error("Invalid input for " + name);
    return ops->Multiply(x, model.Tensor(p, name + ".weight", in * out), in,
                         out,
                         bias ? model.Tensor(p, name + ".bias", out) : View{});
  }

  Vec Norm(Part p, const string& name, View x, int width = 512,
           float eps = 1e-5F) {
    return Normalize(x, width, eps, model.Tensor(p, name + ".weight", width),
                     model.Tensor(p, name + ".bias", width));
  }

  Vec Conv(Part p, const string& name, View x, int in, int out, int k, int left,
           int dil = 1, int stride = 1, int right = 0) {
    int n = int(x.size() / in) + left + right - 1 - dil * (k - 1);
    if (n < 0 || x.size() % in)
      throw std::runtime_error("Invalid convolution " + name);
    return ops->Convolve(x, model.Tensor(p, name + ".weight", k * in * out),
                         model.Tensor(p, name + ".bias", out), in,
                         n / stride + 1, k, left, dil, stride);
  }

  Vec Cached(Part p, const string& name, View x, Vec& state) {
    int k = int(state.size() / 512) + 1;
    Vec all = state;
    Append(all, x);
    std::copy_n(all.end() - state.size(), state.size(), state.begin());
    return Conv(p, name, all, 512, 512, k, 0);
  }

  Vec Attention(Part p, const string& name, View x, State& s,
                bool low = false) {
    auto proj = [&](string id) {
      return Linear(p, name + (p == enc ? ".linear_" : ".to_") + id, x, 512,
                    512);
    };
    Vec q = proj("q"), k = proj("k"), v = proj("v"), pos;
    View u, b;
    if (p == dit) {
      q = Norm(p, name + ".q_norm", q, 64);
      k = Norm(p, name + ".k_norm", k, 64);
    }
    Vec fresh;
    fresh.reserve(2 * x.size());
    for (std::size_t j = 0; j < k.size(); j += 64) {
      Append(fresh, View(k).subspan(j, 64));
      Append(fresh, View(v).subspan(j, 64));
    }
    if (p == enc)
      Append(s.kv, fresh);
    else {
      Append(fresh, s.kv);
      s.kv.swap(fresh);
    }
    int keys = int(s.kv.size() / 1024);
    if (p == enc) {
      u = model.Tensor(p, name + ".pos_bias_u", 512);
      b = model.Tensor(p, name + ".pos_bias_v", 512);
      Vec pe((2 * keys - 1) * 512);
      for (int j = 0; j < 512; j += 2) {
        float inv = std::exp(j * (-std::log(10000.F) / 512));
        for (int r = 0; r < 2 * keys - 1; ++r) {
          float a = (keys - 1 - r) * inv;
          pe[r * 512 + j] = std::sin(a);
          pe[r * 512 + j + 1] = std::cos(a);
        }
      }
      pos = Linear(p, name + ".linear_pos", pe, 512, 512, false);
    }
    auto y = ops->Attend(q, s.kv, pos, u, b);
    int keep = low ? prompt / 2 : prompt, tail = low ? 50 : 100;
    if (keys > keep + tail)
      s.kv.erase(s.kv.begin() + keep * 1024, s.kv.end() - tail * 1024);
    return Linear(p, name + (p == enc ? ".linear_out" : ".proj"), y, 512, 512);
  }

  Vec Encode(const Piece& piece) {
    Vec x = model.Embed(piece.codes);
    for (int level = 0; level < 2; ++level) {
      string prefix = level ? "up_" : "";
      if (level)
        x = Cached(enc, "up_layer.conv", Repeat(x, 512, 2), up);
      x = Linear(enc, prefix + "embed.out.0", x, 512, 512);
      x = Norm(enc, prefix + "embed.out.1", x);
      for (float& a : x)
        a *= std::sqrt(512.F);
      if (!level) {
        if (piece.last)
          x.resize(x.size() + 3 * 512);
        auto a = Conv(enc, "pre_lookahead_layer.conv1", x, 512, 512, 4, 0);
        Leaky(a);
        x.resize(a.size());
        Add(x, Cached(enc, "pre_lookahead_layer.conv2", a, look));
      }
      for (int l = 0; l < (level ? 4 : 6); ++l) {
        auto name = prefix + "encoders." + to_string(l);
        auto a = Norm(enc, name + ".norm_mha", x, 512, 1e-12F);
        Add(x, Attention(enc, name + ".self_attn", a, encoder[level * 6 + l],
                         !level));
        a = Norm(enc, name + ".norm_ff", x, 512, 1e-12F);
        a = Silu(Linear(enc, name + ".feed_forward.w_1", a, 512, 2048));
        Add(x, Linear(enc, name + ".feed_forward.w_2", a, 2048, 512));
      }
    }
    x = Norm(enc, "after_norm", x);
    Save("encoder", x);
    return Linear(Part::kExtra, "encoder_proj", x, 512, 80);
  }

  Vec TimeEmbedding(float t) {
    Vec x(256);
    for (int i = 0; i < 128; ++i) {
      float a = t * 1000 * std::exp(-std::log(10000.F) * i / 128);
      x[i] = std::cos(a);
      x[128 + i] = std::sin(a);
    }
    x = Silu(Linear(dit, "estimator.t_embedder.mlp.0", x, 256, 512));
    return Silu(Linear(dit, "estimator.t_embedder.mlp.2", x, 512, 512));
  }

  Vec Field(View input, int step, float t) {
    Vec x = Linear(dit, "estimator.in_proj", input, 320, 512);
    auto time = TimeEmbedding(t);
    for (int i = 0; i < 16; ++i) {
      string name = "estimator.blocks." + to_string(i);
      Vec params =
          Linear(dit, name + ".adaLN_modulation.1", time, 512, 9 * 512);
      View mod(params);
      auto a = Modulate(x, mod);
      Vec result;
      const auto n = x.size() / 2;
      for (int branch = 0; branch < 2; ++branch) {
        auto& s = flow[(step * 2 + branch) * 16 + i];
        Append(result, Attention(dit, name + ".attn",
                                 View(a).subspan(n * branch, n), s));
      }
      Add(x, result, mod.subspan(2 * 512));
      a = Modulate(x, mod.subspan(6 * 512));
      result.clear();
      for (int branch = 0; branch < 2; ++branch) {
        auto& s = flow[(step * 2 + branch) * 16 + i];
        string stem = name + ".conv.block.";
        auto b =
            Cached(dit, stem + "1", View(a).subspan(n * branch, n), s.first);
        b = Norm(dit, stem + "3", b);
        for (auto& f : b)
          f *= std::tanh(std::log1p(std::exp(f)));
        Append(result, Cached(dit, stem + "6", b, s.second));
      }
      Add(x, result, mod.subspan(8 * 512));
      a = Modulate(x, mod.subspan(3 * 512));
      a = Linear(dit, name + ".mlp.fc1", a, 512, 2048);
      for (auto& f : a)
        f = .5F * f *
            (1 + std::tanh(std::sqrt(2.F / pi) * (f + .044715F * f * f * f)));
      Add(x, Linear(dit, name + ".mlp.fc2", a, 2048, 512),
          mod.subspan(5 * 512));
    }
    auto mod = Linear(dit, "estimator.final_layer.adaLN_modulation.1", time,
                      512, 1024);
    return Linear(dit, "estimator.final_layer.linear", Modulate(x, mod), 512,
                  80);
  }

  Vec Solve(View mu, View noise) {
    int frames = int(mu.size() / 80);
    int start = int(flow[0].kv.size() / 1024);
    Vec x(mu.size()), packed(2 * frames * 320);
    if (!noise.empty() && noise.size() != mu.size())
      throw std::runtime_error("Wrong flow noise shape.");
    for (int r = 0; r < frames; ++r) {
      for (int c = 0; c < 80; ++c)
        x[80 * r + c] =
            noise.empty() ? normal[30000 * c + start + r] : noise[80 * r + c];
      std::copy_n(mu.data() + r * 80, 80, packed.data() + r * 320 + 80);
      std::copy_n(speaker.data(), 80, packed.data() + r * 320 + 160);
    }
    auto times = Times(steps);
    Save("time", times);
    Save("noise", x);
    float t = 0;
    for (int step = 0; step < steps; ++step) {
      for (int j = 0; j < frames * 2; ++j)
        std::copy_n(x.data() + (j % frames) * 80, 80, packed.data() + 320 * j);
      if (!step)
        Save("flow_input", packed);
      auto start_step = Clock::now();
      auto field = Field(packed, step, t);
      float dt = times[step + 1] - t;
      for (std::size_t j = 0; j < x.size(); ++j) {
        field[j] = 1.7F * field[j] - .7F * field[j + x.size()];
        x[j] += dt * field[j];
      }
      t += dt;
      Mark("flow_step_" + to_string(step + 1), start_step);
      if (step == 0 || step == 4 || step + 1 == steps) {
        Save("field" + to_string(step + 1), View(field).first(x.size()));
        Save("state" + to_string(step + 1), x);
      }
    }
    Save("mel", x);
    return x;
  }

  // The bounded predictor promotes the convolution chain to double.
  Vec Pitch(View features, bool final) {
    std::vector<double> x(features.begin(), features.end());
    int rows = int(x.size() / 80) - (final ? 0 : 3);
    for (int l = 0; l < 5; ++l) {
      string stem = "f0_predictor.condnet." + to_string(l * 2);
      int in = l ? 512 : 80, k = l ? 3 : 4;
      auto w = model.Tensor(voc, stem + ".weight", k * in * 512);
      auto b = model.Tensor(voc, stem + ".bias", 512);
      auto cols = Columns<double>(x, in, rows, k, l ? 2 : 0, 1, 1);
      x.resize(rows * 512);
      for (int r = 0; r < rows; ++r)
        for (int c = 0; c < 512; ++c) {
          double a = b[c];
          for (int i = 0; i < k * in; ++i)
            a += cols[r * k * in + i] * w[c * k * in + i];
          x[r * 512 + c] = a < 0 ? std::expm1(a) : a;
        }
    }
    auto w = model.Tensor(voc, "f0_predictor.classifier.weight", 512);
    auto b = model.Tensor(voc, "f0_predictor.classifier.bias", 1);
    Vec y(rows);
    for (int r = 0; r < rows; ++r) {
      double a = b[0];
      for (int c = 0; c < 512; ++c)
        a += w[c] * x[r * 512 + c];
      y[r] = float(std::abs(a));
    }
    return y;
  }

  void Excite(View pitch, View noise) {
    auto w = model.Tensor(voc, "m_source.l_linear.weight", bins);
    auto b = model.Tensor(voc, "m_source.l_linear.bias", 1);
    if (trace)
      Append(trace->stages["pitch"], pitch);
    for (float f0 : pitch) {
      float sine[bins];
      for (int h = 0; h < bins; ++h) {
        float inc = std::fmod(f0 * (h + 1) / 24000.F, 1.F);
        phase[h] = std::fmod(phase[h] + double(inc) * hop, 1.);
        sine[h] = f0 > 10
                      ? .1F * float(std::sin(phase[h] * 2 * std::numbers::pi))
                      : 0;
      }
      float amplitude = f0 > 10 ? .003F : .1F / 3;
      for (int j = 0; j < hop; ++j) {
        std::size_t row = (std::size_t(generated) * hop + j) % (300 * 24000);
        if (noise.empty())
          while (uniform.size() < (row + 1) * bins)
            uniform.push_back(draw(random));
        View table = noise.empty() ? View(uniform) : noise;
        if (table.size() < (row + 1) * bins)
          throw std::runtime_error("Short source noise.");
        float y = b[0];
        for (int h = 0; h < bins; ++h)
          y += w[h] * (sine[h] + amplitude * table[row * bins + h]);
        source.push_back(std::tanh(y));
      }
      ++generated;
    }
    if (trace)
      Append(trace->stages["source"], View(source).last(pitch.size() * hop));
  }

  Vec Residual(const string& name, Vec x, int channels, int kernel) {
    for (int j = 0; j < 3; ++j) {
      Vec a = x;
      for (int pair = 1; pair <= 2; ++pair) {
        string suffix = to_string(pair) + "." + to_string(j);
        auto alpha = model.Tensor(
            voc, name + ".activations" + suffix + ".alpha", channels);
        for (std::size_t i = 0; i < a.size(); ++i) {
          float f = alpha[i % channels], s = std::sin(a[i] * f);
          a[i] += s * s / (f + 1e-9F);
        }
        int d = pair == 1 ? 2 * j + 1 : 1;
        a = Conv(voc, name + ".convs" + suffix, a, channels, channels, kernel,
                 (kernel - 1) * d, d);
      }
      Add(x, a);
    }
    return x;
  }

  Vec Decode(View features, bool final) {
    auto tic = Clock::now();
    auto stft = transform.Forward(source);
    Mark("source_stft", tic);
    auto x =
        Conv(voc, "conv_pre", features, 80, 512, 5, 0, 1, 1, final ? 4 : 0);
    if (!final)
      stft.resize(stft.size() - (hop / shift) * 4 * 2 * bins);
    constexpr int rates[] = {8, 5, 3}, kernels[] = {16, 11, 7},
                  down[] = {15, 3, 1};
    constexpr int widths[] = {3, 7, 11};
    for (int stage = 0; stage < 3; ++stage) {
      int ch = 256 >> stage, k = kernels[stage], stride = down[stage];
      string id = to_string(stage);
      Leaky(x, .1F);
      x = Conv(voc, "ups." + id, Repeat(x, ch * 2, rates[stage]), ch * 2, ch, k,
               k - 1);
      if (stage == 2) {
        Vec reflected(x.begin() + ch, x.begin() + 2 * ch);
        Append(reflected, x);
        x.swap(reflected);
      }
      auto side = Conv(voc, "source_downs." + id, stft, 18, ch,
                       stage == 2 ? 1 : 2 * stride, stride - 1, 1, stride);
      Add(x, Residual("source_resblocks." + id, std::move(side), ch,
                      stage == 2 ? 11 : 7));
      Vec sum(x.size());
      for (int j = 0; j < 3; ++j)
        Add(sum, Residual("resblocks." + to_string(3 * stage + j), x, ch,
                          widths[j]));
      for (float& f : sum)
        f /= 3;
      x.swap(sum);
    }
    Leaky(x);
    x = Conv(voc, "conv_post", x, 64, 18, 7, 6);
    Mark("vocoder_convolutions", tic);
    for (std::size_t j = 0; j < x.size(); j += 2 * bins)
      for (int k = 0; k < bins; ++k) {
        float mag = std::min(std::exp(x[j + k]), 100.F);
        float a = std::sin(x[j + k + bins]);
        x[j + k] = mag * std::cos(a);
        x[j + k + bins] = mag * std::sin(a);
      }
    auto pcm = transform.Inverse(x);
    if (!final)
      pcm.resize(pcm.size() - hop);
    for (float& f : pcm)
      f = std::clamp(f, -.99F, .99F);
    Mark("inverse", tic);
    return pcm;
  }

  void Process(bool final, View noise, Vec& pcm) {
    int received = offset + int(mels.size() / 80);
    int next_source = std::max(0, received - (final ? 0 : 3));
    if (next_source > generated) {
      int start = std::max(0, generated - 8);
      auto tic = Clock::now();
      auto pitch = Pitch(View(mels).subspan((start - offset) * 80), final);
      Mark("pitch", tic);
      Excite(View(pitch).subspan(generated - start), noise);
      Mark("source", tic);
    }
    int next_pcm = std::max(0, generated - (final ? 0 : 5));
    if (next_pcm > emitted) {
      auto decoded = Decode(View(mels).first((generated - offset) * 80), final);
      AppendFresh(pcm, decoded, emitted - offset, next_pcm - emitted);
      emitted = next_pcm;
    }
    int trim = std::max(0, emitted - history) - offset;
    mels.erase(mels.begin(), mels.begin() + trim * 80);
    source.erase(source.begin(), source.begin() + trim * hop);
    offset += trim;
  }

  Vec Render(const Piece& piece, SoundTrace* record, View noise, View table) {
    if (device) {
      Vec pcm;
      device->Render(piece, record, noise, table, pcm);
      return pcm;
    }
    if (closed)
      throw std::runtime_error("Sound stream already closed.");
    if (!piece.last && piece.codes.size() <= 3)
      throw std::runtime_error(
          "Nonfinal sound piece needs three lookahead codes.");
    if (piece.codes.size() > 30000 / 2)
      throw std::runtime_error("Sound piece exceeds noise capacity.");
    int fresh = int(piece.codes.size()) - (piece.last ? 0 : 3);
    if (2 * fresh + int(flow[0].kv.size() / 1024) > max_keys)
      throw std::runtime_error(
          "Sound piece exceeds estimator attention buffer.");
    trace = record;
    if (trace)
      *trace = {};
    auto begin = Clock::now(), tic = begin;
    Vec mel, pcm;
    if (fresh) {
      auto mu = Encode(piece);
      Mark("encoder", tic);
      mel = Solve(mu, noise);
      Mark("flow_all", tic);
    }
    for (std::size_t i = 0; i < mel.size(); i += 16 * 80) {
      Append(mels, View(mel).subspan(
                       i, std::min<std::size_t>(16 * 80, mel.size() - i)));
      Process(false, table, pcm);
    }
    if (piece.last)
      Process(true, table, pcm);
    if (first && !pcm.empty()) {
      if (!piece.last)
        pcm.insert(pcm.begin(), delay * hop, 0.F);
      first = false;
    }
    closed = piece.last;
    Mark("vocoder_all", tic);
    Save("samples", pcm);
    Mark("render", begin);
    return pcm;
  }
};

SoundStream::SoundStream(const Token2Wav& w, bool gpu, std::uint32_t seed)
    : impl_(std::make_unique<Impl>(w, gpu, seed)) {}
SoundStream::~SoundStream() = default;
std::vector<float> SoundStream::Render(const Piece& p, SoundTrace* record,
                                       View flow_noise, View source_noise) {
  return impl_->Render(p, record, flow_noise, source_noise);
}
void SoundStream::RenderInto(const Piece& piece, Vec& output, View noise,
                             View table) {
  if (impl_->device)
    impl_->device->Render(piece, nullptr, noise, table, output);
  else
    output = impl_->Render(piece, nullptr, noise, table);
}
}  // namespace superroc::models::minicpmo::speech
