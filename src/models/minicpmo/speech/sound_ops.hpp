#pragma once
#include "src/models/minicpmo/speech/sound_math.hpp"
#include "src/models/minicpmo/speech/token2wav.hpp"

namespace superroc::models::minicpmo::speech::sound {
struct Ops {
  virtual ~Ops() = default;
  virtual Vec Multiply(View x, View w, int in, int out, View bias) {
    int rows = int(x.size() / in);
    Vec y(rows * out);
    for (int t = 0; t < rows; ++t)
      for (int j = 0; j < out; ++j) {
        float sum = 0;
        for (int k = 0; k < in; ++k)
          sum += x[t * in + k] * w[j * in + k];
        y[t * out + j] = sum + (bias.empty() ? 0 : bias[j]);
      }
    return y;
  }

  virtual Vec Convolve(View x, View w, View bias, int in, int rows, int k,
                       int left, int dilation, int stride) {
    auto cols = Columns<float>(x, in, rows, k, left, dilation, stride);
    return Multiply(cols, w, in * k, int(bias.size()), bias);
  }

  // K/V are interleaved by time then head. Relative position rows descend.
  virtual Vec Attend(View q, View kv, View pos, View u, View v) {
    int rows = int(q.size() / 512), keys = int(kv.size() / 1024);
    Vec y(q.size()), scores(keys);
    for (int t = 0; t < rows; ++t)
      for (int h = 0; h < 512; h += 64) {
        for (int j = 0; j < keys; ++j) {
          float a = 0, b = 0;
          for (int d = h; d < h + 64; ++d) {
            float z = q[t * 512 + d];
            a += (z + (u.empty() ? 0 : u[d])) * kv[j * 1024 + 2 * h + d - h];
            if (!pos.empty())
              b += (z + v[d]) * pos[(rows - 1 - t + j) * 512 + d];
          }
          scores[j] = (a + b) / 8;
        }
        float high = *std::max_element(scores.begin(), scores.end()), total = 0;
        for (float& s : scores)
          total += (s = std::exp(s - high));
        for (int j = 0; j < keys; ++j)
          for (int d = 0; d < 64; ++d)
            y[t * 512 + h + d] +=
                scores[j] / total * kv[j * 1024 + 2 * h + 64 + d];
      }
    return y;
  }
};
struct DeviceStream {
  virtual ~DeviceStream() = default;
  virtual void Render(const Piece&, SoundTrace*, View, View, Vec&) = 0;
};
struct DeviceModel {
  virtual ~DeviceModel() = default;
  virtual std::unique_ptr<DeviceStream> Start(unsigned seed) const = 0;
};
std::shared_ptr<DeviceModel> Upload(const Token2Wav&);
}  // namespace superroc::models::minicpmo::speech::sound
