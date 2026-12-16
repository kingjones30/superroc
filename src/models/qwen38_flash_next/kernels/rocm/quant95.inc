// Preserve the same floating-point expression as both reference kernels.
// Only the final assembly of four integer bytes changes.
__device__ __forceinline__ int Round95(float value, float inv) {
  return static_cast<int>(roundf(value * inv));
}

__device__ __forceinline__ unsigned Word95(const float4 n, float inv) {
  const unsigned x = Round95(n.x, inv), y = Round95(n.y, inv);
  const unsigned z = Round95(n.z, inv), w = Round95(n.w, inv);
  const auto lo = __builtin_amdgcn_perm(y, x, 0x04000400);
  const auto hi = __builtin_amdgcn_perm(w, z, 0x04000400);
  return __builtin_amdgcn_perm(hi, lo, 0x05040100);
}

// Operator only. Exercise every half-step and both signed zeros.
__global__ void EdgeKernel95(const float4* x, unsigned* out, unsigned count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) out[i] = Word95(x[i], 1.f);
}

// Separate opt-ins for the vector and MoE combines. Require a single digit.
unsigned Mode95(const char* key) {
  const char* v = std::getenv(key);
  return v && *v >= '1' && *v <= '3' && !v[1] ? unsigned(*v - '0') : 0u;
}

// Compare native and packed conversions with non-unit reciprocals.
// Track the rejected bias implementation separately for diagnosis.
__global__ void ScaledKernel96(const float4* x, const float* inv,
                                unsigned* packed, unsigned* native,
                                unsigned* old, unsigned count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const auto v = x[i];
  const float d = inv[i];
  packed[i] = Word95(v,d);
  const auto byte = [](float a, float scale) {
    return static_cast<unsigned>(static_cast<std::uint8_t>(
        static_cast<std::int8_t>(roundf(a * scale))));
  };
  native[i] = byte(v.x,d) | (byte(v.y,d) << 8) |
              (byte(v.z,d) << 16) | (byte(v.w,d) << 24);
  const auto previous = [](float a, float scale) {
    const float value = __fmul_rn(a,scale);
    const unsigned bits = __builtin_bit_cast(unsigned,value);
    const float adj = __builtin_bit_cast(float,(bits & 0x80000000u) | 0x3effffffu);
    return static_cast<unsigned>(static_cast<int>(__fadd_rn(value,adj))) & 255u;
  };
  old[i] = previous(v.x,d) | (previous(v.y,d) << 8) |
           (previous(v.z,d) << 16) | (previous(v.w,d) << 24);
}
