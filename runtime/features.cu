// One block per 160-sample hop. The 512-point FFT, power spectrum and mel
// integration stay inside the block. Zero-padding exactly follows Engine.
namespace nano_audio {
__device__ __forceinline__ float sample(const float *audio, int n, int i) {
  if ((unsigned)i >= (unsigned)n) return 0.f;
  return i == 0 ? audio[0] : __fsub_rn(audio[i], __fmul_rn(.97f, audio[i - 1]));
}
} // namespace nano_audio

extern "C" __global__ void fft_mel(const float *input, const float *filters,
                                  float *mel, int n) {
  const float *window = input;
  const float *cosine = input + 512, *sine = input + 768;
  const float *begin = input + 1024, *end = input + 1152;
  const float *audio = input + 1280;
  __shared__ float real[512], imag[512], power[257];
  int t = threadIdx.x, base = blockIdx.x * 160;
  int reversed = __brev(t) >> 23;
  real[reversed] = nano_audio::sample(audio, n, base - 256 + t) * window[t];
  real[reversed + 1] = nano_audio::sample(audio, n, base + t) * window[t + 256];
  imag[t] = imag[t + 256] = 0.f;
  __syncthreads();
#pragma unroll
  for (int half = 1; half <= 256; half <<= 1) {
    const int j = t & (half - 1), p = 2 * t - j, q = p + half;
    const int twiddle = j * (256 / half);
    float c = cosine[twiddle], s = sine[twiddle];
    float r = c * real[q] - s * imag[q];
    float i = s * real[q] + c * imag[q];
    float a = real[p], b = imag[p];
    real[p] = a + r;
    real[q] = a - r;
    imag[p] = b + i;
    imag[q] = b - i;
    __syncthreads();
  }
  power[t] = real[t] * real[t] + imag[t] * imag[t];
  if (!t) power[256] = real[256] * real[256] + imag[256] * imag[256];
  __syncthreads();
  if (t < 128) {
    float total = 0.f;
    for (int j = (int)begin[t]; j < (int)end[t]; ++j)
      total += power[j] * filters[t * 257 + j];
    mel[blockIdx.x * 128 + t] = logf(total + 5.9604644775390625e-8f);
  }
}

// One thread per channel, traversing contiguous 128-channel frames.
// Keep the ordered sums of the original row-major NumPy reduction.
extern "C" __global__ void normalize_mel(const float *mel, W *dst, int frames,
                                         float min_sd) {
  int ch = threadIdx.x;
  float sum = 0.f, ss = 0.f;
#pragma unroll 32
  for (int t = 0; t < frames; ++t) sum += mel[t * 128 + ch];
  float mean = sum / frames;
#pragma unroll 32
  for (int t = 0; t < frames; ++t) {
    float x = mel[t * 128 + ch] - mean;
    ss += __fmul_rn(x, x);
  }
  float sd = sqrtf(ss / (frames - 1)) + 1.e-5f;
  // Low-variance bands in a sustained noise floor otherwise receive the
  // same weight as bands with strong speech modulation.
  sd = fmaxf(sd, min_sd);
#pragma unroll 16
  for (int t = 0; t < frames; ++t) {
    int i = t * 128 + ch;
    dst[i] = savew((mel[i] - mean) / sd);
  }
}
