__kernel void naive_matmul(const int M, const int N, const int K,
                           const __global T *A, const __global T *B,
                           __global T *C) {
  const int col = get_global_id(0);
  const int row = get_global_id(1);
  if (row >= M || col >= N)
    return;

  T acc = 0;
  for (int x = 0; x < K; ++x)
    acc += A[row * K + x] * B[x * N + col];
  C[row * N + col] = acc;
}

__kernel void tiled_matmul(const int M, const int N, const int K,
                           const __global T *A, const __global T *B,
                           __global T *C) {
  const int lc = get_local_id(0);
  const int lr = get_local_id(1);
  const int col = get_global_id(0);
  const int row = get_global_id(1);

  __local T Asub[TS][TS];
  __local T Bsub[TS][TS];

  T acc = 0;
  const int num_tiles = (K + TS - 1) / TS;
  for (int t = 0; t < num_tiles; ++t) {
    const int a_col = t * TS + lc;
    const int b_row = t * TS + lr;
    Asub[lr][lc] = (row < M && a_col < K) ? A[row * K + a_col] : (T)0;
    Bsub[lr][lc] = (b_row < K && col < N) ? B[b_row * N + col] : (T)0;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int x = 0; x < TS; ++x)
      acc += Asub[lr][x] * Bsub[x][lc];
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (row < M && col < N)
    C[row * N + col] = acc;
}
