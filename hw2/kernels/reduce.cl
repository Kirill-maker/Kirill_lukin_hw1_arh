ACC_T block_reduce(ACC_T value, __local ACC_T *s) {
  const unsigned lid = get_local_id(0);
  s[lid] = value;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (unsigned stride = WG_SIZE / 2; stride > 0; stride >>= 1) {
    if (lid < stride)
      s[lid] = OP(s[lid], s[lid + stride]);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  return s[0];
}

#define REDUCE_PASS(NAME, IN_T)                                                \
  __kernel void NAME(const __global IN_T *data, __global ACC_T *partials,      \
                     const unsigned n) {                                       \
    __local ACC_T s[WG_SIZE];                                                  \
    ACC_T acc = (ACC_T)IDENTITY;                                               \
    for (unsigned i = get_global_id(0); i < n; i += get_global_size(0))        \
      acc = OP(acc, (ACC_T)data[i]);                                           \
    acc = block_reduce(acc, s);                                                \
    if (get_local_id(0) == 0)                                                  \
      partials[get_group_id(0)] = acc;                                         \
  }

REDUCE_PASS(reduce_first, T)
REDUCE_PASS(reduce_next, ACC_T)
