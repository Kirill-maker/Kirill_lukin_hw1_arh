#ifdef F
__kernel void map(const __global T *x, __global T *out, const unsigned n) {
  const size_t id = get_global_id(0);
  if (id < n)
    out[id] = F(x[id]);
}
#endif

#ifdef OP
__kernel void map2(const __global T *a, const __global T *b, __global T *out,
                   const unsigned n) {
  const size_t id = get_global_id(0);
  if (id < n)
    out[id] = OP(a[id], b[id]);
}
#endif
