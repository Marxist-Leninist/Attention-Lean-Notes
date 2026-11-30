# Exact attention: what is and is not quadratic

**Restricted result, not a general softmax breakthrough.** If there are (n) queries and (U) distinct key vectors, and keys in the same group have the same logit for each query, standard attention can use one logit per group. This is an identity, not an approximation. It does not say learned keys will repeat.

## The identity

For query q let w[g] = exp(dot(q,k[g])/sqrt(dk)), S[g] = sum of the values in its group and c[g] = number of entries in the group.

```text
softmax attention(q) = (sum_g w[g] * S[g]) / (sum_g w[g] * c[g])
```

In causal attention S and c include only the visible prefix; an empty group contributes nothing. This requires no unaccounted per-position bias, dropout or masks that give different weights within a group. Causal prefix updates take one value-vector addition and one count increment per token. Given the group IDs, grouping + all queries takes O(n U (dk+dv) + n dv) arithmetic work. Constructing IDs is not counted; distinct keys give U=n. Repeated tokens do not themselves guarantee repeated post-position-encoding keys. Physically writing out the full n-by-n attention matrix is not what this produces.

## Proof and tests

`GroupedAttention.lean` proves the distributive inner sum, its denominator counterpart, and the n*n output size of explicit enumeration. It takes equal within-group weights as a premise, and additive regrouping and normalization are explained above. It does not formalize a general lower bound, the real-exponential implementation, the floating-point kernel or the timing claim. Checked with Lean 4.33.0; print-axioms output attached.

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 verify.py` tests both formulas against dense NumPy softmax in float64. Fixed synthetic inputs, one CPU process, five timed repeats, medians; this is **not** FlashAttention. Across all cases the max absolute error was 7.33e-15. With 32 groups at n=3,072, grouped was 3.96 vs 173.00 ms unmasked and 96.37 vs 343.58 ms causal. At n=1,536 with no repeated keys it lost for both. Timing index is 100 times fastest time divided by arm time, only where exactness check passes; rank within each workload, not across different n.

## Why unrelated quadratic algorithms do not settle attention

A reduction from a hard task to attention lets a faster attention routine solve that task. To use somebody's faster task algorithm to speed up attention, you need a reduction in the other direction (or a suitable equivalence). Merely having the same quadratic scaling is not a reduction.

- [Keles et al., On The Computational Complexity of Self-Attention](https://arxiv.org/abs/2209.04881): conditional lower bounds for specified attention variants and regimes.
- [Alman and Song, Fast Attention Requires Bounded Entries](https://arxiv.org/abs/2302.13214): near-linear approximate attention for bounded entries in their regime; a conditional lower bound in a harder regime.
- [FlashAttention](https://arxiv.org/abs/2205.14135): computes exact attention with less memory traffic without removing dense pairwise arithmetic.

