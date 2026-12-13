# Single-signal comparison on a fresh wave problem

Seal the code and this protocol before opening the new input. The challenge manifest SHA-256 is `6742bd66bb3ca41ba1777c75e8a077e44a325790b5fb95b2a331078ae9f9409d`. Use an integer heterogeneous 2D graph, positive mass 512, spectral enclosure $[512,2048]$ before multiplying by 65536 and two near-dependent sources. The full steps are $2h=1/32$, $N=1024$. All arms return both real or complex displacement and velocity arrays. Each query must cover $10^{-6}$ relative physical energy error on every prefix, with exact zero starts. Use orders 1 and $7/13$ on all four histories. They include a complex chirp, a late amplitude jump and a staircase.

## Arms

1. **slab** uses the frozen C85 nested tables and computes both fields.
2. **scalar** stores a common combination $v+\sigma u$ during synthesis and recovers both fields by a causal first-order filter. It adds one repeated pair to the prior C84 design, with a fresh analytic check and extra rounding reserve.
3. **cache** adds C85 two-field FFT spectra at both orders to slab.
4. **one** adds one-field spectra at both orders to scalar.
5. **scan** changes the decoder used by one to a work-linear affine scan followed by independent 16-step replays. A single CPU thread runs both variants. Dependency depth and elapsed speedup are distinct outcomes.

Keep the C85 prefix planner and the cap of two prefix calls, with direct fallback using the arm's own tables. Include setup, error checks and all dispatch, fallback, decode and full-field costs. Record refusals as failures. The common C84 pole catalog is available before use. Its search cost is excluded equally. Test the real arithmetic contract, including compiler flags, source chart, Arb enclosures and conventional BLAS operations from C84–C85. Verify against the submitted bound, not only the target.

## Metrics

Three new launches per arm in rotated order. Restrict numerical libraries to one thread. Record separate compiler wall time, setup CPU and wall time and the mean per query over two full eight-request cycles in each launch. Include first use. Exclude imports, data loading, hashing and the external reference computation. Record plan and bank array estimates separately from peak RSS. Primary costs use median launch setup and median launch mean CPU time. Report warm and compiler-inclusive wall alternatives and variations in crossover by paired launch. Both caches are charged even in per-order projections. Compare scalar with slab, one with cache, one with scalar, and scan with one and cache.

For every measured digest independently replay the outputs. On each distinct order and history, directly check slab against the recentered 192-bit Arb midpoint and integer-verified dyadic eigensystem of C84, with 320-bit retry if necessary. Check other fields by verified differences from this anchor, switching to the direct oracle if needed. If the initial control fails, start with the first successful arm. Count distinct verified histories separately from coverage including repeated calls. Do not tune on these results.
