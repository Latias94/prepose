// One outstanding frame at a time. Cooking never blocks the canvas or input events.
async function load() {
  const module = await import('./pkg/prepose_sandbox.js');
  await module.default();
  return module.PreposeSandbox;
}
let ready;
let session;
let lastProbe = -Infinity;
self.onmessage = async ({ data }) => {
  const { type, revision, time, ignore, joint } = data;
  const send = (fields) => self.postMessage({ type, revision, ...fields });
  try {
    ready ??= load();
    const Sandbox = await ready;
    if (type === 'cook') {
      session?.free();
      session = new Sandbox(data.rig, data.precision, data.strip, ignore);
      lastProbe = -Infinity;
      send({
        parents: session.parents(),
        duration: session.duration_sec(),
        segments: session.segment_count(),
        depth: session.bfs_max_depth(),
        stripped: session.is_stripped(),
        certified: session.is_certified(),
        raw: session.raw_bytes(),
        packed: session.compressed_bytes(),
        ratio: session.compression_ratio(),
        max: session.max_error_mm(),
        p99: session.p99_error_mm(),
        rho: session.max_normalized_ratio(),
      });
    } else if (type === 'verify') {
      send({ digest: session.verify_parity_blake3(), backend: session.auto_backend() });
    } else {
      session.eval_frame(time, data.mix, data.twist, ignore);
      let micros;
      if (performance.now() - lastProbe > 550) {
        lastProbe = performance.now();
        session.benchmark_decode(time, 128);
        micros = ((performance.now() - lastProbe) * 1000) / 128;
      }
      send({
        time,
        joint,
        micros,
        local: session.sample_joint_o1(time, joint),
        xyz: session.decoded_positions(),
        reference: data.ghost ? session.reference_positions() : null,
        sphere: data.bounds ? session.segment_bound_sphere() : null,
        errors: session.per_joint_error_mm(),
        root: session.root_position(),
        weights: session.scalar_values(),
      });
    }
  } catch (error) {
    console.error(error);
    send({ failed: true });
  }
};
