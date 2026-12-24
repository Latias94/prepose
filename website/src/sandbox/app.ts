import { viewer, type Frame } from './viewer';

const byId = (id: string) => document.getElementById(id)!;
const input = (id: string) => byId(id) as HTMLInputElement;
const select = (id: string) => byId(id) as HTMLSelectElement;
const text = (id: string, value: string) => {
  if (byId(id).textContent !== value) byId(id).textContent = value;
};
const jointNames = [
  'Pelvis',
  'Spine',
  'Chest',
  'Upper chest',
  'Neck',
  'Head',
  'L clavicle',
  'L shoulder',
  'L elbow',
  'L wrist',
  'L hand',
  'R clavicle',
  'R shoulder',
  'R elbow',
  'R wrist',
  'R hand',
  'L hip',
  'L knee',
  'L ankle',
  'L toe',
  'R hip',
  'R knee',
  'R ankle',
  'R toe',
];
const rig = select('rig'),
  joint = select('joint'),
  time = input('time');
function startWorker() {
  try {
    return new Worker('/prepose/sandbox/worker.js', { type: 'module' });
  } catch (error) {
    fail();
    throw error;
  }
}
let worker: Worker;

let revision = 0,
  ready = false,
  busy = false,
  dirty = true;
let playing = !matchMedia('(prefers-reduced-motion: reduce)').matches;
let position = 0,
  duration = 0,
  previous = 0,
  limit = 0,
  selected = 0;
let parents: Uint16Array, frame: Frame | undefined;
const ignore = () => select('scale').selectedIndex === 1;
const { draw, clear: clearViewer } = viewer(document.querySelector('canvas')!, (id, pin) => {
  if (!ready || !frame || !parents || id >= parents.length) return;
  if (pin && id >= 0) joint.selectedIndex = id;
  const next = id < 0 ? joint.selectedIndex : id;
  if (next < 0 || next >= parents.length) return;
  if (!pin && next === selected) return;
  selected = next;
  dirty = true;
});
const send = (type: string, details = {}) =>
  worker.postMessage({ type, revision, ignore: ignore(), ...details });
function controls(enabled: boolean) {
  for (const id of ['play', 'jump', 'verify', 'time', 'joint']) input(id).disabled = !enabled;
}
function fail() {
  ready = false;
  controls(false);
  for (const id of ['rig', 'precision', 'strip', 'scale', 'mix', 'twist', 'heat', 'bounds', 'ghost'])
    input(id).disabled = true;
  byId('failure').hidden = false;
  byId('loading').hidden = true;
  byId('badge').classList.remove('ok');
  text('badge', 'Unavailable');
  worker?.terminate();
}
function play(run: boolean) {
  playing = run;
  byId('play').setAttribute('aria-label', run ? 'Pause' : 'Play');
  document
    .getElementById('icon')!
    .setAttribute('d', run ? 'M3 2h4v12H3zm7 0h4v12h-4z' : 'M3 1v14l11-7Z');
}
function cook() {
  revision++;
  ready = false;
  busy = false;
  frame = undefined;
  clearViewer();
  controls(false);
  byId('loading').hidden = false;
  text('loading', 'Cooking and certifying…');
  byId('badge').classList.remove('ok');
  text('badge', 'Cooking');
  text('hash', '');
  text('decode', '—');
  send('cook', {
    rig: rig.selectedIndex,
    precision: select('precision').selectedIndex,
    strip: input('strip').checked,
  });
}
const tuple = (values: Float32Array) => Array.from(values, (v) => v.toFixed(3)).join('  ');
worker = startWorker();
worker.onerror = fail;
worker.onmessage = ({ data: d }) => {
  if (d.revision !== revision) return;
  if (d.failed) {
    fail();
    return;
  }
  if (d.type === 'cook') {
    duration = d.duration;
    position %= duration;
    time.max = String(duration);
    time.value = String(position);
    parents = d.parents;
    joint.replaceChildren(
      ...Array.from(
        parents,
        (_, i) =>
          new Option(
            `${i} · ${jointNames[i] ?? (i < 54 ? 'Finger' : i < 65 ? 'Hair' : 'Cape')}`,
            String(i),
          ),
      ),
    );
    if (selected >= parents.length || selected < 0) selected = 0;
    joint.selectedIndex = selected;
    text(
      'motion',
      ['Humanoid stride', 'Athletic run', 'Crowd / cloth', 'Squash & Stretch'][rig.selectedIndex],
    );
    text(
      'metadata',
      `${parents.length} joints · ${d.segments} segments · BFS ${d.depth} · ${d.stripped ? 'Stripped' : 'Full grid'}`,
    );
    text('bytes', `${d.raw.toLocaleString('en-US')} → ${d.packed.toLocaleString('en-US')}`);
    text('ratio', d.ratio.toFixed(2));
    text('rho', d.rho.toFixed(3));
    text('max', d.max.toFixed(4));
    text('p99', d.p99.toFixed(4));
    text('badge', d.certified ? 'Certified' : 'Over budget');
    byId('badge').classList.toggle('ok', d.certified);
    // Scale to the selected preset's tightest tolerance, including contacts.
    limit = [0.01, 0.01, 0.1, 1][select('precision').selectedIndex];
    text('limit', String(limit));
    controls(true);
    ready = true;
    dirty = true;
  } else if (d.type === 'verify') {
    text(
      'hash',
      d.digest ? `Scalar4 = Auto (${d.backend})\nBLAKE3 · ${d.digest}` : 'Parity mismatch',
    );
    input('verify').disabled = false;
    byId('hash').scrollIntoView({ block: 'nearest' });
  } else {
    busy = false;
    frame = d;
    byId('loading').hidden = true;
    if (d.micros !== undefined) text('decode', d.micros.toFixed(2));
    text('clock', `${d.time.toFixed(3)} / ${duration.toFixed(2)} s`);
    if (playing) time.value = String(d.time);
    if (d.joint < 0 || d.joint >= parents.length || d.local.length < 7) return;
    text(
      'inspecting',
      d.joint === joint.selectedIndex
        ? 'Joint inspector · O(1)'
        : `Hover · #${d.joint} ${jointNames[d.joint] ?? ''}`,
    );
    text('xyz', tuple(d.local.slice(0, 3)));
    text('quat', tuple(d.local.slice(3)));
    text('error', `${d.errors[d.joint].toFixed(5)} mm`);
    d.weights.forEach((v: number, i: number) => {
      (byId(`curve${i}`) as HTMLMeterElement).value = v;
      text(`weight${i}`, v.toFixed(2));
    });
  }
};
function animate(now: number) {
  if (ready) {
    if (playing) position = (position + Math.min(0.1, (now - previous) / 1000)) % duration;
    if (!busy && (playing || dirty)) {
      busy = true;
      dirty = false;
      send('frame', {
        time: position,
        mix: +input('mix').value / 100,
        twist: +input('twist').value / 100,
        joint: selected,
        ghost: input('ghost').checked,
        bounds: input('bounds').checked,
      });
    }
    if (frame) draw(frame, parents, input('heat').checked ? limit : 0, rig.selectedIndex === 3);
  }
  previous = now;
  requestAnimationFrame(animate);
}
for (const id of ['rig', 'precision', 'strip', 'scale']) byId(id).onchange = cook;
for (const id of ['mix', 'twist', 'heat', 'bounds', 'ghost'])
  byId(id).oninput = () => {
    dirty = true;
    text('mixValue', input('mix').value + '%');
    text('twistValue', input('twist').value + '%');
    byId('legend').hidden = !input('heat').checked;
  };
joint.onchange = () => {
  selected = joint.selectedIndex;
  dirty = true;
};
byId('play').onclick = () => {
  play(!playing);
  dirty = true;
};
time.oninput = () => {
  play(false);
  position = +time.value;
  dirty = true;
};
byId('jump').onclick = () => {
  position = Math.random() * duration;
  time.value = String(position);
  dirty = true;
};
byId('verify').onclick = () => {
  input('verify').disabled = true;
  text('hash', 'Comparing pipeline outputs…');
  send('verify');
};
play(playing);
cook();
requestAnimationFrame(animate);
