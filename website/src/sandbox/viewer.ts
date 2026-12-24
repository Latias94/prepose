export interface Frame {
  xyz: Float32Array;
  reference: Float32Array | null;
  sphere: Float32Array | null;
  errors: Float32Array;
  root: Float32Array;
  joint: number;
}
interface Point {
  x: number;
  y: number;
  z: number;
  scale: number;
}
const stops = [
  [100, 231, 250],
  [147, 134, 255],
  [255, 173, 99],
  [255, 83, 115],
];
function heat(value: number) {
  const t = Math.min(1, value) * 3,
    i = Math.min(2, Math.floor(t));
  const color = stops[i].map((a, c) => Math.round(a + (stops[i + 1][c] - a) * (t - i)));
  return `rgb(${color.join(',')})`;
}

export function viewer(canvas: HTMLCanvasElement, inspect: (id: number, pin: boolean) => void) {
  const ctx = canvas.getContext('2d')!;
  let yaw = -0.77,
    pitch = 0.13,
    zoom = 1,
    width = 0,
    height = 0;
  let points: Point[] = [];
  let drag: { x: number; y: number; yaw: number; pitch: number } | undefined;

  function nearest(e: PointerEvent) {
    const rect = canvas.getBoundingClientRect();
    let best = 16,
      index = -1;
    points.forEach(({ x, y }, i) => {
      const dist = Math.hypot(x - e.clientX + rect.left, y - e.clientY + rect.top);
      if (dist < best) {
        best = dist;
        index = i;
      }
    });
    return index;
  }
  canvas.onpointerdown = (e) => {
    canvas.setPointerCapture(e.pointerId);
    drag = { x: e.clientX, y: e.clientY, yaw, pitch };
  };
  canvas.onpointermove = (e) => {
    if (drag) {
      yaw = drag.yaw + (e.clientX - drag.x) * 0.009;
      pitch = Math.max(-0.8, Math.min(1.35, drag.pitch + (e.clientY - drag.y) * 0.006));
    } else {
      const hover = nearest(e);
      canvas.style.cursor = hover < 0 ? 'grab' : 'pointer';
      inspect(hover, false);
    }
  };
  canvas.onpointerup = (e) => {
    if (drag && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) < 5) inspect(nearest(e), true);
    drag = undefined;
  };
  canvas.onpointercancel = () => {
    drag = undefined;
  };
  canvas.onpointerleave = () => {
    inspect(-1, false);
  };
  canvas.onwheel = (e) => {
    e.preventDefault();
    zoom = Math.min(3, Math.max(0.45, zoom * Math.exp(-e.deltaY * 0.001)));
  };
  canvas.onkeydown = (e) => {
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') yaw += e.key === 'ArrowLeft' ? -0.1 : 0.1;
    else if (e.key === 'ArrowUp' || e.key === 'ArrowDown')
      pitch = Math.max(-0.8, Math.min(1.35, pitch + (e.key === 'ArrowUp' ? 0.05 : -0.05)));
    else return;
    e.preventDefault();
  };
  document.querySelector<HTMLButtonElement>('#reset')!.onclick = () => {
    yaw = -0.77;
    pitch = 0.13;
    zoom = 1;
  };
  const resize = new ResizeObserver(() => {
    width = canvas.clientWidth;
    height = canvas.clientHeight;
    const ratio = Math.min(devicePixelRatio, 2);
    canvas.width = width * ratio;
    canvas.height = height * ratio;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  });
  resize.observe(canvas);

  function line(a: Point, b: Point, color: string, size = 1) {
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.strokeStyle = color;
    ctx.lineWidth = size;
    ctx.stroke();
  }
  function circle(p: Point, r: number, color: string, fill: string, stroke = 1.5) {
    ctx.beginPath();
    ctx.arc(p.x, p.y, r, 0, 2 * Math.PI);
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.strokeStyle = color;
    ctx.lineWidth = stroke;
    ctx.stroke();
  }
  return {
    clear() {
      points = [];
    },
    draw(frame: Frame, parents: Uint16Array, limit: number, stretch: boolean) {
    if (!width || !height) return;
    ctx.clearRect(0, 0, width, height);
    const cy = Math.cos(yaw),
      sy = Math.sin(yaw),
      cp = Math.cos(pitch),
      sp = Math.sin(pitch);
    const unit =
      zoom *
      Math.min(
        (height - (width < 600 ? 44 : 0)) /
          (frame.sphere ? (stretch ? 3.7 : 2.95) : stretch ? 2.7 : 2.25),
        width / (frame.sphere ? 3 : 1.95),
      );
    function project(x: number, y: number, z: number) {
      y -= stretch ? 1.03 : 0.9;
      const depth = sy * x + cy * z;
      const d = depth * cp + y * sp;
      const scale = (unit * 6) / Math.max(0.4, 6 - d);
      return {
        x: width / 2 + (cy * x - sy * z) * scale,
        y: height * 0.51 + (width < 600 ? 12 : 0) - (y * cp - depth * sp) * scale,
        z: d,
        scale,
      };
    }
    const joints = (values: Float32Array) =>
      Array.from(parents, (_, i) => project(values[i * 3], values[i * 3 + 1], values[i * 3 + 2]));
    // Root travel is measured in the clip's forward axis. A 25 cm grid wraps at the seam.
    ctx.save();
    ctx.globalAlpha = 0.5;
    for (let i = -20; i <= 20; i++) {
      const x = i / 4,
        z = x - (frame.root[2] % 0.25);
      line(project(x, 0, -5), project(x, 0, 5), i % 4 === 0 ? '#425783' : '#2b3c60');
      line(project(-5, 0, z), project(5, 0, z), '#344972');
    }
    ctx.restore();
    const floor = project(0, 0, 0);
    ctx.beginPath();
    ctx.ellipse(floor.x, floor.y, unit * 0.43, unit * 0.095, 0, 0, Math.PI * 2);
    ctx.fillStyle = '#05081980';
    ctx.fill();
    if (frame.sphere) {
      const [x, y, z, r] = frame.sphere,
        center = project(x, y, z);
      ctx.setLineDash([6, 5]);
      circle(center, r * center.scale, '#aaa0ffbb', '#9a88ff0b');
      ctx.setLineDash([]);
    }
    points = joints(frame.xyz);
    const order = points.map((_, i) => i).sort((i, j) => points[i].z - points[j].z);
    if (frame.reference) {
      const ref = joints(frame.reference);
      ctx.lineCap = 'round';
      for (const i of order) if (i) line(ref[parents[i]], ref[i], '#e2dcff59', i >= 24 ? 5 : 13);
      ctx.lineCap = 'butt';
    }
    for (const i of order) {
      const p = points[i],
        a = points[parents[i]];
      const color = limit ? heat(frame.errors[i] / limit) : '#72dfff';
      if (a) {
        const dx = p.x - a.x,
          dy = p.y - a.y,
          len = Math.hypot(dx, dy);
        const w = Math.min(i >= 24 ? 3 : 9, p.scale * 0.04, len * 0.115);
        ctx.save();
        ctx.translate(a.x, a.y);
        ctx.rotate(Math.atan2(dy, dx));
        ctx.beginPath();
        ctx.moveTo(0, 0);
        ctx.lineTo(len * 0.26, -w);
        ctx.lineTo(len, 0);
        ctx.lineTo(len * 0.26, w);
        ctx.closePath();
        ctx.fillStyle = '#17243d';
        ctx.fill();
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.4;
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(0, 0);
        ctx.lineTo(len * 0.26, -w);
        ctx.lineTo(len, 0);
        ctx.fillStyle = color;
        ctx.fill();
        ctx.restore();
      }
      circle(
        p,
        i >= 24 ? 1.65 : Math.max(3, Math.min(6, p.scale * 0.027)),
        color,
        '#0c172f',
        i >= 24 ? 1 : 2,
      );
    }
    // Show the extent of the head around the terminal spine joint.
    const head = points[5];
    circle(head, head.scale * 0.104, '#a0dafa', '#15294994');
    const focus = points[frame.joint];
    if (focus) {
      circle(focus, 11, '#fff', '#cedcff35');
      ctx.fillStyle = '#eef2ff';
      ctx.font = '12px monospace';
      ctx.fillText(`#${frame.joint}`, focus.x + 16, focus.y - 10);
    }
    },
  };
}
