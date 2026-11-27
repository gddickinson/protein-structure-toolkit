// Faint rotating alpha-helix wires (C-alpha spirals, 3.6 residues per turn) in the accent colours.
// Cheap: ~10 frames/s, a few hundred line segments; off under prefers-reduced-motion and while the tab is hidden.
export function background(canvas) {
  if (!canvas || matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  const g = canvas.getContext('2d');
  const fit = () => { canvas.width = innerWidth; canvas.height = innerHeight; };
  fit(); addEventListener('resize', fit);
  const css = getComputedStyle(document.documentElement);
  const cols = ['--accent', '--accent2', '--accent3'].map(v => css.getPropertyValue(v).trim() || '#7aa8ff');
  const helices = Array.from({ length: 7 }, (_, i) => ({ x: (i + 0.5) / 7 + (Math.random() - 0.5) * 0.06,
    y: Math.random(), tilt: (Math.random() - 0.5) * 0.9, n: 22 + Math.floor(Math.random() * 14), c: cols[i % 3],
    v: 0.00025 + Math.random() * 0.0003, p: Math.random() * 6.28 }));
  let last = 0;
  const tick = t => {
    requestAnimationFrame(tick);
    if (document.hidden || t - last < 100) return;
    last = t;
    g.clearRect(0, 0, canvas.width, canvas.height);
    const R = Math.min(canvas.width, canvas.height) * 0.018, rise = R * 0.68;
    for (const h of helices) {
      const cx = h.x * canvas.width, cy = h.y * canvas.height, ca = Math.cos(h.tilt), sa = Math.sin(h.tilt);
      let prev = null;
      for (let k = 0; k < h.n; k++) {
        const th = k * 1.745 + h.p + t * h.v, along = (k - h.n / 2) * rise;
        const lx = R * Math.cos(th), depth = Math.sin(th);
        const pt = [cx + lx * ca - along * sa, cy + lx * sa + along * ca];
        if (prev) {
          g.globalAlpha = 0.18 + 0.22 * (depth + 1) / 2; g.strokeStyle = h.c; g.lineWidth = 1.6;
          g.beginPath(); g.moveTo(prev[0], prev[1]); g.lineTo(pt[0], pt[1]); g.stroke();
        }
        prev = pt;
      }
    }
    g.globalAlpha = 1;
  };
  requestAnimationFrame(tick);
}
