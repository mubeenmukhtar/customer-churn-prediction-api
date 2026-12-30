const canvas = document.getElementById("higgsCanvas");
const stage = canvas.parentElement;

function higgsHeight(r, t) {
  const potential = -1.45 * r * r + 0.58 * r * r * r * r;
  const ripple = 0.08 * Math.sin(r * 3.8 - t * 1.4);
  return potential * 0.95 + ripple + 0.55;
}

function runFallback2D() {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const rings = 20;
  const segs = 48;
  let targetX = 0;
  let targetY = 0;
  let curX = 0;
  let curY = 0;

  stage.addEventListener("pointermove", (e) => {
    const rect = stage.getBoundingClientRect();
    targetX = ((e.clientX - rect.left) / rect.width - 0.5) * 0.45;
    targetY = ((e.clientY - rect.top) / rect.height - 0.5) * 0.3;
  });
  stage.addEventListener("pointerleave", () => { targetX = 0; targetY = 0; });

  function project(x, y, z, w, h, rotY, rotX) {
    const cosY = Math.cos(rotY), sinY = Math.sin(rotY);
    const x1 = x * cosY - z * sinY;
    const z1 = x * sinY + z * cosY;
    const cosX = Math.cos(rotX), sinX = Math.sin(rotX);
    const y2 = y * cosX - z1 * sinX;
    const z2 = y * sinX + z1 * cosX;
    const dist = 6.2;
    const scale = (Math.min(w, h) * 0.84) / (dist + z2);
    return [w * 0.5 + x1 * scale, h * 0.50 - y2 * scale];
  }

  function render(now) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = stage.clientWidth || 500;
    const h = stage.clientHeight || 380;
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const t = now * 0.001;
    curX += (targetX - curX) * 0.06;
    curY += (targetY - curY) * 0.06;
    const rotY = t * 0.14 + curX;
    const rotX = 0.52 + curY;

    ctx.strokeStyle = "rgba(29, 78, 216, 0.42)";
    ctx.lineWidth = 0.9;
    for (let i = 1; i <= rings; i++) {
      const r = (i / rings) * 1.65;
      ctx.beginPath();
      for (let j = 0; j <= segs; j++) {
        const theta = (j / segs) * Math.PI * 2;
        const px = Math.cos(theta) * r * 1.05;
        const pz = Math.sin(theta) * r * 1.05;
        const py = higgsHeight(r, t);
        const [sx, sy] = project(px, py, pz, w, h, rotY, rotX);
        if (j === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.stroke();
    }

    ctx.strokeStyle = "rgba(185, 28, 28, 0.22)";
    ctx.lineWidth = 0.7;
    for (let j = 0; j < segs; j += 3) {
      const theta = (j / segs) * Math.PI * 2;
      ctx.beginPath();
      for (let i = 0; i <= rings; i++) {
        const r = (i / rings) * 1.65;
        const px = Math.cos(theta) * r * 1.05;
        const pz = Math.sin(theta) * r * 1.05;
        const py = higgsHeight(r, t);
        const [sx, sy] = project(px, py, pz, w, h, rotY, rotX);
        if (i === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.stroke();
    }

    requestAnimationFrame(render);
  }
  requestAnimationFrame(render);
}

async function initThreeHiggsField() {
  const THREE = await import("https://cdn.jsdelivr.net/npm/three@0.169.0/build/three.module.min.js");
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(0x000000, 0);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 100);
  camera.position.set(0, 2.55, 6.2);
  camera.lookAt(0, 0.05, 0);

  const group = new THREE.Group();
  scene.add(group);

  const rings = 22;
  const segs = 56;
  const maxR = 1.65;
  const scaleXZ = 1.05;

  const lineVertices = [];
  const lineMeta = [];
  const pointVertices = [];
  const pointMeta = [];

  function pushLine(r1, th1, r2, th2) {
    lineVertices.push(0, 0, 0, 0, 0, 0);
    lineMeta.push({ r: r1, th: th1 }, { r: r2, th: th2 });
  }

  // Concentric potential rings
  for (let i = 1; i <= rings; i++) {
    const r = (i / rings) * maxR;
    for (let j = 0; j < segs; j++) {
      const th1 = (j / segs) * Math.PI * 2;
      const th2 = ((j + 1) / segs) * Math.PI * 2;
      pushLine(r, th1, r, th2);
      if (i % 2 === 0 && j % 2 === 0) {
        pointVertices.push(0, 0, 0);
        pointMeta.push({ r, th: th1 });
      }
    }
  }

  // Radial field lines
  for (let j = 0; j < segs; j += 4) {
    const th = (j / segs) * Math.PI * 2;
    for (let i = 0; i < rings; i++) {
      const r1 = (i / rings) * maxR;
      const r2 = ((i + 1) / rings) * maxR;
      pushLine(r1, th, r2, th);
    }
  }

  const lineGeo = new THREE.BufferGeometry();
  const linePos = new Float32Array(lineVertices);
  lineGeo.setAttribute("position", new THREE.BufferAttribute(linePos, 3));
  const lineMat = new THREE.LineBasicMaterial({
    color: 0x1d4ed8,
    transparent: true,
    opacity: 0.36,
  });
  group.add(new THREE.LineSegments(lineGeo, lineMat));

  const pointGeo = new THREE.BufferGeometry();
  const pointPos = new Float32Array(pointVertices);
  pointGeo.setAttribute("position", new THREE.BufferAttribute(pointPos, 3));
  const pointMat = new THREE.PointsMaterial({
    color: 0xb91c1c,
    size: 0.04,
    transparent: true,
    opacity: 0.72,
  });
  group.add(new THREE.Points(pointGeo, pointMat));

  let targetX = 0;
  let targetY = 0;
  stage.addEventListener("pointermove", (e) => {
    const rect = stage.getBoundingClientRect();
    targetX = ((e.clientX - rect.left) / rect.width - 0.5) * 0.55;
    targetY = ((e.clientY - rect.top) / rect.height - 0.5) * 0.32;
  });
  stage.addEventListener("pointerleave", () => { targetX = 0; targetY = 0; });

  function resize() {
    const w = stage.clientWidth || 500;
    const h = stage.clientHeight || 380;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  window.addEventListener("resize", resize);
  resize();

  function updateField(t) {
    for (let k = 0; k < lineMeta.length; k++) {
      const { r, th } = lineMeta[k];
      const base = k * 3;
      linePos[base] = Math.cos(th) * r * scaleXZ;
      linePos[base + 1] = higgsHeight(r, t);
      linePos[base + 2] = Math.sin(th) * r * scaleXZ;
    }
    lineGeo.attributes.position.needsUpdate = true;

    for (let k = 0; k < pointMeta.length; k++) {
      const { r, th } = pointMeta[k];
      const base = k * 3;
      pointPos[base] = Math.cos(th) * r * scaleXZ;
      pointPos[base + 1] = higgsHeight(r, t);
      pointPos[base + 2] = Math.sin(th) * r * scaleXZ;
    }
    pointGeo.attributes.position.needsUpdate = true;
  }

  updateField(0);
  function animate(now) {
    const t = now * 0.001;
    updateField(t);
    group.rotation.y += ((t * 0.14 + targetX) - group.rotation.y) * 0.06;
    group.rotation.x += ((0.18 + targetY) - group.rotation.x) * 0.06;
    renderer.render(scene, camera);
    requestAnimationFrame(animate);
  }
  requestAnimationFrame(animate);
}

initThreeHiggsField().catch(() => {
  runFallback2D();
});
