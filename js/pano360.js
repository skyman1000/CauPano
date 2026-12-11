/**
 * CauPano Pure-WebGL 360° Equirectangular Viewer
 * Zero external dependencies. Supports arbitrary NPOT & POT image sizes (CLAMP_TO_EDGE + seamless shader wrap),
 * single view, split-screen curtain wipe, synchronized dual viewports, 3D-locked 90° input FOV frame,
 * smooth preset transitions, and GPU-accelerated 4-view perspective rendering.
 */

const VERT_SRC = `
attribute vec2 aPos;
varying vec2 vScreen;
void main() {
  vScreen = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}
`;

const FRAG_SRC = `
precision highp float;
varying vec2 vScreen;

uniform sampler2D uTexA;
uniform sampler2D uTexB;
uniform float uHasB;
uniform float uSplit;       // 0..1 screen X split when uHasB > 0.5
uniform float uYaw;         // radians
uniform float uPitch;       // radians
uniform float uTanHalfFov;  // tan(vfov / 2)
uniform float uAspect;      // width / height
uniform float uShowFov;     // 0 or 1: 90x90 front input frustum
uniform float uShowSeam;    // 0 or 1: +-180 deg seam guide

const float PI = 3.14159265359;
const float TWO_PI = 6.28318530718;

vec2 dirToEquirect(vec3 d) {
  float lon = atan(d.x, d.z); // -PI..PI, 0 at +Z (front)
  float lat = asin(clamp(d.y, -1.0, 1.0));
  float u = fract(0.5 + lon / TWO_PI);
  float v = clamp(0.5 - lat / PI, 0.0005, 0.9995);
  return vec2(u, v);
}

// Seamless horizontal sampling compatible with CLAMP_TO_EDGE on any NPOT texture
vec4 sampleEquirect(sampler2D tex, vec2 uv) {
  float eps = 0.0006;
  if (uv.x < eps) {
    float t = uv.x / eps;
    vec4 c0 = texture2D(tex, vec2(0.0, uv.y));
    vec4 c1 = texture2D(tex, vec2(1.0, uv.y));
    return mix(mix(c0, c1, 0.5), texture2D(tex, uv), t);
  }
  if (uv.x > 1.0 - eps) {
    float t = (1.0 - uv.x) / eps;
    vec4 c0 = texture2D(tex, vec2(0.0, uv.y));
    vec4 c1 = texture2D(tex, vec2(1.0, uv.y));
    return mix(mix(c0, c1, 0.5), texture2D(tex, uv), t);
  }
  return texture2D(tex, uv);
}

void main() {
  vec2 ndc = vScreen * 2.0 - 1.0;
  vec3 camDir = normalize(vec3(ndc.x * uAspect * uTanHalfFov, ndc.y * uTanHalfFov, 1.0));

  float cp = cos(uPitch);
  float sp = sin(uPitch);
  vec3 pDir = vec3(
    camDir.x,
    camDir.y * cp + camDir.z * sp,
    -camDir.y * sp + camDir.z * cp
  );

  float cy = cos(uYaw);
  float sy = sin(uYaw);
  vec3 worldDir = normalize(vec3(
    pDir.x * cy + pDir.z * sy,
    pDir.y,
    -pDir.x * sy + pDir.z * cy
  ));

  vec2 uv = dirToEquirect(worldDir);
  vec4 col = sampleEquirect(uTexA, uv);
  if (uHasB > 0.5 && vScreen.x > uSplit) {
    col = sampleEquirect(uTexB, uv);
  }

  // 3D-locked 90°x90° input perspective frustum boundary (centered at +Z)
  if (uShowFov > 0.5 && worldDir.z > 0.05) {
    vec2 proj = worldDir.xy / worldDir.z;
    vec2 ap = abs(proj);
    float maxC = max(ap.x, ap.y);
    float distEdge = abs(maxC - 1.0);
    float border = smoothstep(0.014, 0.004, distEdge) * step(maxC, 1.015);
    float corner = step(0.84, min(ap.x, ap.y)) * smoothstep(0.022, 0.005, distEdge) * step(maxC, 1.022);
    float along = (ap.x > ap.y) ? proj.y : proj.x;
    float dash = step(0.35, fract(along * 12.0));
    float lineAlpha = max(border * dash * 0.85, corner * 0.98);
    float shadow = smoothstep(0.028, 0.008, distEdge) * step(maxC, 1.03) * 0.42;
    col.rgb = mix(col.rgb, vec3(0.06, 0.08, 0.12), shadow * (1.0 - lineAlpha));
    vec3 frameColor = mix(vec3(1.0, 1.0, 1.0), vec3(0.22, 0.58, 1.0), corner);
    col.rgb = mix(col.rgb, frameColor, lineAlpha);
  }

  // Optional +-180 deg seam guide line
  if (uShowSeam > 0.5 && worldDir.z < -0.1) {
    float seamAngle = abs(atan(worldDir.x, -worldDir.z));
    float seamLine = smoothstep(0.006, 0.0015, seamAngle);
    float dash = step(0.45, fract(worldDir.y * 18.0));
    col.rgb = mix(col.rgb, vec3(0.95, 0.55, 0.12), seamLine * dash * 0.9);
  }

  gl_FragColor = vec4(col.rgb, 1.0);
}
`;

const imageCache = new Map();

export function loadImage(url) {
  if (!url) return Promise.resolve(null);
  if (imageCache.has(url)) return imageCache.get(url);
  const p = new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.decoding = 'async';
    img.onload = () => resolve(img);
    img.onerror = (err) => {
      imageCache.delete(url);
      reject(err);
    };
    img.src = url;
  });
  imageCache.set(url, p);
  return p;
}

function compileShader(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    throw new Error(gl.getShaderInfoLog(s) || 'Shader compile failed');
  }
  return s;
}

function createTexture(gl) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  const ext = gl.getExtension('EXT_texture_filter_anisotropic') || gl.getExtension('WEBKIT_EXT_texture_filter_anisotropic');
  if (ext) {
    const maxAniso = gl.getParameter(ext.MAX_TEXTURE_MAX_ANISOTROPY_EXT) || 4;
    gl.texParameterf(gl.TEXTURE_2D, ext.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(8, maxAniso));
  }
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([246, 247, 249, 255]));
  return tex;
}

export class Pano360Viewer {
  constructor(canvas, options = {}) {
    this.canvas = canvas;
    this.yaw = (options.yaw ?? 0) * Math.PI / 180;
    this.pitch = (options.pitch ?? 0) * Math.PI / 180;
    this.fov = options.fov ?? 82;
    this.defaultFov = this.fov;
    this.minFov = options.minFov ?? 82;
    this.maxFov = options.maxFov ?? 82;
    this.autoRotate = Boolean(options.autoRotate);
    this.autoRotateSpeed = options.autoRotateSpeed ?? 0.10;
    this.showFov = Boolean(options.showFov);
    this.showSeam = Boolean(options.showSeam);
    this.split = options.split ?? 0.5;
    this.hasB = false;
    this.onCameraChange = options.onCameraChange || null;
    this.onInteract = options.onInteract || null;

    this._velYaw = 0;
    this._velPitch = 0;
    this._dragging = false;
    this._anim = null;
    this._raf = null;
    this._lastTime = performance.now();
    this._destroyed = false;
    this._visible = true;
    this._dirty = true;
    this._loadTokenA = 0;
    this._loadTokenB = 0;

    this._initGL();
    this._bindEvents();
    this._startLoop();
  }

  _initGL() {
    const gl = this.canvas.getContext('webgl2', { antialias: true, alpha: false })
      || this.canvas.getContext('webgl', { antialias: true, alpha: false });
    if (!gl) {
      this.gl = null;
      return;
    }
    this.gl = gl;
    const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.useProgram(prog);
    this.prog = prog;

    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const aPos = gl.getAttribLocation(prog, 'aPos');
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

    this.u = {
      texA: gl.getUniformLocation(prog, 'uTexA'),
      texB: gl.getUniformLocation(prog, 'uTexB'),
      hasB: gl.getUniformLocation(prog, 'uHasB'),
      split: gl.getUniformLocation(prog, 'uSplit'),
      yaw: gl.getUniformLocation(prog, 'uYaw'),
      pitch: gl.getUniformLocation(prog, 'uPitch'),
      tanHalfFov: gl.getUniformLocation(prog, 'uTanHalfFov'),
      aspect: gl.getUniformLocation(prog, 'uAspect'),
      showFov: gl.getUniformLocation(prog, 'uShowFov'),
      showSeam: gl.getUniformLocation(prog, 'uShowSeam'),
    };

    this.texA = createTexture(gl);
    this.texB = createTexture(gl);
    gl.uniform1i(this.u.texA, 0);
    gl.uniform1i(this.u.texB, 1);

    this._ro = new ResizeObserver(() => this._resize());
    this._ro.observe(this.canvas);
    this._io = new IntersectionObserver((entries) => {
      const vis = entries[0]?.isIntersecting ?? true;
      this._visible = vis;
      if (vis) this._dirty = true;
    }, { threshold: 0.01 });
    this._io.observe(this.canvas);
    this._resize();
  }

  _resize() {
    if (!this.gl) return;
    const cw = this.canvas.clientWidth;
    const ch = this.canvas.clientHeight;
    if (cw === 0 || ch === 0) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(cw * dpr));
    const h = Math.max(1, Math.floor(ch * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
      this.gl.viewport(0, 0, w, h);
    }
    this._visible = true;
    this._dirty = true;
  }

  _bindEvents() {
    let lastX = 0, lastY = 0, pointerId = null;

    const onDown = (e) => {
      if (e.button !== undefined && e.button !== 0) return;
      this._dragging = true;
      this._anim = null;
      this._velYaw = 0;
      this._velPitch = 0;
      pointerId = e.pointerId;
      lastX = e.clientX;
      lastY = e.clientY;
      this.canvas.setPointerCapture?.(pointerId);
      this.canvas.classList.add('is-dragging');
      if (this.onInteract) this.onInteract();
    };

    const onMove = (e) => {
      if (!this._dragging || e.pointerId !== pointerId) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      const sens = (this.fov / 72) * 0.0042;
      const dYaw = -dx * sens;
      const dPitch = dy * sens;
      this.yaw += dYaw;
      this.pitch = Math.max(-1.42, Math.min(1.42, this.pitch + dPitch));
      this._velYaw = dYaw * 0.65;
      this._velPitch = dPitch * 0.65;
      this._dirty = true;
      this._emitCamera();
    };

    const onUp = (e) => {
      if (e.pointerId !== pointerId) return;
      this._dragging = false;
      this.canvas.releasePointerCapture?.(pointerId);
      this.canvas.classList.remove('is-dragging');
    };

    const onDblClick = () => {
      this.animateTo({ yaw: 0, pitch: 0, fov: this.defaultFov }, 420);
    };

    this.canvas.addEventListener('pointerdown', onDown);
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', onUp);
    this.canvas.addEventListener('dblclick', onDblClick);

    this._cleanupEvents = () => {
      this.canvas.removeEventListener('pointerdown', onDown);
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onUp);
      this.canvas.removeEventListener('dblclick', onDblClick);
    };
  }

  _emitCamera() {
    if (this.onCameraChange) {
      this.onCameraChange({
        yaw: this.yaw * 180 / Math.PI,
        pitch: this.pitch * 180 / Math.PI,
        fov: this.fov,
      });
    }
  }

  _uploadTexture(tex, unit, img) {
    const gl = this.gl;
    if (!gl || !img) return;
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
    this._dirty = true;
    if (this.canvas.clientWidth > 0 && this.canvas.clientHeight > 0) {
      this._resize();
      this._render();
      this._dirty = false;
    }
  }

  async setTextureA(url) {
    const token = ++this._loadTokenA;
    const img = await loadImage(url);
    if (this._destroyed || token !== this._loadTokenA || !img) return;
    this._uploadTexture(this.texA, 0, img);
  }

  async setTextureB(url) {
    if (!url) {
      this.hasB = false;
      this._dirty = true;
      return;
    }
    const token = ++this._loadTokenB;
    const img = await loadImage(url);
    if (this._destroyed || token !== this._loadTokenB || !img) return;
    this.hasB = true;
    this._uploadTexture(this.texB, 1, img);
  }

  setSplit(ratio) {
    this.split = Math.max(0, Math.min(1, ratio));
    this._dirty = true;
  }

  setShowFov(flag) {
    this.showFov = Boolean(flag);
    this._dirty = true;
  }

  setShowSeam(flag) {
    this.showSeam = Boolean(flag);
    this._dirty = true;
  }

  setAutoRotate(flag) {
    this.autoRotate = Boolean(flag);
  }

  resize() {
    this._resize();
    if (this.gl && this.canvas.width > 0 && this.canvas.height > 0) {
      this._render();
      this._dirty = false;
    }
  }

  setCamera({ yaw, pitch, fov }, emit = false) {
    this._anim = null;
    if (yaw !== undefined) this.yaw = yaw * Math.PI / 180;
    if (pitch !== undefined) this.pitch = Math.max(-1.42, Math.min(1.42, pitch * Math.PI / 180));
    if (fov !== undefined) this.fov = Math.max(this.minFov, Math.min(this.maxFov, fov));
    this._dirty = true;
    if (emit) this._emitCamera();
  }

  zoomBy(deltaDeg) {
    this.fov = Math.max(this.minFov, Math.min(this.maxFov, this.fov + deltaDeg));
    this._dirty = true;
    this._emitCamera();
  }

  animateTo({ yaw, pitch = 0, fov }, duration = 480) {
    const startYaw = this.yaw;
    let targetYaw = (yaw ?? (this.yaw * 180 / Math.PI)) * Math.PI / 180;
    let diff = ((targetYaw - startYaw + Math.PI) % (2 * Math.PI));
    if (diff < 0) diff += 2 * Math.PI;
    diff -= Math.PI;
    targetYaw = startYaw + diff;

    this._velYaw = 0;
    this._velPitch = 0;
    this._anim = {
      t0: performance.now(),
      dur: duration,
      yaw0: startYaw, yaw1: targetYaw,
      pitch0: this.pitch, pitch1: Math.max(-1.42, Math.min(1.42, pitch * Math.PI / 180)),
      fov0: this.fov, fov1: fov ?? this.fov,
    };
  }

  _startLoop() {
    const tick = (now) => {
      if (this._destroyed) return;
      const dt = Math.min(0.05, (now - this._lastTime) / 1000);
      this._lastTime = now;

      if (this._visible && this.gl && this.canvas.clientWidth > 0) {
        if (this._anim) {
          const p = Math.min(1, (now - this._anim.t0) / this._anim.dur);
          const ease = 1 - Math.pow(1 - p, 3);
          this.yaw = this._anim.yaw0 + (this._anim.yaw1 - this._anim.yaw0) * ease;
          this.pitch = this._anim.pitch0 + (this._anim.pitch1 - this._anim.pitch0) * ease;
          this.fov = this._anim.fov0 + (this._anim.fov1 - this._anim.fov0) * ease;
          this._dirty = true;
          this._emitCamera();
          if (p >= 1) this._anim = null;
        } else if (!this._dragging) {
          if (Math.abs(this._velYaw) > 0.0001 || Math.abs(this._velPitch) > 0.0001) {
            this.yaw += this._velYaw;
            this.pitch = Math.max(-1.42, Math.min(1.42, this.pitch + this._velPitch));
            this._velYaw *= 0.90;
            this._velPitch *= 0.90;
            this._dirty = true;
            this._emitCamera();
          } else if (this.autoRotate) {
            this.yaw += this.autoRotateSpeed * dt;
            this._dirty = true;
            this._emitCamera();
          }
        }
        if (this._dirty) {
          this._render();
          this._dirty = false;
        }
      }
      this._raf = requestAnimationFrame(tick);
    };
    this._raf = requestAnimationFrame(tick);
  }

  _render() {
    const gl = this.gl;
    if (!gl || this.canvas.width === 0 || this.canvas.height === 0) return;
    gl.useProgram(this.prog);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.texA);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.texB);

    const aspect = this.canvas.width / Math.max(1, this.canvas.height);
    const tanHalf = Math.tan((this.fov * Math.PI / 180) * 0.5);

    gl.uniform1f(this.u.hasB, this.hasB ? 1.0 : 0.0);
    gl.uniform1f(this.u.split, this.split);
    gl.uniform1f(this.u.yaw, this.yaw);
    gl.uniform1f(this.u.pitch, this.pitch);
    gl.uniform1f(this.u.tanHalfFov, tanHalf);
    gl.uniform1f(this.u.aspect, aspect);
    gl.uniform1f(this.u.showFov, this.showFov ? 1.0 : 0.0);
    gl.uniform1f(this.u.showSeam, this.showSeam ? 1.0 : 0.0);

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  destroy() {
    this._destroyed = true;
    cancelAnimationFrame(this._raf);
    this._ro?.disconnect();
    this._io?.disconnect();
    this._cleanupEvents?.();
  }
}

/**
 * Offscreen GPU projector for 4-view orthogonal perspectives (0°, 90°, 180°, 270°).
 * Uses CLAMP_TO_EDGE + JPEG export for 100% compatibility across all NPOT sizes and browsers.
 */
let _projGL = null;
let _projCanvas = null;
let _projU = null;
let _projTex = null;

function ensureProjector(w = 480, h = 300) {
  if (!_projCanvas) {
    _projCanvas = document.createElement('canvas');
    _projCanvas.width = w;
    _projCanvas.height = h;
    const gl = _projCanvas.getContext('webgl2', { preserveDrawingBuffer: true })
      || _projCanvas.getContext('webgl', { preserveDrawingBuffer: true });
    if (!gl) return null;
    const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.useProgram(prog);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const aPos = gl.getAttribLocation(prog, 'aPos');
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);
    _projTex = createTexture(gl);
    _projU = {
      texA: gl.getUniformLocation(prog, 'uTexA'),
      hasB: gl.getUniformLocation(prog, 'uHasB'),
      yaw: gl.getUniformLocation(prog, 'uYaw'),
      pitch: gl.getUniformLocation(prog, 'uPitch'),
      tanHalfFov: gl.getUniformLocation(prog, 'uTanHalfFov'),
      aspect: gl.getUniformLocation(prog, 'uAspect'),
      showFov: gl.getUniformLocation(prog, 'uShowFov'),
      showSeam: gl.getUniformLocation(prog, 'uShowSeam'),
    };
    gl.uniform1i(_projU.texA, 0);
    _projGL = gl;
  }
  return _projGL;
}

const fourViewCache = new Map();

export async function renderPerspectiveViews(url, yaws = [0, 90, 180, 270], fov = 66) {
  const key = `${url}|${yaws.join(',')}|${fov}`;
  if (fourViewCache.has(key)) return fourViewCache.get(key);
  const img = await loadImage(url);
  const gl = ensureProjector(480, 300);
  if (!gl || !img) return [];
  gl.viewport(0, 0, _projCanvas.width, _projCanvas.height);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, _projTex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);

  const aspect = _projCanvas.width / _projCanvas.height;
  const tanHalf = Math.tan((fov * Math.PI / 180) * 0.5);
  gl.uniform1f(_projU.hasB, 0.0);
  gl.uniform1f(_projU.pitch, 0.0);
  gl.uniform1f(_projU.tanHalfFov, tanHalf);
  gl.uniform1f(_projU.aspect, aspect);
  gl.uniform1f(_projU.showFov, 0.0);
  gl.uniform1f(_projU.showSeam, 0.0);

  const urls = [];
  for (const yawDeg of yaws) {
    gl.uniform1f(_projU.yaw, yawDeg * Math.PI / 180);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    urls.push(_projCanvas.toDataURL('image/jpeg', 0.92));
  }
  fourViewCache.set(key, urls);
  return urls;
}
