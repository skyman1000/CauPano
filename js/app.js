import { Pano360Viewer } from './pano360.js';

const I18N = {
  en: {
    paper_title: 'CauPano: Causal Reasoning for Single-View 360° Panorama Generation',
    affiliations: '¹Institution One · ²Institution Two · †Corresponding Author',
    btn_paper: 'Paper',
    btn_code: 'Code',
    hero_input_lbl: 'Input View',
    hero_erp_lbl: '360° Map',
    hero_hint: 'Drag to look around',
    hero_caption: 'Single-view 360° panorama generation without external scene captions.',
    cmp_title: 'Interactive 360° Comparison',
    vs_label: 'vs.',
    qual_title: 'Visual Comparisons',
    tab_m3d_noprompt: 'Matterport3D (No Caption)',
    tab_m3d_caption: 'Matterport3D (With Caption)',
    tab_s3d: 'Structured3D (No Caption)',
    tab_sun360: 'SUN360 (No Caption)',
    more_examples: 'Show more examples ↓',
    fewer_examples: 'Show fewer ↑',
    quant_title: 'Quantitative Results',
    quant_note: 'Best results are in bold; second best are underlined. Cov.: Coverage, L-DISTS: Local-DISTS, C-LPIPS: Cube-LPIPS, NF-: Nonfront-.',
    col_method: 'Method',
    btn_copy: 'Copy',
    btn_copied: 'Copied',
    lb_close: 'Close',
  },
  zh: {
    paper_title: 'CauPano：基于因果推理的单视角 360° 全景图生成',
    affiliations: '¹单位一 · ²单位二 · †通讯作者',
    btn_paper: '论文',
    btn_code: '代码',
    hero_input_lbl: '输入视角',
    hero_erp_lbl: '全景缩略图',
    hero_hint: '拖拽 360° 环顾',
    hero_caption: '无外部场景描述的单视角 360° 全景图生成结果。',
    cmp_title: '360° 交互对比',
    vs_label: '对比：',
    qual_title: '视觉对比',
    tab_m3d_noprompt: 'Matterport3D（无场景描述）',
    tab_m3d_caption: 'Matterport3D（有场景描述）',
    tab_s3d: 'Structured3D（无场景描述）',
    tab_sun360: 'SUN360（无场景描述）',
    more_examples: '展开更多例子 ↓',
    fewer_examples: '收起更多例子 ↑',
    quant_title: '定量对比',
    quant_note: '最优结果以粗体标出，次优结果以下划线标出。Cov.：Coverage，L-DISTS：Local-DISTS，C-LPIPS：Cube-LPIPS，NF-：Nonfront-。',
    col_method: '方法',
    btn_copy: '复制',
    btn_copied: '已复制',
    lb_close: '关闭',
  },
};

const SHORT_METRIC = {
  'FID ↓': 'FID ↓',
  'KID ↓': 'KID ↓',
  'CLIP-FID ↓': 'CLIP-FID ↓',
  'Density ↑': 'Density ↑',
  'Coverage ↑': 'Cov. ↑',
  'FAED ↓': 'FAED ↓',
  'OmniFID ↓': 'OmniFID ↓',
  'FIDpole ↓': 'FIDpole ↓',
  'Local-DISTS ↓': 'L-DISTS ↓',
  'Cube-LPIPS ↓': 'C-LPIPS ↓',
  'Nonfront-LPIPS ↓': 'NF-LPIPS ↓',
  'Nonfront-CLIP-I ↑': 'NF-CLIP ↑',
  'Nonfront-DINOv2 ↑': 'NF-DINO ↑',
};

const SHORT_METHOD = {
  'HunyuanWorld 1.0': 'HY-World 1.0',
  'HunyuanWorld 2.0': 'HY-World 2.0',
  'CauPano (Ours)': 'CauPano (Ours)',
};

const state = {
  lang: 'en',
  metrics: null,
  manifest: null,
  heroIdx: 0,
  cmpDataset: 'm3d_noprompt',
  cmpSceneIdx: 0,
  cmpBaselineKey: null,
  qualDataset: 'm3d_noprompt',
  matrixExpanded: false,
  quantTab: 'm3d_noprompt',
};

let heroViewer = null;
let cmpViewer = null;

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const t = (k, ...a) => {
  const v = I18N[state.lang][k] ?? I18N.en[k] ?? k;
  return typeof v === 'function' ? v(...a) : v;
};

/* ---------- Lightbox ---------- */
const lightbox = $('#lightbox');
const lbImg = $('#lb-img');
const lbTitle = $('#lb-title');

function openLightbox(src, title) {
  lbImg.src = src;
  lbImg.alt = title || '';
  lbTitle.textContent = title || '';
  lightbox.showModal();
}
$('#lb-close').addEventListener('click', () => lightbox.close());
lightbox.addEventListener('click', (e) => {
  if (e.target === lightbox) lightbox.close();
});

/* ---------- Bilingual Switch ---------- */
function applyLang() {
  document.documentElement.lang = state.lang === 'zh' ? 'zh-CN' : 'en';
  for (const el of $$('[data-i18n]')) {
    el.textContent = t(el.dataset.i18n);
  }
  if (state.metrics) renderQuantTable();
  if (state.manifest) {
    renderCmpBaselines();
    renderMatrixMoreBtn();
  }
}

for (const btn of $$('.lang-link')) {
  btn.addEventListener('click', () => {
    state.lang = btn.dataset.lang;
    for (const b of $$('.lang-link')) b.setAttribute('aria-pressed', String(b === btn));
    applyLang();
  });
}

/* ---------- Shared Minimap Helpers ---------- */
function computeMinimapHtml(canvas, { yaw, pitch, fov }) {
  const aspect = canvas.clientWidth / Math.max(1, canvas.clientHeight);
  const vFov = fov;
  const hFov = Math.min(160, 2 * Math.atan(Math.tan((vFov * Math.PI / 180) * 0.5) * aspect) * 180 / Math.PI);
  const wPct = (hFov / 360) * 100;
  const hPct = Math.min(92, (vFov / 180) * 100);
  const cx = ((50 + (yaw / 360) * 100) % 100 + 100) % 100;
  const cy = Math.max(hPct / 2 + 2, Math.min(98 - hPct / 2, 50 - (pitch / 180) * 100));

  const left = cx - wPct / 2;
  const top = cy - hPct / 2;
  const boxes = [];
  if (left < 0) {
    boxes.push({ l: 0, w: wPct + left });
    boxes.push({ l: 100 + left, w: -left });
  } else if (left + wPct > 100) {
    boxes.push({ l: left, w: 100 - left });
    boxes.push({ l: 0, w: left + wPct - 100 });
  } else {
    boxes.push({ l: left, w: wPct });
  }
  return boxes.map((b) =>
    `<div class="minimap-box" style="left:${b.l.toFixed(2)}%; width:${b.w.toFixed(2)}%; top:${top.toFixed(2)}%; height:${hPct.toFixed(2)}%;"></div>`
  ).join('');
}

function bindMinimapPan(mapEl, getViewer, onPanStart) {
  let dragging = false;
  const pan = (e) => {
    const r = mapEl.getBoundingClientRect();
    const u = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
    const v = Math.max(0.08, Math.min(0.92, (e.clientY - r.top) / r.height));
    const yaw = (u - 0.5) * 360;
    const pitch = (0.5 - v) * 180;
    onPanStart?.();
    getViewer()?.setCamera({ yaw, pitch }, true);
  };
  mapEl.addEventListener('pointerdown', (e) => {
    dragging = true;
    mapEl.setPointerCapture?.(e.pointerId);
    pan(e);
  });
  mapEl.addEventListener('pointermove', (e) => { if (dragging) pan(e); });
  window.addEventListener('pointerup', () => { dragging = false; });
}

/* ---------- 1. Hero 360° Showcase ---------- */
function initHero() {
  const canvas = $('#hero-canvas');
  const boxes = $('#hero-minimap-boxes');

  heroViewer = new Pano360Viewer(canvas, {
    yaw: 0,
    pitch: 0,
    fov: 82,
    autoRotate: true,
    autoRotateSpeed: 0.10,
    showFov: false,
    onCameraChange: (cam) => { boxes.innerHTML = computeMinimapHtml(canvas, cam); },
    onInteract: () => {
      heroViewer.setAutoRotate(false);
      $('#hero-hint').classList.add('faded');
    },
  });

  bindMinimapPan($('#hero-minimap'), () => heroViewer, () => {
    heroViewer.setAutoRotate(false);
    $('#hero-hint').classList.add('faded');
  });

  const wrap = $('#hero-thumbs');
  wrap.innerHTML = '';
  state.manifest.hero.forEach((sc, i) => {
    const btn = document.createElement('button');
    btn.className = 'thumb-btn';
    btn.type = 'button';
    btn.role = 'tab';
    btn.setAttribute('aria-selected', String(i === 0));
    btn.innerHTML = `<img src="${sc.thumb}" alt="Scene ${i + 1}">`;
    btn.addEventListener('click', () => selectHero(i));
    wrap.appendChild(btn);
  });

  $('#hero-input-btn').addEventListener('click', () => {
    const sc = state.manifest.hero[state.heroIdx];
    openLightbox(sc.input, t('hero_input_lbl'));
  });

  selectHero(0);
}

function selectHero(idx) {
  state.heroIdx = idx;
  const sc = state.manifest.hero[idx];
  heroViewer.setTextureA(sc.erp);
  heroViewer.animateTo({ yaw: 0, pitch: 0, fov: 82 }, 380);
  $('#hero-input-img').src = sc.input;
  $('#hero-minimap-img').src = sc.thumb;
  $('#hero-minimap-boxes').innerHTML = computeMinimapHtml($('#hero-canvas'), { yaw: 0, pitch: 0, fov: 82 });
  $$('#hero-thumbs .thumb-btn').forEach((b, i) => b.setAttribute('aria-selected', String(i === idx)));
}

/* ---------- 2. Interactive 360° Comparison (With Dual Synced 360° Maps + Prompt) ---------- */
function cmpDs() {
  return state.manifest.datasets[state.cmpDataset];
}

function updateCmpMinimaps(cam) {
  const html = computeMinimapHtml($('#cmp-canvas'), cam);
  $('#cmp-map-ours-boxes').innerHTML = html;
  $('#cmp-map-base-boxes').innerHTML = html;
}

function initCompare360() {
  cmpViewer = new Pano360Viewer($('#cmp-canvas'), {
    yaw: 0,
    pitch: 0,
    fov: 82,
    split: 0.5,
    onCameraChange: (cam) => updateCmpMinimaps(cam),
  });

  bindMinimapPan($('#cmp-map-ours'), () => cmpViewer);
  bindMinimapPan($('#cmp-map-base'), () => cmpViewer);

  const wipe = $('#cmp-wipe');
  const frame = $('#cmp-frame');
  let dragging = false;

  const moveWipe = (clientX) => {
    const r = frame.getBoundingClientRect();
    const ratio = Math.max(0.05, Math.min(0.95, (clientX - r.left) / r.width));
    wipe.style.left = `${ratio * 100}%`;
    cmpViewer.setSplit(ratio);
  };

  wipe.addEventListener('pointerdown', (e) => {
    e.stopPropagation();
    dragging = true;
    wipe.setPointerCapture?.(e.pointerId);
  });
  window.addEventListener('pointermove', (e) => { if (dragging) moveWipe(e.clientX); });
  window.addEventListener('pointerup', () => { dragging = false; });

  $('#cmp-input-btn').addEventListener('click', () => {
    const sc = cmpDs().compare_scenes[state.cmpSceneIdx];
    openLightbox(sc.input, t('hero_input_lbl'));
  });
}

function renderCmpBaselines() {
  const baselines = [...cmpDs().methods].filter((m) => !m.is_ours).reverse();
  if (!baselines.some((m) => m.key === state.cmpBaselineKey)) {
    state.cmpBaselineKey = baselines[0].key;
  }
  const wrap = $('#cmp-baselines');
  wrap.innerHTML = `<span>${t('vs_label')}</span>` + baselines.map((m) =>
    `<button class="choice-link" data-key="${m.key}" aria-pressed="${m.key === state.cmpBaselineKey}" type="button">${m.short}</button>`
  ).join('');

  for (const btn of $$('#cmp-baselines .choice-link')) {
    btn.addEventListener('click', () => {
      state.cmpBaselineKey = btn.dataset.key;
      for (const b of $$('#cmp-baselines .choice-link')) b.setAttribute('aria-pressed', String(b === btn));
      updateCmp360();
    });
  }
}

function renderCmpThumbs() {
  const scenes = cmpDs().compare_scenes;
  const wrap = $('#cmp-thumbs');
  wrap.innerHTML = '';
  scenes.forEach((sc, i) => {
    const btn = document.createElement('button');
    btn.className = 'thumb-btn';
    btn.type = 'button';
    btn.setAttribute('aria-selected', String(i === state.cmpSceneIdx));
    btn.innerHTML = `<img src="${sc.methods.ours.thumb}" alt="Scene ${i + 1}" loading="lazy">`;
    btn.addEventListener('click', () => {
      state.cmpSceneIdx = i;
      $$('#cmp-thumbs .thumb-btn').forEach((b, j) => b.setAttribute('aria-selected', String(j === i)));
      updateCmp360();
    });
    wrap.appendChild(btn);
  });
}

function updateCmp360() {
  const cur = cmpDs();
  const sc = cur.compare_scenes[state.cmpSceneIdx];
  const baseM = cur.methods.find((m) => m.key === state.cmpBaselineKey) || cur.methods[0];

  $('#cmp-right-label').textContent = baseM.short;
  $('#cmp-map-base-label').textContent = baseM.short;
  $('#cmp-input-img').src = sc.input;
  $('#cmp-map-ours-img').src = sc.methods.ours.thumb;
  $('#cmp-map-base-img').src = sc.methods[baseM.key].thumb;

  const promptBar = $('#cmp-prompt-bar');
  if (sc.caption) {
    promptBar.hidden = false;
    promptBar.textContent = `“${sc.caption}”`;
  } else {
    promptBar.hidden = true;
  }

  cmpViewer.setTextureA(sc.methods.ours.erp);
  cmpViewer.setTextureB(sc.methods[baseM.key].erp);
  updateCmpMinimaps({
    yaw: cmpViewer.yaw * 180 / Math.PI,
    pitch: cmpViewer.pitch * 180 / Math.PI,
    fov: cmpViewer.fov,
  });
}

for (const btn of $$('#cmp-tabs .text-tab')) {
  btn.addEventListener('click', () => {
    state.cmpDataset = btn.dataset.ds;
    state.cmpSceneIdx = 0;
    for (const b of $$('#cmp-tabs .text-tab')) b.setAttribute('aria-selected', String(b === btn));
    renderCmpBaselines();
    renderCmpThumbs();
    updateCmp360();
  });
}

/* ---------- 3. Visual Comparisons (Static Multi-Scene Panorama Matrix) ---------- */
function qualDs() {
  return state.manifest.datasets[state.qualDataset];
}

function buildMatrixBlock(scenes, methods, withCaption) {
  const grid = document.createElement('div');
  grid.className = `matrix-grid ${scenes.length === 2 ? 'cols-2' : ''}`;

  const inLabel = document.createElement('div');
  inLabel.className = 'v-label';
  inLabel.textContent = 'Input';
  grid.appendChild(inLabel);

  for (const sc of scenes) {
    if (withCaption && sc.caption) {
      const cell = document.createElement('div');
      cell.className = 'captioned-col';
      cell.innerHTML = `
        <div class="input-square"><img src="${sc.input}" alt="Input" loading="lazy"></div>
        <p class="captioned-prompt" lang="en">${sc.caption}</p>
      `;
      cell.querySelector('.input-square').addEventListener('click', () => openLightbox(sc.input, 'Input'));
      grid.appendChild(cell);
    } else {
      const cell = document.createElement('div');
      cell.className = 'input-cell';
      cell.innerHTML = `<div class="input-square"><img src="${sc.input}" alt="Input" loading="lazy"></div>`;
      cell.querySelector('.input-square').addEventListener('click', () => openLightbox(sc.input, 'Input'));
      grid.appendChild(cell);
    }
  }

  for (const m of methods) {
    const lbl = document.createElement('div');
    lbl.className = `v-label ${m.is_ours ? 'is-ours' : ''}`;
    lbl.textContent = m.short;
    grid.appendChild(lbl);

    for (const sc of scenes) {
      const asset = sc.methods[m.key];
      const cell = document.createElement('div');
      cell.className = 'erp-cell';
      cell.innerHTML = `<img src="${asset.thumb}" alt="${m.label}" loading="lazy">`;
      cell.addEventListener('click', () => openLightbox(asset.erp, m.label));
      grid.appendChild(cell);
    }
  }
  return grid;
}

function renderMatrixMoreBtn() {
  const total = qualDs().matrix_scenes.length;
  const btn = $('#matrix-more-btn');
  if (total <= 4) {
    btn.hidden = true;
  } else {
    btn.hidden = false;
    btn.textContent = state.matrixExpanded ? t('fewer_examples') : t('more_examples');
  }
}

function renderStaticMatrix() {
  const cur = qualDs();
  const withCap = state.qualDataset === 'm3d_caption';
  const wrap = $('#static-matrix');
  wrap.innerHTML = '';
  wrap.appendChild(buildMatrixBlock(cur.matrix_scenes.slice(0, 4), cur.methods, withCap));
  if (state.matrixExpanded && cur.matrix_scenes.length > 4) {
    wrap.appendChild(buildMatrixBlock(cur.matrix_scenes.slice(4), cur.methods, withCap));
  }
  renderMatrixMoreBtn();
}

$('#matrix-more-btn').addEventListener('click', () => {
  state.matrixExpanded = !state.matrixExpanded;
  renderStaticMatrix();
});

for (const btn of $$('#qual-tabs .text-tab')) {
  btn.addEventListener('click', () => {
    state.qualDataset = btn.dataset.ds;
    state.matrixExpanded = false;
    for (const b of $$('#qual-tabs .text-tab')) b.setAttribute('aria-selected', String(b === btn));
    renderStaticMatrix();
  });
}

/* ---------- 4. Quantitative Results (Classic Flat Single-Header LaTeX Booktabs Table) ---------- */
function renderQuantTable() {
  const data = state.metrics[state.quantTab];
  const methods = data.methods;
  const metrics = data.metrics;

  const ranksByMetric = metrics.map((m) => {
    const sorted = Object.entries(m.values).sort((a, b) =>
      m.direction === 'up' ? b[1] - a[1] : a[1] - b[1]
    );
    const rmap = {};
    sorted.forEach(([k], idx) => { rmap[k] = idx + 1; });
    return rmap;
  });

  const thead = `
    <thead>
      <tr>
        <th>${t('col_method')}</th>
        ${metrics.map((m) => `<th title="${m.name}">${SHORT_METRIC[m.name] || m.name}</th>`).join('')}
      </tr>
    </thead>
  `;

  const bodyRows = methods.map((method) => {
    const isOurs = method.includes('CauPano');
    const label = SHORT_METHOD[method] || method;
    const tds = metrics.map((m, mi) => {
      const rk = ranksByMetric[mi][method];
      const cls = rk === 1 ? 'first' : rk === 2 ? 'second' : '';
      return `<td class="${cls}">${Number(m.values[method]).toFixed(m.decimals)}</td>`;
    }).join('');
    return `<tr class="${isOurs ? 'ours-row' : ''}"><td>${label}</td>${tds}</tr>`;
  }).join('');

  $('#quant-table').innerHTML = `${thead}<tbody>${bodyRows}</tbody>`;
}

for (const btn of $$('#quant-tabs .text-tab')) {
  btn.addEventListener('click', () => {
    state.quantTab = btn.dataset.tab;
    for (const b of $$('#quant-tabs .text-tab')) b.setAttribute('aria-selected', String(b === btn));
    renderQuantTable();
  });
}

/* ---------- 5. BibTeX Copy ---------- */
$('#copy-btn').addEventListener('click', async (e) => {
  const btn = e.currentTarget;
  try {
    await navigator.clipboard.writeText($('#bibtex-text').textContent);
    btn.textContent = t('btn_copied');
    setTimeout(() => { btn.textContent = t('btn_copy'); }, 1500);
  } catch {
    btn.textContent = t('btn_copy');
  }
});

/* ---------- Bootstrap ---------- */
async function main() {
  const [mRes, manRes] = await Promise.all([
    fetch('data/metrics.json'),
    fetch('data/manifest.json'),
  ]);
  state.metrics = await mRes.json();
  state.manifest = await manRes.json();

  initHero();
  initCompare360();
  renderCmpBaselines();
  renderCmpThumbs();
  updateCmp360();

  renderStaticMatrix();
  renderQuantTable();
}

main().catch((err) => console.error('CauPano init error:', err));
