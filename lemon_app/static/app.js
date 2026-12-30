const EMOJI_PRESETS = ['🌲', '🕯️', '📼', '🧶', '🥾', '🥃', '🧥', '🖤', '🌿', '🎧', '🌧️', '⚡'];
let THREADS = [];
let ACTIVE_THREAD = 'all';
let VIEW = 'explore';
let CATEGORY = '';
let PROSPECT_CAT = '';
let SEED_ID = null;
let INSPO_ID = '';
let LENS_ID = '';
let CLOSET_DATA = null;
let CURRENT_SNAP = null;
let MODAL_CLOSET_IDS = [];
let STUDIO_IDS = ['yzy_zipup', 'tech_black_pants'];
let BLIND_QUEUE = [];
let BLIND_COHORT = '';
let BLIND_RATED = 0;
let BLIND_REMAINING = 0;

function allBoardNames() {
  return THREADS.length ? THREADS.map(t => t.name) : ['Dark', 'Dark Gorp', 'Indie', 'Wholesome'];
}

function fmtPrice(p) {
  if (p == null) return '$?';
  return '$' + (Math.abs(p - Math.round(p)) < 0.01 ? Math.round(p) : p.toFixed(2));
}

function esc(s) {
  return String(s || '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

async function api(url, opts) {
  const r = await fetch(url, opts);
  return r.json();
}

function setView(v) {
  VIEW = v;
  document.querySelectorAll('.nav-btn[data-view]').forEach(b => b.classList.toggle('active', b.dataset.view === v));
  ['explore', 'blind', 'prospects', 'closet', 'inspo', 'flagged'].forEach(name => {
    document.getElementById('view-' + name).classList.toggle('hidden', name !== v);
  });
  document.getElementById('subbar').classList.toggle('hidden', v !== 'explore');
  document.getElementById('threadBar').classList.toggle('hidden', v !== 'explore');
  document.getElementById('threadNote').classList.toggle('hidden', v !== 'explore' || ACTIVE_THREAD === 'all');
  if (v !== 'explore') document.getElementById('lensStrip').classList.add('hidden');
  if (v === 'explore') loadFeed();
  else if (v === 'blind') loadBlindQueue();
  else if (v === 'prospects') loadProspects();
  else if (v === 'closet') loadCloset();
  else if (v === 'inspo') loadInspo();
  else if (v === 'flagged') loadFlagged();
}

async function loadThreads() {
  const res = await api('/api/threads');
  THREADS = res.threads || [];
  renderThreadBar();
}

function renderThreadBar() {
  const bar = document.getElementById('threadBar');
  const pills = [
    `<button class="thread-pill ${ACTIVE_THREAD === 'all' ? 'active' : ''}" onclick="selectThread('all')">🌐 All</button>`,
    ...THREADS.map(t => `
      <button class="thread-pill ${ACTIVE_THREAD === t.slug ? 'active' : ''}" onclick="selectThread('${esc(t.slug)}')">
        <span>${esc(t.emoji)}</span>
        <span>${esc(t.name)}</span>
        ${t.prospect_count ? `<span style="opacity:.7;font:11px var(--mono)">(${t.prospect_count})</span>` : ''}
      </button>`),
    `<button class="thread-pill new-btn" onclick="openNewThreadModal()">+ New thread</button>`,
  ];
  bar.innerHTML = pills.join('');

  const noteEl = document.getElementById('threadNote');
  const active = THREADS.find(t => t.slug === ACTIVE_THREAD);
  if (active && VIEW === 'explore') {
    noteEl.classList.remove('hidden');
    noteEl.innerHTML = `<span><strong>${esc(active.emoji)} ${esc(active.name)}:</strong> ${esc(active.vibe_note || active.keywords || 'Custom personality thread')}</span>
      <button class="thread-del" onclick="deleteActiveThread('${esc(active.slug)}')">delete thread</button>`;
  } else {
    noteEl.classList.add('hidden');
  }
}

function selectThread(slug) {
  ACTIVE_THREAD = slug;
  SEED_ID = null;
  INSPO_ID = '';
  LENS_ID = '';
  renderThreadBar();
  loadFeed();
}

function openNewThreadModal() {
  document.getElementById('emojiPicks').innerHTML = EMOJI_PRESETS.map(em =>
    `<button type="button" class="emoji-pick" onclick="document.getElementById('thEmoji').value='${em}'">${em}</button>`
  ).join('');
  document.getElementById('thName').value = '';
  document.getElementById('thKeywords').value = '';
  document.getElementById('thNote').value = '';
  document.getElementById('threadModal').showModal();
}

async function deleteActiveThread(slug) {
  await api('/api/threads/delete', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ slug }) });
  ACTIVE_THREAD = 'all';
  await loadThreads();
  loadFeed();
}

function pinCardHtml(it) {
  const opts = allBoardNames().map(b => `<option value="${esc(b)}"${b === it.board ? ' selected' : ''}>${esc(b)}</option>`).join('');
  return `
    <div class="pin ${it.prospected ? 'is-prospected' : ''}" data-id="${it.id}" data-key="${esc(it.listing_key)}">
      <div class="pin-frame" onclick="openSnapshot(${it.id})">
        <img src="${it.photo}" loading="lazy" alt="">
        <div class="pin-overlay">
          <div class="pin-top" onclick="event.stopPropagation()">
            <select class="board-pick" onchange="changeBoard(this, '${esc(it.listing_key)}')">${opts}</select>
            <button class="prospect-btn ${it.prospected ? 'saved' : ''}" onclick="toggleProspect(this, '${esc(it.listing_key)}')">
              ${it.prospected ? 'Prospected ✓' : 'Prospect'}
            </button>
          </div>
          <div class="pin-bottom" onclick="event.stopPropagation()">
            <span style="display:inline-flex;gap:4px;align-items:center">
              <span class="price-tag">${fmtPrice(it.price)}</span>
              ${it.deal && (it.deal.badge === 'STEAL' || it.deal.badge === 'GOOD') ? `<span class="deal-tag" title="Median $${it.deal.median} (${it.deal.count} comps)">${it.deal.pct_diff}%</span>` : ''}
            </span>
            <button class="icon-btn" title="Hide from feed" onclick="dismissPin(this, '${esc(it.listing_key)}')">×</button>
          </div>
        </div>
      </div>
      <div class="pin-foot">
        <div class="pin-caption" title="${esc(it.title)}"><strong>${esc(it.brand || it.source)}</strong> · ${esc(it.size || it.category)}</div>
        <button class="lens-btn" title="More silhouettes like this" onclick="findSimilar(${it.id})">🔍</button>
      </div>
    </div>`;
}

async function loadFeed() {
  const q = document.getElementById('prefaceInput').value.trim();
  const maxP = document.getElementById('maxPriceSel').value;
  const strict = document.getElementById('strictFit').checked ? '1' : '0';
  const cohort = document.getElementById('cohortSel').value;
  const params = new URLSearchParams({ q, category: CATEGORY, max_price: maxP, strict_fit: strict, thread: ACTIVE_THREAD, cohort });
  if (SEED_ID !== null) params.set('seed_id', String(SEED_ID));
  if (INSPO_ID) params.set('inspo_id', INSPO_ID);
  if (LENS_ID) params.set('lens_id', LENS_ID);
  const data = await api('/api/feed?' + params);
  document.getElementById('navProspects').textContent = data.prospect_count ? `Prospects (${data.prospect_count})` : 'Prospects';
  document.getElementById('navFlagged').textContent = data.flagged_count ? `Flagged (${data.flagged_count})` : 'Flagged';
  document.getElementById('navBlind').textContent = data.fresh_count ? `Blind Eval (${data.fresh_count})` : 'Blind Eval';
  document.getElementById('feedMeta').textContent = `${data.total} matches`;
  document.getElementById('seedBadge').innerHTML = data.seed
    ? `<button class="chip seed-chip" onclick="clearLens()">${esc(data.seed.slice(0,32))} ×</button>`
    : '';
  renderLensStrip(data);
  const el = document.getElementById('view-explore');
  el.innerHTML = data.items.length
    ? data.items.map(pinCardHtml).join('')
    : '<p style="color:var(--muted);padding:24px 0">No matches. Try Any $ or clear filters.</p>';
}

function clearLens() {
  SEED_ID = null;
  INSPO_ID = '';
  LENS_ID = '';
  loadFeed();
}

function renderLensStrip(data) {
  const strip = document.getElementById('lensStrip');
  const parts = [];
  if (data.lens_crop_url) {
    parts.push(`<img src="${data.lens_crop_url}" alt="Cutout" title="Isolated garment cutout" style="width:30px;height:36px;object-fit:contain;background:#ebe9e4;border:1px solid var(--rule);border-radius:2px">`);
  }
  const chips = (data.parsed_nudge && data.parsed_nudge.chips) || [];
  if (chips.length) {
    parts.push(`<span style="font:11px var(--mono);color:var(--muted);text-transform:uppercase">Nudge</span>`);
    chips.forEach(c => parts.push(`<span class="brand-pill">${esc(c.label)}</span>`));
    parts.push(`<button class="chip" style="font-size:12.5px" onclick="document.getElementById('prefaceInput').value='';loadFeed()">clear</button>`);
  }
  const brands = data.discovered_brands || [];
  if (brands.length) {
    parts.push(`<span style="font:11px var(--mono);color:var(--muted);text-transform:uppercase;margin-left:${chips.length ? '10px' : '0'}">Brands</span>`);
    brands.forEach(b => {
      const med = b.median_price ? ` · ~$${Math.round(b.median_price)}` : '';
      const tag = b.is_new ? 'NEW ' : '';
      parts.push(`<button class="brand-pill ${b.is_new ? 'is-new' : ''}" onclick="filterBrand('${esc(b.brand)}')" title="${b.matches} visual hits · sim ${b.best_similarity}">${tag}${esc(b.brand)}${med}</button>`);
    });
  }
  if (parts.length && VIEW === 'explore') {
    strip.innerHTML = parts.join('');
    strip.classList.remove('hidden');
  } else {
    strip.classList.add('hidden');
    strip.innerHTML = '';
  }
}

function filterBrand(brand) {
  document.getElementById('prefaceInput').value = brand;
  SEED_ID = null;
  INSPO_ID = '';
  LENS_ID = '';
  loadFeed();
}

function findSimilar(id) {
  SEED_ID = id;
  INSPO_ID = '';
  LENS_ID = '';
  if (VIEW !== 'explore') setView('explore');
  else loadFeed();
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

function findByInspo(inspoId) {
  SEED_ID = null;
  LENS_ID = '';
  INSPO_ID = inspoId;
  setView('explore');
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

async function toggleProspect(btn, key) {
  const pin = btn.closest('.pin');
  const board = pin ? pin.querySelector('.board-pick').value : document.getElementById('modalBoardPick')?.value || 'Outfits';
  const isSaved = btn.classList.contains('saved');
  if (isSaved) {
    await api('/api/unprospect', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ listing_key: key }) });
    btn.classList.remove('saved');
    btn.textContent = 'Prospect';
    if (pin) pin.classList.remove('is-prospected');
  } else {
    await api('/api/prospect', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ listing_key: key, board }) });
    btn.classList.add('saved');
    btn.textContent = 'Prospected ✓';
    if (pin) pin.classList.add('is-prospected');
  }
  const c = await api('/api/closet');
  CLOSET_DATA = c;
  document.getElementById('navProspects').textContent = c.prospects.length ? `Prospects (${c.prospects.length})` : 'Prospects';
}

async function changeBoard(sel, key) {
  const pin = sel.closest('.pin');
  if (pin && pin.classList.contains('is-prospected')) {
    await api('/api/prospect', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ listing_key: key, board: sel.value }) });
  }
}

async function dismissPin(btn, key) {
  await api('/api/dismiss', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ listing_key: key }) });
  btn.closest('.pin')?.remove();
}

/* Quick-Snapshot Modal + AI Mannequin Render */
async function openSnapshot(id) {
  const modal = document.getElementById('snapModal');
  const stage = document.getElementById('mannequinStage');
  const detail = document.getElementById('detailPane');
  stage.innerHTML = '<div class="shimmer"><div class="spinner"></div>Dressing studio mannequin with your closet...</div>';
  detail.innerHTML = '<div class="shimmer"><div class="spinner"></div>Running 4-pillar snapshot...</div>';
  document.getElementById('mannequinBadge').textContent = '';
  modal.showModal();

  const snap = await api('/api/snapshot/' + id);
  CURRENT_SNAP = snap;
  MODAL_CLOSET_IDS = snap.paired_closet.map(c => c.id);
  renderModalRecipes(snap.outfit_recipes || []);
  renderModalClosetChips(snap.all_closet);
  renderModalDetails(snap);

  if (snap.mannequin_url) {
    stage.innerHTML = `<img src="${snap.mannequin_url}" alt="AI Mannequin outfit preview">`;
    document.getElementById('mannequinBadge').textContent = `${snap.mannequin_backend || 'cached'} · cached`;
  } else {
    renderMannequinNow('');
  }
}

function renderModalRecipes(recipes) {
  const el = document.getElementById('modalRecipeStrip');
  if (!el) return;
  el.innerHTML = recipes.map((r, idx) => `
    <button type="button" class="recipe-btn ${idx === 0 ? 'active' : ''}" onclick="applyRecipe(${idx})" title="${esc(r.tagline)}">${esc(r.name)}</button>
  `).join('');
}

function applyRecipe(idx) {
  if (!CURRENT_SNAP || !CURRENT_SNAP.outfit_recipes || !CURRENT_SNAP.outfit_recipes[idx]) return;
  const r = CURRENT_SNAP.outfit_recipes[idx];
  MODAL_CLOSET_IDS = [...r.closet_ids];
  document.getElementById('modalShoeSel').value = r.shoes;
  renderModalClosetChips(CURRENT_SNAP.all_closet);
  document.querySelectorAll('#modalRecipeStrip .recipe-btn').forEach((b, i) => b.classList.toggle('active', i === idx));
  renderMannequinNow('');
}

function renderModalClosetChips(allCloset) {
  document.getElementById('modalClosetChips').innerHTML = allCloset.map(c => `
    <button type="button" class="c-chip ${MODAL_CLOSET_IDS.includes(c.id) ? 'selected' : ''}"
      onclick="toggleModalCloset('${c.id}')">${esc(c.name.split('(')[0].trim())}</button>
  `).join('');
}

function toggleModalCloset(cid) {
  if (MODAL_CLOSET_IDS.includes(cid)) MODAL_CLOSET_IDS = MODAL_CLOSET_IDS.filter(x => x !== cid);
  else MODAL_CLOSET_IDS.push(cid);
  if (CURRENT_SNAP) renderModalClosetChips(CURRENT_SNAP.all_closet);
}

async function renderMannequinNow(backend = '') {
  if (!CURRENT_SNAP) return;
  const stage = document.getElementById('mannequinStage');
  const btn = document.getElementById('restyleBtn');
  const proBtn = document.getElementById('upgradeProBtn');
  const turnBtn = document.getElementById('turnaroundBtn');
  const badge = document.getElementById('mannequinBadge');
  btn.disabled = proBtn.disabled = turnBtn.disabled = true;
  const label = backend === 'nb_pro' ? 'NB Pro (~12s, cached forever)' : backend === 'bfl_2x2' ? '2x2 4-angle sheet (FLUX.2 Pro)' : 'FLUX.2 Pro (uses BFL credits, cached after)';
  stage.innerHTML = `<div class="shimmer"><div class="spinner"></div>Rendering ${label}...</div>`;
  const shoes = document.getElementById('modalShoeSel').value;
  const res = await api('/api/mannequin', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ item_id: CURRENT_SNAP.item.id, closet_ids: MODAL_CLOSET_IDS, shoes, backend }),
  });
  btn.disabled = proBtn.disabled = turnBtn.disabled = false;
  if (res.ok) {
    stage.innerHTML = `<img src="${res.mannequin_url}?t=${Date.now()}" alt="AI Mannequin outfit preview">`;
    badge.textContent = `${res.backend || 'ok'} · ${res.cached ? 'cached' : (res.seconds + 's')}`;
  } else {
    stage.innerHTML = `<div class="shimmer">Could not render mannequin: ${esc(res.error || 'unknown')}</div>`;
  }
}

function renderModalDetails(snap) {
  const it = snap.item;
  const v = snap.verdict;
  const opts = allBoardNames().map(b => `<option value="${esc(b)}"${b === it.board ? ' selected' : ''}>${esc(b)}</option>`).join('');
  document.getElementById('detailPane').innerHTML = `
    <div class="detail-top">
      <div style="display:flex;gap:8px;align-items:center">
        <select id="modalBoardPick" class="board-pick" style="background:var(--stone);color:var(--ink)">${opts}</select>
        <button class="prospect-btn ${it.prospected ? 'saved' : ''}" onclick="toggleProspect(this, '${esc(it.listing_key)}')">
          ${it.prospected ? 'Prospected ✓' : 'Prospect'}
        </button>
      </div>
      <button class="close-btn" onclick="document.getElementById('snapModal').close()" aria-label="Close">×</button>
    </div>

    <div class="listing-head">
      <img class="listing-thumb" src="${it.photo}" alt="">
      <div>
        <h3 class="listing-title">${esc(it.title || 'Untitled listing')}</h3>
        <div class="listing-sub">
          <strong>${fmtPrice(it.price)}</strong> · ${esc(it.brand || 'Unbranded')} · Size ${esc(it.size || '?')} · ${esc(it.source)}
          ${it.url ? `· <a href="${esc(it.url)}" target="_blank" rel="noopener noreferrer">Open listing ↗</a>` : ''}
        </div>
      </div>
    </div>

    <div class="verdict-box">
      <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
        <span class="pill ${esc(v.verdict)}">${esc(v.verdict)} (${v.score})</span>
        <span class="pill ${esc(v.price_verdict)}">${esc(v.price_verdict)}</span>
        <button class="chip" style="margin-left:auto;padding:4px 10px;font-size:12px" onclick="document.getElementById('snapModal').close();findSimilar(${it.id})">🔍 More like this</button>
      </div>
      <div class="quote">“${esc(v.one_liner)}”</div>
      <div class="pillars">
        <div><strong>1. Brand &amp; Vibe</strong>${esc(v.brand_read)}</div>
        <div><strong>2. Price &amp; Quality</strong>${esc(v.price_note)}</div>
        <div><strong>3. Fit &amp; Fabric</strong>${esc(v.fit_note)}</div>
        <div><strong>4. Archetype &amp; Closet</strong>${esc(v.archetype_note)}</div>
      </div>
      <div class="caveat">Note: AI mannequin shows silhouette, color, and styling vibe only - always verify actual measurements before buying.</div>
    </div>

    <div>
      <div class="restyle-label" style="margin-bottom:8px">Recommended with your current wardrobe</div>
      <div class="paired-strip">
        ${snap.paired_closet.map(c => `<div class="paired-mini"><img src="${c.photo}" alt=""><span>${esc(c.name)}</span></div>`).join('')}
      </div>
    </div>`;
}

/* Prospects Page: grouped by Style Thread, orthogonally filterable by garment category */
async function loadProspects() {
  const data = await api('/api/closet');
  CLOSET_DATA = data;
  renderProspects();
}

function renderProspects() {
  const data = CLOSET_DATA;
  const el = document.getElementById('view-prospects');
  if (!data || !data.prospects.length) {
    el.innerHTML = '<div class="section-box"><h2>No prospects yet</h2><p style="color:var(--muted)">Save pieces from Explore into a Style Thread.</p></div>';
    return;
  }
  const cats = ['', 'outerwear', 'pants', 'knits', 'tops', 'accessories'];
  const catBar = `<div style="display:flex;gap:10px;align-items:center;margin-bottom:14px;flex-wrap:wrap">
    <span style="font:11px var(--mono);color:var(--muted);text-transform:uppercase">Category</span>
    ${cats.map(c => `<button class="chip ${PROSPECT_CAT === c ? 'active' : ''}" onclick="PROSPECT_CAT='${c}';renderProspects()">${c ? c[0].toUpperCase() + c.slice(1) : 'All'}</button>`).join('')}
  </div>`;
  const sections = data.boards.map(b => {
    const items = (data.by_board[b] || []).filter(it => !PROSPECT_CAT || it.category === PROSPECT_CAT);
    if (!items.length) return '';
    return `
      <div class="section-box">
        <h2>${esc(b)} (${items.length})</h2>
        <div class="masonry" style="margin-top:14px">
          ${items.map(it => pinCardHtml({ ...it, prospected: true, source: it.listing_key.split(':')[0] })).join('')}
        </div>
      </div>`;
  }).join('');
  el.innerHTML = catBar + (sections || '<p style="color:var(--muted)">No saved pieces in this category yet.</p>');
}

/* Closet, Outfit Visualizer & Running Taste Profile */
async function loadCloset() {
  const data = await api('/api/closet');
  CLOSET_DATA = data;
  const tp = data.taste_profile;
  document.getElementById('view-closet').innerHTML = `
    <div class="section-box">
      <div class="taste-grid">
        <div>
          <div class="restyle-label">Running Background Taste Model</div>
          <h2>${esc(tp.archetype)}</h2>
          <p style="margin:6px 0 10px">${esc(tp.what_it_says)}</p>
          <div style="font:12.5px var(--mono);color:var(--muted)">${esc(tp.body_rules)}</div>
        </div>
        <div style="background:var(--bg);border:1px solid var(--rule);border-radius:12px;padding:14px 16px">
          <div class="restyle-label">Active Wardrobe Gaps</div>
          <ul style="margin:6px 0 10px;padding-left:18px;font-size:13.5px">
            ${tp.gaps.map(g => `<li style="margin-bottom:6px">${esc(g)}</li>`).join('')}
          </ul>
          <div style="font:11.5px var(--mono);color:var(--muted)">
            Signals: ${tp.signals.closet_photos} closet · ${tp.signals.inspo_photos} inspo · ${tp.signals.active_prospects} prospects · ${tp.signals.past_votes} swipes
          </div>
        </div>
      </div>
    </div>

    <div class="section-box">
      <h2>My Real Closet (${data.closet.length} pieces) &amp; Outfit Visualizer</h2>
      <p style="color:var(--muted);margin:0 0 10px">Click pieces below to select an outfit, then render it full-body on the studio mannequin (no cutouts).</p>
      <div class="studio-grid">
        <div>
          <div class="studio-preview" id="studioPreview">
            <div class="shimmer">Select 2-3 pieces and click <strong>Visualize Outfit</strong></div>
          </div>
          <div style="display:flex;gap:8px;margin-top:10px">
            <select id="studioShoes" style="flex:1;padding:7px;border:1px solid var(--rule);border-radius:8px;background:var(--bg);font-size:13px">
              <option value="black leather lug-sole derbies">Black lug-sole derbies</option>
              <option value="dark brown suede clogs (Birkenstock Boston style)">Brown suede clogs</option>
              <option value="stealth black technical trail sneakers">Black trail sneakers</option>
              <option value="old beat-up black Vans">Beat-up black Vans (current)</option>
            </select>
            <button class="restyle-btn" id="studioGoBtn" onclick="renderStudioOutfit()">Visualize Outfit</button>
          </div>
        </div>
        <div class="closet-grid" id="studioClosetGrid">
          ${data.closet.map(c => `
            <div class="closet-card ${STUDIO_IDS.includes(c.id) ? 'picked' : ''}" onclick="toggleStudioPiece('${c.id}', this)">
              <img src="${c.photo}" alt="">
              <div class="cap"><div class="slot">${esc(c.slot)}</div>${esc(c.name)}</div>
            </div>`).join('')}
        </div>
      </div>
    </div>`;
}

function toggleStudioPiece(cid, el) {
  if (STUDIO_IDS.includes(cid)) STUDIO_IDS = STUDIO_IDS.filter(x => x !== cid);
  else STUDIO_IDS.push(cid);
  el.classList.toggle('picked', STUDIO_IDS.includes(cid));
}

async function renderStudioOutfit() {
  if (!STUDIO_IDS.length) return;
  const box = document.getElementById('studioPreview');
  const btn = document.getElementById('studioGoBtn');
  btn.disabled = true;
  box.innerHTML = '<div class="shimmer"><div class="spinner"></div>Rendering your outfit on a 6\'3" mannequin (~8s)...</div>';
  const shoes = document.getElementById('studioShoes').value;
  const res = await api('/api/mannequin', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ item_id: null, closet_ids: STUDIO_IDS, shoes }),
  });
  btn.disabled = false;
  box.innerHTML = res.ok
    ? `<img src="${res.mannequin_url}?t=${Date.now()}" alt="Outfit preview">`
    : `<div class="shimmer">Error: ${esc(res.error || 'unknown')}</div>`;
}

async function loadInspo() {
  const data = CLOSET_DATA || await api('/api/closet');
  CLOSET_DATA = data;
  document.getElementById('view-inspo').innerHTML = data.inspo.map(ins => `
    <div class="pin">
      <div class="pin-frame" onclick="findByInspo('${esc(ins.id)}')" title="Find matching listings & brands"><img src="${ins.photo}" loading="lazy" alt=""></div>
      <div class="pin-foot">
        <div class="pin-caption">${esc(ins.label)}</div>
        <button class="lens-btn" title="Reverse image search" onclick="findByInspo('${esc(ins.id)}')">📷</button>
      </div>
    </div>`).join('');
}

async function loadFlagged() {
  const data = await api('/api/flagged');
  document.getElementById('navFlagged').textContent = data.items.length ? `Flagged (${data.items.length})` : 'Flagged';
  const el = document.getElementById('view-flagged');
  if (!data.items.length) {
    el.innerHTML = '<div class="section-box"><h2>No flagged AI or dropship photos</h2><p style="color:var(--muted)">Everything scanned so far passed as real secondhand photography.</p></div>';
    return;
  }
  el.innerHTML = `
    <div class="section-box">
      <h2>Quarantined AI-Generated &amp; Dropship Photos (${data.items.length})</h2>
      <p style="color:var(--muted);margin:0 0 14px">Auto-hidden from Explore. Inspect below and click <strong>Restore</strong> if any is a real listing.</p>
      <div style="display:grid;gap:12px">
        ${data.items.map(it => `
          <div style="display:grid;grid-template-columns:110px 1fr auto;gap:14px;align-items:center;background:var(--bg);border:1px solid var(--rule);border-radius:12px;padding:10px 14px">
            <img src="${it.photo}" style="width:110px;height:130px;object-fit:cover;border-radius:8px" alt="">
            <div>
              <div style="display:flex;gap:8px;align-items:center;margin-bottom:4px">
                <span class="pill PASS">${esc(it.label)} (${it.confidence}%)</span>
                <strong>${fmtPrice(it.price)}</strong> · ${esc(it.brand || 'Unbranded')} · ${esc(it.source)}
              </div>
              <div style="font-weight:600;margin-bottom:4px">${esc(it.title)}</div>
              <div style="font-size:13px;color:var(--muted)">${esc(it.reason)}</div>
            </div>
            <button class="chip" onclick="unflagPin('${esc(it.listing_key)}')">Restore to Explore</button>
          </div>`).join('')}
      </div>
    </div>`;
}

async function unflagPin(key) {
  await api('/api/unflag', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ listing_key: key }) });
  loadFlagged();
}

async function reloadCohorts() {
  await api('/api/cohort/reload', { method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}' });
  if (VIEW === 'blind') loadBlindQueue();
  else loadFeed();
}

async function loadBlindQueue() {
  const data = await api('/api/blind_queue');
  BLIND_COHORT = data.cohort_id || '';
  BLIND_QUEUE = data.items || [];
  BLIND_RATED = data.rated || 0;
  BLIND_REMAINING = data.remaining || 0;
  renderBlindCard();
}

function renderBlindCard() {
  const root = document.getElementById('view-blind');
  if (!BLIND_COHORT) {
    root.innerHTML = `
      <div class="section-box" style="max-width:760px">
        <h2>Fresh Cohort &amp; Blind Evaluation</h2>
        <p style="margin:6px 0 12px;color:var(--muted)">No fresh cohort ingested yet. Once Grokbot saves listings to <code>.cache/fresh_cohort_dec29.jsonl</code>, run:</p>
        <pre style="background:var(--paper);border:1px solid var(--rule);padding:10px 12px;font:13px var(--mono);overflow:auto">cd discovery_lab &amp;&amp; /usr/local/bin/python3 ingest_cohort.py ../.cache/fresh_cohort_dec29.jsonl --cohort dec29</pre>
        <button class="restyle-btn" style="margin-top:10px" onclick="reloadCohorts()">Reload cohorts</button>
      </div>`;
    return;
  }
  const it = BLIND_QUEUE[0];
  if (!it) {
    root.innerHTML = `
      <div class="section-box" style="max-width:760px">
        <h2>Blind Eval complete for cohort <code>${esc(BLIND_COHORT)}</code></h2>
        <p style="color:var(--muted)">You rated <strong>${BLIND_RATED}</strong> fresh items. Open metrics below to inspect frozen model performance.</p>
        <div style="display:flex;gap:10px;margin-top:10px">
          <button class="restyle-btn" onclick="showBlindMetrics()">Show frozen metrics</button>
          <button class="c-chip" onclick="reloadCohorts()">Reload cohorts</button>
        </div>
        <div id="blindMetricsBox" style="margin-top:14px"></div>
      </div>`;
    return;
  }
  root.innerHTML = `
    <div class="section-box" style="max-width:980px">
      <div style="display:flex;justify-content:space-between;align-items:baseline;gap:12px;border-bottom:1px solid var(--rule);padding-bottom:10px;margin-bottom:16px">
        <div>
          <h2 style="margin:0">Blind Eval · cohort <code>${esc(BLIND_COHORT)}</code></h2>
          <div style="color:var(--muted);font-size:14px">Model scores and arms are hidden while rating. Keys: <code>L</code> Like · <code>P</code> Pass · <code>S</code> Like + Prospect · <code>M</code> Mannequin</div>
        </div>
        <div style="font:13px var(--mono);color:var(--muted)">${BLIND_RATED} rated · ${BLIND_REMAINING} left</div>
      </div>
      <div style="display:grid;grid-template-columns:minmax(260px,420px) 1fr;gap:26px;align-items:start">
        <div style="border:1px solid var(--rule);background:var(--paper)">
          <img src="${it.photo}" alt="" style="width:100%;max-height:540px;object-fit:contain;display:block">
        </div>
        <div style="display:flex;flex-direction:column;gap:12px">
          <h3 style="margin:0;font:bold 22px/1.25 var(--serif)">${esc(it.title || it.brand || 'Untitled listing')}</h3>
          <div style="font:14px var(--mono);color:var(--muted)">${esc(it.brand || 'Unbranded')} · ${fmtPrice(it.price)} · Size ${esc(it.size || '?')} · ${esc(it.source)}</div>
          <div style="display:flex;flex-wrap:wrap;gap:10px;margin-top:8px">
            <button class="restyle-btn" style="background:var(--buy-ink);border-color:var(--buy-ink);padding:8px 18px" onclick="voteBlind(1, false)">Like (L)</button>
            <button class="prospect-btn" style="padding:8px 18px" onclick="voteBlind(1, true)">Like + Prospect (S)</button>
            <button class="c-chip" style="padding:8px 18px" onclick="voteBlind(-1, false)">Pass (P)</button>
            <button class="c-chip" style="padding:8px 14px" onclick="openSnapshot(${it.id})">Studio Mannequin (M)</button>
          </div>
          ${it.url ? `<div style="margin-top:4px"><a href="${esc(it.url)}" target="_blank" rel="noopener noreferrer">Open original ${esc(it.source)} listing ↗</a></div>` : ''}
          <div style="border-top:1px solid var(--rule);padding-top:12px;margin-top:16px">
            <button class="c-chip" onclick="showBlindMetrics()">Peek frozen cohort metrics</button>
            <div id="blindMetricsBox" style="margin-top:10px"></div>
          </div>
        </div>
      </div>
    </div>`;
}

async function voteBlind(label, alsoProspect) {
  const it = BLIND_QUEUE[0];
  if (!it) return;
  BLIND_QUEUE.shift();
  BLIND_RATED += 1;
  BLIND_REMAINING = Math.max(0, BLIND_REMAINING - 1);
  renderBlindCard();
  await api('/api/cohort_vote', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({
      cohort_id: it.cohort_id,
      listing_key: it.listing_key,
      label,
      arm: it.arm,
      prospect_board: alsoProspect ? 'Outfits' : '',
    }),
  });
  if (BLIND_QUEUE.length === 0 && BLIND_REMAINING > 0) loadBlindQueue();
}

async function showBlindMetrics() {
  const box = document.getElementById('blindMetricsBox');
  if (!box) return;
  box.innerHTML = '<div style="color:var(--muted)">Computing frozen cohort metrics...</div>';
  const m = await api('/api/cohort_metrics?cohort=' + encodeURIComponent(BLIND_COHORT));
  if (m.status) {
    box.innerHTML = `<div style="font:13.5px var(--mono);color:var(--muted)">${esc(m.status)} (${m.rated || 0} rated so far)</div>`;
    return;
  }
  const rows = Object.entries(m.models || {}).map(([name, s]) =>
    `<tr><td><strong>${esc(name)}</strong></td><td>${s.auc}</td><td>${s.ap}</td><td>${s.ndcg20}</td></tr>`
  ).join('');
  const arms = Object.entries(m.arm_precision || {}).map(([a, s]) =>
    `${esc(a)}: ${s.likes}/${s.n} (${(s.rate * 100).toFixed(1)}%)`
  ).join(' · ');
  const ci = m.moda_vs_siglip_ci ? `MODA - SigLIP AUC Δ: ${m.moda_vs_siglip_ci.auc_delta[0]} (95% CI [${m.moda_vs_siglip_ci.auc_delta[1]}, ${m.moda_vs_siglip_ci.auc_delta[2]}])` : '';
  box.innerHTML = `
    <div style="font:13.5px var(--mono);background:var(--paper);border:1px solid var(--rule);padding:10px 12px">
      <div>n=${m.rated} · likes=${m.likes} · base rate=${(m.base_rate * 100).toFixed(1)}%</div>
      <table style="width:100%;border-collapse:collapse;margin:8px 0;text-align:left">
        <thead><tr><th>Model</th><th>ROC-AUC</th><th>AP</th><th>NDCG@20</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
      ${ci ? `<div style="margin-bottom:6px">${esc(ci)}</div>` : ''}
      <div>Blind arm hit rates: ${arms}</div>
    </div>`;
}

document.addEventListener('keydown', e => {
  if (VIEW !== 'blind') return;
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes((e.target || {}).tagName)) return;
  if (document.getElementById('snapModal').open) return;
  const k = (e.key || '').toLowerCase();
  if (k === 'l') voteBlind(1, false);
  else if (k === 'p') voteBlind(-1, false);
  else if (k === 's') voteBlind(1, true);
  else if (k === 'm' && BLIND_QUEUE[0]) openSnapshot(BLIND_QUEUE[0].id);
});

/* Wire Controls */
document.getElementById('cohortSel').addEventListener('change', () => { if (VIEW === 'explore') loadFeed(); });
document.querySelectorAll('.nav-btn[data-view]').forEach(b => b.addEventListener('click', () => setView(b.dataset.view)));
document.getElementById('restyleBtn').addEventListener('click', () => renderMannequinNow(''));

document.getElementById('lensUploadBtn').addEventListener('click', () => document.getElementById('lensFileInput').click());
document.getElementById('lensFileInput').addEventListener('change', async e => {
  const file = e.target.files && e.target.files[0];
  if (!file) return;
  const btn = document.getElementById('lensUploadBtn');
  btn.textContent = '...';
  btn.disabled = true;
  const reader = new FileReader();
  reader.onload = async () => {
    const res = await api('/api/lens', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ image: reader.result, label: file.name.replace(/\.[^.]+$/, '') }),
    });
    btn.textContent = '📷 Lens';
    btn.disabled = false;
    e.target.value = '';
    if (res.ok && res.lens_id) {
      SEED_ID = null;
      INSPO_ID = '';
      LENS_ID = res.lens_id;
      if (VIEW !== 'explore') setView('explore');
      else loadFeed();
    }
  };
  reader.readAsDataURL(file);
});

document.getElementById('prefaceForm').addEventListener('submit', async e => {
  e.preventDefault();
  const preface = document.getElementById('prefaceInput').value.trim();
  const maxP = document.getElementById('maxPriceSel').value;
  if (preface) {
    api('/api/session', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ preface, category: CATEGORY, max_price: maxP && maxP !== 'bands' ? Number(maxP) : null }) });
  }
  if (VIEW !== 'explore') setView('explore');
  else loadFeed();
});

document.getElementById('maxPriceSel').addEventListener('change', () => { if (VIEW === 'explore') loadFeed(); });
document.getElementById('strictFit').addEventListener('change', () => { if (VIEW === 'explore') loadFeed(); });

document.querySelectorAll('.subbar .chip').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.subbar .chip').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    CATEGORY = btn.dataset.preset === 'all' ? '' : btn.dataset.preset;
    SEED_ID = null;
    loadFeed();
  });
});

// Close modals on backdrop click
document.getElementById('snapModal').addEventListener('click', e => {
  if (e.target === e.currentTarget) e.currentTarget.close();
});
document.getElementById('threadModal').addEventListener('click', e => {
  if (e.target === e.currentTarget) e.currentTarget.close();
});
document.getElementById('newThreadForm').addEventListener('submit', async e => {
  e.preventDefault();
  const res = await api('/api/threads', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({
      emoji: document.getElementById('thEmoji').value,
      name: document.getElementById('thName').value,
      keywords: document.getElementById('thKeywords').value,
      vibe_note: document.getElementById('thNote').value,
    }),
  });
  if (res.ok) {
    document.getElementById('threadModal').close();
    ACTIVE_THREAD = res.thread.slug;
    await loadThreads();
    loadFeed();
  }
});

loadThreads().then(() => loadFeed());
