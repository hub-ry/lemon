let VIEW = 'explore';
let CATEGORY = '';
let PROSPECT_CAT = '';
let SEED_ID = null;
let INSPO_ID = '';
let LENS_ID = '';
let CLOSET_DATA = null;
let CURRENT_SNAP = null;
let MODAL_CLOSET_IDS = [];
let closetFilter = 'both';
const studioSelection = new Set();
let BLIND_QUEUE = [];
let BLIND_COHORT = '';
let BLIND_RATED = 0;
let BLIND_REMAINING = 0;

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

let LAST_FEED_IDS = [];

function setView(v) {
  VIEW = v;
  document.getElementById('tools').hidePopover();
  document.getElementById('toolsBtn').classList.toggle('selected', !!document.querySelector('#tools [data-view="' + v + '"]'));
  document.querySelectorAll('.nav-btn[data-view]').forEach(b => {
    b.classList.toggle('active', b.dataset.view === v);
    if (b.dataset.view === v) b.setAttribute('aria-current', 'page');
    else b.removeAttribute('aria-current');
  });
  window.scrollTo(0, 0);
  ['explore', 'peak', 'gems', 'blind', 'prospects', 'closet', 'inspo', 'flagged'].forEach(name => {
    document.getElementById('view-' + name).classList.toggle('hidden', name !== v);
  });
  document.getElementById('subbar').classList.toggle('hidden', v !== 'explore');
  if (v !== 'explore') document.getElementById('lensStrip').classList.add('hidden');
  if (v === 'explore') loadFeed();
  else if (v === 'peak') loadPeakGallery();
  else if (v === 'gems') loadGems();
  else if (v === 'blind') loadBlindQueue();
  else if (v === 'prospects') loadProspects();
  else if (v === 'closet') loadCloset();
  else if (v === 'inspo') loadInspo();
  else if (v === 'flagged') loadFlagged();
}

// Keep rank order across the first row as the photos load.
const pinSizes = new ResizeObserver(entries => {
  for (const {target, contentRect} of entries) {
    if (contentRect.height) target.style.gridRowEnd = 'span ' + Math.ceil((contentRect.height + 16) / 4);
  }
});
const pinChanges = new MutationObserver(records => {
  for (const record of records) {
    for (const node of record.addedNodes) {
      if (!(node instanceof Element)) continue;
      if (node.matches('.pin')) pinSizes.observe(node);
      node.querySelectorAll('.pin').forEach(pin => pinSizes.observe(pin));
    }
    for (const node of record.removedNodes) {
      if (!(node instanceof Element)) continue;
      if (node.matches('.pin')) pinSizes.unobserve(node);
      node.querySelectorAll('.pin').forEach(pin => pinSizes.unobserve(pin));
    }
  }
});
pinChanges.observe(document.body, {subtree: true, childList: true});

function listingUrl(url) {
  try {
    const link = new URL(url);
    if (['http:', 'https:'].includes(link.protocol)) return link.href;
  } catch {}
  return '';
}

function fitLink(it, detail = false) {
  const check = it.fit_check;
  const label = esc(it.size || 'Check fit');
  if (!check) return esc(it.size || '?');
  return `<button class="fit-link" data-action="ask-fit" title="${esc(check.reason)}"
    data-message="${esc(check.message)}" data-url="${esc(listingUrl(it.url))}"
    aria-label="Ask seller for measurements. ${esc(check.reason)}">${detail ? 'Draft message' : label + ' ?'}</button>`;
}

function askFit(button) {
  document.getElementById('sellerReason').textContent = button.title;
  document.getElementById('sellerDraft').value = button.dataset.message;
  const link = document.getElementById('sellerListing');
  link.hidden = !button.dataset.url;
  link.href = button.dataset.url;
  document.getElementById('sellerStatus').textContent = 'Copy the draft and send it on the marketplace.';
  document.getElementById('sellerDialog').showModal();
}

async function copyDraft() {
  const text = document.getElementById('sellerDraft');
  const status = document.getElementById('sellerStatus');
  try {
    await navigator.clipboard.writeText(text.value);
    status.textContent = 'Copied. Paste it into a message on the listing.';
  } catch {
    text.focus();
    text.select();
    status.textContent = 'Select Copy, then paste it on the listing.';
  }
}

function pinCardHtml(it) {
  const label = it.brand || it.source;
  const quip = it.quip ? `<div class="pin-quip ${esc(it.quip.tone)}">${esc(it.quip.text)}</div>` : '';
  return `
    <div class="pin ${it.prospected ? 'is-prospected' : ''}" data-id="${it.id}" data-key="${esc(it.listing_key)}" data-category="${esc(it.category)}" data-price="${it.price}">
      <div class="pin-frame">
        <button class="pin-open" data-action="open-snapshot" data-id="${it.id}" data-key="${esc(it.listing_key)}">
          <img src="${it.photo}" loading="lazy" alt="${esc(it.title || label)}">
        </button>
        <button class="prospect-btn ${it.prospected ? 'saved' : ''}" data-action="toggle-prospect" data-key="${esc(it.listing_key)}">
          ${it.prospected ? 'Prospect ✓' : 'Add to Prospects'}
        </button>
      </div>
      <div class="pin-foot">
        <div class="pin-caption" title="${esc(it.title)}"><strong>${fmtPrice(it.price)}</strong> · ${fitLink(it)} <span>· ${esc(label)}</span></div>
        <button class="pin-more" aria-label="Options for ${esc(label)}" data-action="options">•••</button>
      </div>
      ${quip}
    </div>`;
}

const itemMenu = document.getElementById('itemMenu');
function openOptions(btn) {
  const pin = btn.closest('.pin');
  const key = esc(pin.dataset.key);
  const saved = pin.classList.contains('is-prospected');
  const note = pin.querySelector('.pin-quip')?.textContent;
  pin.append(itemMenu);
  itemMenu.innerHTML = `
    ${note ? `<p>${esc(note)}</p>` : ''}
    <button class="${saved ? 'saved' : ''}" data-action="toggle-prospect" data-key="${key}">${saved ? 'Remove from Prospects' : 'Add to Prospects'}</button>
    <button data-action="dismiss-pin" data-key="${key}">Hide listing</button>`;
  itemMenu.showPopover({source: btn});
  const r = btn.getBoundingClientRect();
  itemMenu.style.left = Math.max(8, r.right - itemMenu.offsetWidth) + 'px';
  itemMenu.style.top = (r.bottom + itemMenu.offsetHeight + 8 < innerHeight ? r.bottom : r.top - itemMenu.offsetHeight) + 'px';
  itemMenu.querySelector('button').focus({preventScroll: true});
}

let searchCategory = '';
function highlightCategory(category) {
  document.querySelectorAll('[data-preset]').forEach(btn => {
    const active = btn.dataset.preset === (category || 'all');
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', String(active));
  });
}

let feedRequest = 0;
async function loadFeed() {
  const request = ++feedRequest;
  const q = document.getElementById('prefaceInput').value.trim();
  const maxP = document.getElementById('maxPriceSel').value;
  const strict = document.getElementById('strictFit').checked ? '1' : '0';
  const cohort = document.getElementById('cohortSel').value;
  const params = new URLSearchParams({ q, category: CATEGORY, max_price: maxP, strict_fit: strict, cohort });
  if (activeRequest && activeRequest.text === q && !LENS_ID && !INSPO_ID) {
    params.delete('q');
    params.set('request_id', activeRequest.id);
  }
  if (SEED_ID !== null) params.set('seed_id', String(SEED_ID));
  if (INSPO_ID) params.set('inspo_id', INSPO_ID);
  if (LENS_ID) params.set('lens_id', LENS_ID);
  document.getElementById('filtersBtn').classList.toggle('filtered', maxP !== 'bands' || strict === '0' || cohort !== 'all');
  const data = await api('/api/feed?' + params);
  if (request !== feedRequest) return;
  searchCategory = data.parsed_nudge.category || '';
  highlightCategory(searchCategory || CATEGORY);
  LAST_FEED_IDS = [...data.items, ...data.similar].map(it => it.id);
  document.getElementById('navProspects').title = data.prospect_count ? `Prospects (${data.prospect_count})` : 'Prospects';
  document.getElementById('navGems').textContent = data.gems_count ? `Hidden Gems (${data.gems_count})` : 'Hidden Gems';
  document.getElementById('navFlagged').textContent = data.flagged_count ? `Flagged (${data.flagged_count})` : 'Flagged';
  document.getElementById('navBlind').textContent = data.fresh_count ? `Blind Eval (${data.fresh_count})` : 'Blind Eval';
  document.getElementById('feedMeta').textContent = `${data.total} items`;
  document.getElementById('seedBadge').innerHTML = data.seed
    ? `<button class="chip seed-chip" data-action="clear-lens">${esc(data.seed.slice(0, 32))} ×</button>`
    : '';
  renderLensStrip(data);
  const el = document.getElementById('view-explore');
  el.classList.toggle('masonry', !data.request);
  if (data.request) {
    el.innerHTML = requestResults(data);
    return;
  }
  el.innerHTML = data.items.length
    ? data.items.map(pinCardHtml).join('')
    : '<p style="color:var(--muted);padding:24px 0">No matches. Try clearing your filters.</p>';
}

const addPeak = document.getElementById('addPeak');
const peakModel = document.getElementById('peakBackendSel');
const peakStatus = document.getElementById('peakStatus');
const peakGallery = document.getElementById('peakGallery');

async function loadPeakGallery() {
  if (addPeak.disabled) return;
  addPeak.disabled = true;
  try {
    const {outfits, earlier_renders: earlier} = await api('/api/peak_outfits');
    peakGallery.innerHTML = peakCards(outfits);
    peakStatus.textContent = outfits.length || earlier.length ? '' : 'Choose Add new to generate up to three looks.';
    const archive = document.getElementById('earlierRenders');
    archive.hidden = !earlier.length;
    archive.open = !outfits.length;
    archive.querySelector('.peak-grid').innerHTML = earlier.map(url => `
      <button class="peak-stage" data-action="peak-detail" data-peak-id="${esc(url)}">
        <img loading="lazy" src="${esc(url)}" alt="Open earlier render">
      </button>`).join('');
  } catch {
    peakStatus.textContent = 'Could not load the gallery. Reopen Peak to retry.';
  } finally {
    addPeak.disabled = false;
  }
}

addPeak.addEventListener('click', async () => {
  if (addPeak.disabled) return;
  addPeak.disabled = peakModel.disabled = true;
  peakStatus.textContent = 'Generating up to three new looks…';
  try {
    const res = await api('/api/peak_outfits', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ item_ids: LAST_FEED_IDS, max_outfits: 3, render: true, backend: peakModel.value }),
    });
    if (!res.ok) {
      peakStatus.textContent = res.error || 'No outfits generated.';
      return;
    }
    peakGallery.insertAdjacentHTML('afterbegin', peakCards(res.outfits));
    peakStatus.textContent = res.outfits.some(o => !o.mannequin_url)
      ? 'Some previews were unavailable. The outfit pieces are saved.' : '';
  } catch {
    peakStatus.textContent = 'Connection interrupted. Reopen Peak to check for saved looks.';
  } finally {
    addPeak.disabled = peakModel.disabled = false;
  }
});

function peakPiece(item) {
  const photo = item.photo ? `<img loading="lazy" src="${esc(item.photo)}" alt="">` : '';
  if (item.kind === 'closet') {
    return `<div class="peak-piece">${photo}<span>${esc(item.name.split('(')[0].trim())} · Owned</span></div>`;
  }
  const caption = `<span><strong>${esc(item.brand || 'Vintage')}</strong> · ${fmtPrice(item.price)}</span>`;
  if (item.id == null) return `<div class="peak-piece">${caption} · Unavailable</div>`;
  return `<button type="button" class="peak-piece" data-action="open-snapshot" data-id="${item.id}"
    data-key="${esc(item.listing_key)}">${photo}${caption}</button>`;
}

function peakCards(outfits) {
  return outfits.map(o => `
    <article class="peak-card" data-action="peak-detail" data-peak-id="${esc(o.peak_id)}">
      <button class="peak-stage" aria-label="View ${esc(o.title)}">
        ${o.mannequin_url
          ? `<img loading="lazy" src="${esc(o.mannequin_url)}" alt="${esc(o.title)}">`
          : `<div class="peak-fallback" title="${esc(o.render_error || 'Preview unavailable')}">
              ${[...o.items, ...o.closet_items].filter(it => it.photo).map(it => `<img loading="lazy" src="${esc(it.photo)}" alt="${esc(it.title || it.name)}">`).join('')}
            </div>`}
      </button>
      <div class="peak-body">
        <div class="peak-title-row">
          <h3>${esc(o.title)}</h3>
          <strong>${fmtPrice(o.total_price)}</strong>
        </div>
        <p style="margin:0;font-size:14px;color:var(--muted)">${esc(o.note)}</p>
        <div class="peak-pieces">
          ${[...o.items, ...o.closet_items].map(peakPiece).join('')}
        </div>
      </div>
    </article>`).join('');
}

const peakDetail = document.getElementById('peakDetail');
const deletePeak = document.getElementById('deletePeak');
const peakError = document.getElementById('peakError');
let selectedPeak = null;

function openPeakDetail(card) {
  selectedPeak = card;
  const preview = card.querySelector('.peak-stage > img') || card.querySelector(':scope > img');
  const original = document.getElementById('peakOriginal');
  original.hidden = !preview;
  if (preview) original.href = preview.src;
  const photo = preview || card.querySelector('.peak-fallback');
  document.getElementById('peakPreview').replaceChildren(photo.cloneNode(true));
  document.getElementById('peakHeading').textContent = card.querySelector('h3')?.textContent || 'Earlier render';
  const contents = document.getElementById('peakContents');
  contents.replaceChildren();
  const body = card.querySelector('.peak-body');
  if (body) {
    for (const node of body.querySelectorAll('.peak-title-row strong, p, .peak-pieces')) {
      contents.append(node.cloneNode(true));
    }
  }
  peakError.textContent = '';
  peakDetail.showModal();
  peakDetail.scrollTop = 0;
}

peakDetail.addEventListener('click', e => {
  if (e.target === peakDetail) peakDetail.close();
});
deletePeak.addEventListener('click', async () => {
  const card = selectedPeak;
  deletePeak.disabled = true;
  try {
    const res = await api('/api/peak_outfits/delete', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({peak_id: card.dataset.peakId}),
    });
    if (!res.ok) throw new Error('Delete failed');
    if (card === selectedPeak) peakDetail.close();
    card.remove();
    const archive = document.getElementById('earlierRenders');
    archive.hidden = !archive.querySelector('.peak-stage');
    if (!peakGallery.childElementCount) {
      archive.open = !archive.hidden;
      if (archive.hidden) peakStatus.textContent = 'Choose Add new to generate up to three looks.';
    }
  } catch {
    if (card === selectedPeak) peakError.textContent = 'Could not delete this look. Reopen Peak and try again.';
  } finally {
    deletePeak.disabled = false;
  }
});

async function loadGems() {
  const maxP = document.getElementById('maxPriceSel').value;
  const strict = document.getElementById('strictFit').checked ? '1' : '0';
  const params = new URLSearchParams({ gems: '1', max_price: maxP, strict_fit: strict });
  const data = await api('/api/feed?' + params);
  document.getElementById('navGems').textContent = data.gems_count ? `Hidden Gems (${data.gems_count})` : 'Hidden Gems';
  const el = document.querySelector('#view-gems .masonry');
  el.innerHTML = data.items.length
    ? data.items.map(pinCardHtml).join('')
    : '<p style="color:var(--muted);padding:24px 0">No hidden gems in this price band right now.</p>';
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
  const chips = data.request ? [] : (data.parsed_nudge && data.parsed_nudge.chips) || [];
  if (chips.length) {
    parts.push('<span style="font:11px var(--mono);color:var(--muted);text-transform:uppercase">Nudge</span>');
    chips.forEach(c => parts.push(`<span class="brand-pill">${esc(c.label)}</span>`));
    parts.push('<button class="chip" style="font-size:12.5px" data-action="clear-nudge">clear</button>');
  }
  const brands = data.discovered_brands || [];
  if (brands.length) {
    parts.push(`<span style="font:11px var(--mono);color:var(--muted);text-transform:uppercase;margin-left:${chips.length ? '10px' : '0'}">Brands</span>`);
    brands.forEach(b => {
      const med = b.median_price ? ` · ~$${Math.round(b.median_price)}` : '';
      const tag = b.is_new ? 'NEW ' : '';
      parts.push(`<button class="brand-pill ${b.is_new ? 'is-new' : ''}" data-action="filter-brand" data-brand="${esc(b.brand)}">${tag}${esc(b.brand)}${med}</button>`);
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
  document.getElementById('snapModal')?.close();
  activeRequest = null;
  document.getElementById('prefaceInput').value = brand;
  SEED_ID = null;
  INSPO_ID = '';
  LENS_ID = '';
  if (VIEW !== 'explore') setView('explore');
  else loadFeed();
}

function findByInspo(inspoId) {
  SEED_ID = null;
  LENS_ID = '';
  document.getElementById('prefaceInput').value = '';
  CATEGORY = '';
  INSPO_ID = inspoId;
  setView('explore');
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

async function toggleProspect(btn, key) {
  const isSaved = btn.classList.contains('saved');
  if (isSaved) {
    await api('/api/unprospect', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ listing_key: key }) });
  } else {
    await api('/api/prospect', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ listing_key: key, board: 'Saved' }) });
  }
  document.querySelectorAll('[data-action="toggle-prospect"]').forEach(button => {
    if (button.dataset.key !== key) return;
    button.classList.toggle('saved', !isSaved);
    button.textContent = isSaved ? 'Add to Prospects' : 'Prospect ✓';
    button.closest('.pin')?.classList.toggle('is-prospected', !isSaved);
  });
  const c = await api('/api/closet');
  CLOSET_DATA = c;
  if (VIEW === 'prospects') renderProspects();
  if (VIEW === 'closet') renderStudioGrid();
  document.getElementById('navProspects').title = c.prospects.length ? `Prospects (${c.prospects.length})` : 'Prospects';
}

async function dismissPin(btn, key) {
  await api('/api/dismiss', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ listing_key: key }) });
  document.querySelectorAll('.pin').forEach(pin => {
    if (pin.dataset.key === key) pin.remove();
  });
  CLOSET_DATA = null;
  if (VIEW === 'prospects') loadProspects();
}

let snapshotRequest = 0;
let viewedListing = '';

function finishListingView() {
  if (!viewedListing) return;
  const key = viewedListing;
  viewedListing = '';
  if (document.querySelector('#detailPane .prospect-btn.saved')) return;
  api('/api/click', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, keepalive: true,
    body: JSON.stringify({listing_key: key, outcome: 'unsaved'}),
  }).catch(() => {});
}

document.getElementById('snapModal').addEventListener('close', () => {
  snapshotRequest++;
  finishListingView();
});
document.getElementById('detailPane').addEventListener('click', e => {
  if (e.target.closest('a, .fit-link, .prospect-btn')) viewedListing = '';
});
window.addEventListener('pagehide', finishListingView);

async function openSnapshot(id, listingKey = '') {
  const modal = document.getElementById('snapModal');
  const scroll = document.getElementById('snapScroll');
  const stage = document.getElementById('mannequinStage');
  const detail = document.getElementById('detailPane');
  const simBoard = document.getElementById('similarBoard');
  const simBrands = document.getElementById('similarBrands');

  finishListingView();
  const request = ++snapshotRequest;

  stage.innerHTML = '<div class="shimmer"><div class="spinner"></div>Dressing studio mannequin...</div>';
  detail.innerHTML = '<div class="shimmer"><div class="spinner"></div>Loading details...</div>';
  simBoard.innerHTML = '<p style="color:var(--muted)">Loading similar pieces...</p>';
  simBrands.innerHTML = '';
  document.getElementById('mannequinBadge').textContent = '';

  document.querySelector('.restyle-bar').open = false;
  if (!modal.open) modal.showModal();
  scroll.scrollTop = 0;

  const maxP = document.getElementById('maxPriceSel').value;
  const strict = document.getElementById('strictFit').checked ? '1' : '0';
  const simParams = new URLSearchParams({ max_price: maxP, strict_fit: strict });

  const [snap, sim] = await Promise.all([
    api('/api/snapshot/' + id, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ check_live: true }),
    }),
    api('/api/similar/' + id + '?' + simParams),
  ]);

  if (request !== snapshotRequest || !modal.open) return;
  CURRENT_SNAP = snap;
  MODAL_CLOSET_IDS = snap.paired_closet.map(c => c.id);
  renderModalRecipes(snap.outfit_recipes || []);
  renderModalClosetChips(snap.all_closet);
  renderModalDetails(snap);
  renderSimilarBoard(sim);
  if (listingKey && snap.availability?.status !== 'sold') viewedListing = listingKey;

  if (snap.mannequin_url) {
    stage.innerHTML = `<img src="${snap.mannequin_url}" alt="Studio mannequin preview">`;
    document.getElementById('mannequinBadge').textContent = `${snap.mannequin_backend || 'cached'} · cached`;
  } else if (snap.availability && snap.availability.status === 'sold') {
    stage.innerHTML = '<div class="shimmer">Listing sold - skipped try-on render.</div>';
  } else {
    renderMannequinNow('');
  }
}

function renderSimilarBoard(sim) {
  const board = document.getElementById('similarBoard');
  const brandsEl = document.getElementById('similarBrands');
  const brands = (sim && sim.discovered_brands) || [];
  brandsEl.innerHTML = brands.map(b => {
    const med = b.median_price ? ` · ~$${Math.round(b.median_price)}` : '';
    const tag = b.is_new ? 'NEW ' : '';
    return `<button class="brand-pill ${b.is_new ? 'is-new' : ''}" data-action="filter-brand" data-brand="${esc(b.brand)}">${tag}${esc(b.brand)}${med}</button>`;
  }).join('');
  const items = (sim && sim.items) || [];
  board.innerHTML = items.length
    ? items.map(pinCardHtml).join('')
    : '<p style="color:var(--muted)">No similar active listings found.</p>';
}

function renderModalRecipes(recipes) {
  const el = document.getElementById('modalRecipeStrip');
  if (!el) return;
  el.innerHTML = recipes.map((r, idx) => `
    <button type="button" class="recipe-btn ${idx === 0 ? 'active' : ''}" data-action="apply-recipe" data-idx="${idx}" title="${esc(r.tagline)}">${esc(r.name)}</button>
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
      data-action="toggle-modal-closet" data-closet-id="${esc(c.id)}">${esc(c.name.split('(')[0].trim())}</button>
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
  const label = backend === 'nb_pro' ? 'NB Pro' : backend === 'bfl_2x2' ? '2x2 Angles' : 'FLUX.2 Klein 4B';
  stage.innerHTML = `<div class="shimmer"><div class="spinner"></div>Rendering ${label}...</div>`;
  const shoes = document.getElementById('modalShoeSel').value;
  const res = await api('/api/mannequin', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ item_id: CURRENT_SNAP.item.id, closet_ids: MODAL_CLOSET_IDS, shoes, backend }),
  });
  btn.disabled = proBtn.disabled = turnBtn.disabled = false;
  if (res.ok) {
    stage.innerHTML = `<img src="${res.mannequin_url}?t=${Date.now()}" alt="Studio mannequin preview">`;
    badge.textContent = `${res.backend || 'ok'} · ${res.cached ? 'cached' : (res.seconds + 's')}`;
  } else {
    stage.innerHTML = `<div class="shimmer">${esc(res.error || 'Could not render')}</div>`;
  }
}

function renderModalDetails(snap) {
  const it = snap.item;
  const v = snap.verdict;
  const avail = snap.availability || {};
  const availPill = avail.status === 'sold'
    ? '<span class="pill PASS">SOLD</span>'
    : avail.status === 'active'
      ? '<span class="pill BUY">LIVE</span>'
      : '';
  document.getElementById('detailPane').innerHTML = `
    <div class="detail-top">
      <div style="display:flex;gap:8px;align-items:center">
        <button class="prospect-btn ${it.prospected ? 'saved' : ''}" data-action="toggle-prospect" data-key="${esc(it.listing_key)}">
          ${it.prospected ? 'Prospect ✓' : 'Add to Prospects'}
        </button>
        ${availPill}
      </div>
      <button class="close-btn" data-action="close-modal" aria-label="Close">×</button>
    </div>

    <div class="listing-head">
      <img class="listing-thumb" src="${it.photo}" alt="">
      <div>
        <h3 class="listing-title">${esc(it.title || 'Untitled listing')}</h3>
        <div class="listing-sub">
          <strong>${fmtPrice(it.price)}</strong> · ${esc(it.brand || 'Unbranded')} · Size ${esc(it.size || '?')} · ${esc(it.source)}
          ${listingUrl(it.url) ? `· <a href="${esc(listingUrl(it.url))}" target="_blank" rel="noopener noreferrer">Open listing ↗</a>` : ''}
        </div>
      </div>
    </div>

    ${it.fit_check && avail.status !== 'sold' ? `
      <div class="fit-callout">
        <strong>Big Brother</strong>
        <div>${esc(it.fit_check.reason)} Ask the seller? ${fitLink(it, true)}</div>
      </div>` : ''}
    <div class="verdict-box">
      <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
        <span class="pill ${esc(v.verdict)}">${esc(v.verdict)} (${v.score})</span>
        <span class="pill ${esc(v.price_verdict)}">${esc(v.price_verdict)}</span>
      </div>
      <div class="quote">“${esc(v.one_liner)}”</div>
      <details><summary>Why this verdict?</summary><div class="pillars">
        <div><strong>Brand</strong>${esc(v.brand_read)}</div>
        <div><strong>Price</strong>${esc(v.price_note)}</div>
        <div><strong>Fit</strong>${esc(v.fit_note)}</div>
        <div><strong>Closet</strong>${esc(v.archetype_note)}</div>
      </div></details>
    </div>`;
}

/* Saved Page */
async function loadProspects() {
  const data = await api('/api/closet');
  CLOSET_DATA = data;
  renderProspects();
}

async function sweepSavedLiveness(btn) {
  btn.disabled = true;
  btn.textContent = 'Checking...';
  const res = await api('/api/liveness/sweep', { method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}' });
  btn.disabled = false;
  btn.textContent = `Checked ${res.checked} (${res.sold} sold)`;
}

function renderProspects() {
  const data = CLOSET_DATA;
  const el = document.getElementById('view-prospects');
  if (!data || !data.prospects.length) {
    el.innerHTML = '<div class="section-box"><h2>No prospects yet</h2><p style="color:var(--muted)">Add pieces from Explore to try them with your clothes.</p></div>';
    return;
  }
  const cats = ['', 'outerwear', 'pants', 'knits', 'tops', 'accessories'];
  const items = data.prospects.filter(it => !PROSPECT_CAT || it.category === PROSPECT_CAT);
  const bar = `<div style="display:flex;gap:10px;align-items:center;margin-bottom:14px;flex-wrap:wrap">
    ${cats.map(c => `<button class="chip ${PROSPECT_CAT === c ? 'active' : ''}" data-action="filter-prospect-cat" data-cat="${esc(c)}">${c ? c[0].toUpperCase() + c.slice(1) : 'All'}</button>`).join('')}
    <button class="c-chip" style="margin-left:auto" data-action="sweep-liveness">Check availability</button>
  </div>`;
  el.innerHTML = bar + (items.length
    ? `<div class="masonry">${items.map(it => pinCardHtml({ ...it, prospected: true, source: it.listing_key.split(':')[0] })).join('')}</div>`
    : '<p style="color:var(--muted)">No saved pieces in this category.</p>');
}

/* Closet & Outfit Studio */
async function loadCloset() {
  const data = await api('/api/closet');
  CLOSET_DATA = data;
  document.getElementById('view-closet').innerHTML = `
    <div class="peak-head">
      <h2>My Closet</h2>
      <div class="closet-filters" role="group" aria-label="Show in closet">
        ${[['both', 'Both'], ['owned', 'Your clothes'], ['prospect', 'Prospects']].map(([value, label]) =>
          `<button class="chip" data-action="closet-filter" data-filter="${value}">${label}</button>`).join('')}
      </div>
    </div>
    <div class="studio-grid">
      <div class="studio-controls">
        <div class="studio-preview" id="studioPreview"></div>
        <small>AI preview. Check measurements for fit and drape.</small>
        <div class="restyle-row">
          <select id="studioShoes" aria-label="Shoes">
            <option value="black leather lug-sole derbies">Black lug-sole derbies</option>
            <option value="dark brown suede clogs (Birkenstock Boston style)">Brown suede clogs</option>
            <option value="stealth black technical trail sneakers">Black trail sneakers</option>
          </select>
          <button class="restyle-btn" id="studioGoBtn" data-action="render-studio">Visualize</button>
        </div>
      </div>
      <div class="closet-grid" id="studioClosetGrid"></div>
    </div>`;
  renderStudioGrid();
}

function renderStudioGrid() {
  const data = CLOSET_DATA;
  const items = [
    ...data.prospects.map(it => ({kind: 'prospect', key: it.listing_key, photo: it.photo,
      name: it.title, label: 'Prospect · ' + fmtPrice(it.price), id: it.id})),
    ...data.closet.map(it => ({kind: 'owned', key: it.id, photo: it.photo, name: it.name, label: 'Owned'})),
  ];
  const visible = items.filter(it => closetFilter === 'both' || closetFilter === it.kind);
  document.querySelectorAll('.closet-filters .chip').forEach(btn => {
    const active = btn.dataset.filter === closetFilter;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', String(active));
  });
  document.getElementById('studioClosetGrid').innerHTML = visible.map(it => `
    <article class="closet-card" data-kind="${it.kind}">
      <button type="button" data-action="toggle-studio-piece" data-key="${esc(it.key)}"
        aria-pressed="${studioSelection.has(it.key)}">
        <img src="${esc(it.photo)}" alt="">
        <span class="slot">${esc(it.label)}</span>
        <strong>${esc(it.name)}</strong>
      </button>
      ${it.kind === 'prospect' ? `<button class="studio-detail" data-action="open-snapshot" data-id="${it.id}" data-key="${esc(it.key)}">View listing</button>` : ''}
    </article>`).join('') || '<p>No pieces here yet. Add prospects from Explore.</p>';
  updateStudioSelection();
}

function studioPieces(kind) {
  return Array.from(document.querySelectorAll(`#studioClosetGrid [data-kind="${kind}"] [aria-pressed="true"]`), el => el.dataset.key);
}

function updateStudioSelection() {
  const owned = studioPieces('owned').length;
  const prospects = studioPieces('prospect').length;
  const invalid = prospects > 3 || (prospects && owned > 2);
  const button = document.getElementById('studioGoBtn');
  button.disabled = invalid || !(owned + prospects);
  const text = invalid ? 'Choose up to 3 prospects and 2 owned pieces.'
    : owned + prospects ? (owned + prospects) + ' selected' : 'Select pieces to try together';
  document.getElementById('studioPreview').textContent = text;
}

async function renderStudioOutfit() {
  const box = document.getElementById('studioPreview');
  const btn = document.getElementById('studioGoBtn');
  btn.disabled = true;
  box.innerHTML = '<div class="shimmer"><div class="spinner"></div>Rendering outfit…</div>';
  const loading = box.firstChild;
  const shoes = document.getElementById('studioShoes').value;
  const res = await api('/api/mannequin', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ closet_ids: studioPieces('owned'), prospect_keys: studioPieces('prospect'), shoes }),
  }).catch(() => ({error: 'Could not load preview. Try again.'}));
  if (box.firstChild !== loading) return;
  btn.disabled = false;
  box.innerHTML = res.ok
    ? `<img src="${res.mannequin_url}?t=${Date.now()}" alt="Outfit preview">`
    : `<div class="shimmer">${esc(res.error || 'Error')}</div>`;
}

const boardForm = document.getElementById('boardForm');
const boardChoices = document.getElementById('boardChoices');
const boardStatus = document.getElementById('boardStatus');

function drawBoards({boards, local}) {
  const usable = boards.filter(b => b.pins.length);
  const selected = usable.filter(b => b.enabled);
  boardChoices.innerHTML = usable.length ? '<label><input type="checkbox" id="allBoards">All boards</label>' : '';
  boardChoices.innerHTML += boards.map(b => `
    <label>
      <input type="checkbox" value="${esc(b.url)}" ${b.enabled ? 'checked' : ''} ${b.pins.length ? '' : 'disabled'}>
      ${b.pins.length ? `<img src="${esc(b.pins[0].photo)}" alt="">` : ''}
      <span><strong>${esc(b.name)}</strong><small>${b.pins.length ? b.pins.length + ' pins' : 'Unavailable · add again'}</small></span>
    </label>`).join('');
  const all = document.getElementById('allBoards');
  if (all) {
    all.checked = selected.length === usable.length;
    all.indeterminate = selected.length > 0 && !all.checked;
  }
  boardStatus.textContent = selected.length
    ? `${selected.length} ${selected.length === 1 ? 'board shapes' : 'boards shape'} your recommendations.`
    : 'No boards selected. Using your usual preferences.';
  const photos = new Map([...selected.flatMap(b => b.pins), ...local].map(pin => [pin.id, pin]));
  document.getElementById('discoverPins').innerHTML = [...photos.values()].map(ins => `
    <div class="pin">
      <button class="pin-open pin-frame" data-action="find-inspo" data-inspo-id="${esc(ins.id)}" title="Find similar listings & brands"><img src="${esc(ins.photo)}" loading="lazy" alt="${esc(ins.label)}"></button>
      <div class="pin-foot"><div class="pin-caption">${esc(ins.label)}</div></div>
    </div>`).join('');
}

let boardBusy = false;
async function loadInspo(path = '/api/boards', payload) {
  if (boardBusy) return;
  boardBusy = true;
  boardChoices.disabled = true;
  boardForm.querySelector('button').disabled = true;
  boardStatus.textContent = payload?.url ? 'Importing pins… This may take a few minutes.' : 'Loading boards…';
  try {
    const data = await api(path, payload && {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload),
    });
    if (data.error) throw Error(data.error);
    drawBoards(data);
    if (payload?.url) boardForm.reset();
  } catch (err) {
    if (payload) {
      try { drawBoards(await api('/api/boards')); } catch {}
    }
    boardStatus.textContent = err.message || 'Couldn’t load your boards.';
  } finally {
    boardChoices.disabled = false;
    boardForm.querySelector('button').disabled = false;
    boardBusy = false;
  }
}

boardForm.addEventListener('submit', e => {
  e.preventDefault();
  loadInspo('/api/boards', {url: boardForm.elements.url.value.trim()});
});
boardChoices.addEventListener('change', e => {
  const inputs = [...boardChoices.querySelectorAll('input:not(#allBoards):enabled')];
  if (e.target.id === 'allBoards') inputs.forEach(input => input.checked = e.target.checked);
  loadInspo('/api/boards/select', {urls: inputs.filter(input => input.checked).map(input => input.value)});
});

async function loadFlagged() {
  const data = await api('/api/flagged');
  document.getElementById('navFlagged').textContent = data.items.length ? `Flagged (${data.items.length})` : 'Flagged';
  const el = document.getElementById('view-flagged');
  if (!data.items.length) {
    el.innerHTML = '<div class="section-box"><h2>No flagged photos</h2></div>';
    return;
  }
  el.innerHTML = `
    <div class="section-box">
      <h2>Flagged (${data.items.length})</h2>
      <div style="display:grid;gap:12px">
        ${data.items.map(it => `
          <div style="display:grid;grid-template-columns:110px 1fr auto;gap:14px;align-items:center;background:var(--bg);border:1px solid var(--rule);padding:10px 14px">
            <img src="${it.photo}" style="width:110px;height:130px;object-fit:cover" alt="">
            <div>
              <div style="display:flex;gap:8px;align-items:center;margin-bottom:4px">
                <span class="pill PASS">${esc(it.label)} (${it.confidence}%)</span>
                <strong>${fmtPrice(it.price)}</strong> · ${esc(it.brand || 'Unbranded')}
              </div>
              <div style="font-weight:600;margin-bottom:4px">${esc(it.title)}</div>
              <div style="font-size:13px;color:var(--muted)">${esc(it.reason)}</div>
            </div>
            <button class="chip" data-action="unflag-pin" data-key="${esc(it.listing_key)}">Restore</button>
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

let BLIND_CARD_SHOWN_AT = 0;

function renderBlindCard() {
  const root = document.getElementById('view-blind');
  if (!BLIND_COHORT) {
    root.innerHTML = '<div class="section-box"><h2>No fresh cohort ingested</h2><button class="restyle-btn" data-action="reload-cohorts">Reload</button></div>';
    return;
  }
  const it = BLIND_QUEUE[0];
  if (!it) {
    root.innerHTML = `
      <div class="section-box" style="max-width:760px">
        <h2>Blind Eval complete (<code>${esc(BLIND_COHORT)}</code>)</h2>
        <p style="color:var(--muted)">Rated <strong>${BLIND_RATED}</strong> items.</p>
        <button class="restyle-btn" data-action="show-blind-metrics">Show frozen metrics</button>
        <div id="blindMetricsBox" style="margin-top:14px"></div>
      </div>`;
    return;
  }
  BLIND_CARD_SHOWN_AT = performance.now();
  root.innerHTML = `
    <div class="section-box" style="max-width:940px">
      <div style="display:flex;justify-content:space-between;align-items:baseline;border-bottom:1px solid var(--rule);padding-bottom:10px;margin-bottom:16px">
        <h2 style="margin:0">Blind Eval · <code>${esc(BLIND_COHORT)}</code></h2>
        <div style="font:13px var(--mono);color:var(--muted)">${BLIND_RATED} rated · ${BLIND_REMAINING} left · L/P/S/M</div>
      </div>
      <div style="display:grid;grid-template-columns:minmax(260px,420px) 1fr;gap:26px;align-items:start">
        <div style="border:1px solid var(--rule);background:var(--paper)">
          <img src="${it.photo}" alt="" style="width:100%;max-height:520px;object-fit:contain;display:block">
        </div>
        <div style="display:flex;flex-direction:column;gap:12px">
          <h3 style="margin:0;font:bold 22px/1.25 var(--serif)">${esc(it.title || it.brand || 'Untitled')}</h3>
          <div style="font:14px var(--mono);color:var(--muted)">${esc(it.brand || 'Unbranded')} · ${fmtPrice(it.price)} · Size ${esc(it.size || '?')} · ${esc(it.source)}</div>
          <div style="display:flex;flex-wrap:wrap;gap:10px;margin-top:8px">
            <button class="restyle-btn" style="background:var(--buy-ink);border-color:var(--buy-ink);padding:8px 18px" data-action="vote-blind" data-label="1" data-save="0">Like (L)</button>
            <button class="prospect-btn" style="padding:8px 18px" data-action="vote-blind" data-label="1" data-save="1">Like + Prospect (S)</button>
            <button class="c-chip" style="padding:8px 18px" data-action="vote-blind" data-label="-1" data-save="0">Pass (P)</button>
            <button class="c-chip" style="padding:8px 14px" data-action="open-snapshot" data-id="${it.id}">Try-On (M)</button>
          </div>
          ${it.url ? `<div><a href="${esc(it.url)}" target="_blank" rel="noopener noreferrer">Open listing ↗</a></div>` : ''}
          <div style="border-top:1px solid var(--rule);padding-top:12px;margin-top:14px">
            <button class="c-chip" data-action="show-blind-metrics">Show metrics</button>
            <div id="blindMetricsBox" style="margin-top:10px"></div>
          </div>
        </div>
      </div>
    </div>`;
}

async function voteBlind(label, alsoSave) {
  const it = BLIND_QUEUE[0];
  if (!it) return;
  const elapsed_ms = BLIND_CARD_SHOWN_AT ? Math.max(0, Math.round(performance.now() - BLIND_CARD_SHOWN_AT)) : null;
  BLIND_QUEUE.shift();
  BLIND_RATED += 1;
  BLIND_REMAINING = Math.max(0, BLIND_REMAINING - 1);
  renderBlindCard();
  await api('/api/cohort_vote', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({
      cohort_id: it.cohort_id, listing_key: it.listing_key, label, arm: it.arm,
      presented_idx: it.presented_idx, elapsed_ms,
      prospect_board: alsoSave ? 'Saved' : '',
    }),
  });
  if (BLIND_QUEUE.length === 0 && BLIND_REMAINING > 0) loadBlindQueue();
}

async function showBlindMetrics() {
  const box = document.getElementById('blindMetricsBox');
  if (!box) return;
  box.innerHTML = '<div style="color:var(--muted)">Computing...</div>';
  const m = await api('/api/cohort_metrics?cohort=' + encodeURIComponent(BLIND_COHORT));
  if (m.status) {
    box.innerHTML = `<div style="font:13.5px var(--mono);color:var(--muted)">${esc(m.status)} (${m.rated || 0} rated)</div>`;
    return;
  }
  const rows = Object.entries(m.models || {}).map(([name, s]) =>
    `<tr><td><strong>${esc(name)}</strong></td><td>${s.auc}</td><td>${s.ap}</td><td>${s.ndcg20}</td></tr>`
  ).join('');
  const arms = Object.entries(m.arm_precision || {}).map(([a, s]) =>
    `${esc(a)}: ${s.likes}/${s.n} (${(s.rate * 100).toFixed(1)}%)`
  ).join(' · ');
  const ci = m.moda_vs_siglip_ci ? `MODA - SigLIP AUC Δ: ${m.moda_vs_siglip_ci.auc_delta[0]} [${m.moda_vs_siglip_ci.auc_delta[1]}, ${m.moda_vs_siglip_ci.auc_delta[2]}]` : '';
  box.innerHTML = `
    <div style="font:13.5px var(--mono);background:var(--paper);border:1px solid var(--rule);padding:10px 12px">
      <div>n=${m.rated} · likes=${m.likes} · base=${(m.base_rate * 100).toFixed(1)}%</div>
      <table style="width:100%;border-collapse:collapse;margin:8px 0;text-align:left">
        <thead><tr><th>Model</th><th>ROC-AUC</th><th>AP</th><th>NDCG@20</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
      ${ci ? `<div style="margin-bottom:6px">${esc(ci)}</div>` : ''}
      <div>Arms: ${arms}</div>
    </div>`;
}

document.addEventListener('keydown', e => {
  if (VIEW !== 'blind') return;
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes((e.target || {}).tagName)) return;
  if (document.querySelector('dialog[open]')) return;
  const k = (e.key || '').toLowerCase();
  if (k === 'l') voteBlind(1, false);
  else if (k === 'p') voteBlind(-1, false);
  else if (k === 's') voteBlind(1, true);
  else if (k === 'm' && BLIND_QUEUE[0]) openSnapshot(BLIND_QUEUE[0].id);
});

document.getElementById('cohortSel').addEventListener('change', () => { if (VIEW === 'explore') loadFeed(); });
document.querySelectorAll('.nav-btn[data-view]').forEach(b => b.addEventListener('click', () => setView(b.dataset.view)));
document.getElementById('restyleBtn').addEventListener('click', () => renderMannequinNow(''));

document.getElementById('lensUploadBtn').addEventListener('click', () => document.getElementById('lensFileInput').click());
document.getElementById('lensFileInput').addEventListener('change', async e => {
  const file = e.target.files && e.target.files[0];
  if (!file) return;
  const btn = document.getElementById('lensUploadBtn');
  btn.setAttribute('aria-busy', 'true');
  btn.disabled = true;
  const status = document.getElementById('lensStatus');
  status.textContent = 'Matching your photo…';
  try {
    if (file.size > 12 * 1024 * 1024) throw Error();
    const image = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = reject;
      reader.readAsDataURL(file);
    });
    const res = await api('/api/lens', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({image, label: file.name.replace(/\.[^.]+$/, '')}),
    });
    if (!res.ok || !res.lens_id) throw Error();
    status.textContent = '';
    SEED_ID = null;
    INSPO_ID = CATEGORY = '';
    document.getElementById('prefaceInput').value = '';
    LENS_ID = res.lens_id;
    setView('explore');
  } catch {
    status.textContent = 'Couldn’t match that photo. Try a JPG or PNG under 12 MB and 24 megapixels.';
  } finally {
    btn.removeAttribute('aria-busy');
    btn.disabled = false;
    e.target.value = '';
  }
});

const requestField = document.getElementById('prefaceInput');
const requestHistory = document.getElementById('requestHistory');
let activeRequest = null;
const compactBar = matchMedia('(max-width: 510px)');
function sizeRequestHint() {
  requestField.placeholder = compactBar.matches ? 'Request or link' : 'Request a piece or paste a link';
}
compactBar.addEventListener('change', sizeRequestHint);
sizeRequestHint();

function showRequest(entry) {
  activeRequest = entry;
  requestField.value = entry?.text || '';
  document.getElementById('lensStatus').textContent = '';
  CATEGORY = LENS_ID = INSPO_ID = '';
  SEED_ID = null;
  setView('explore');
}

function requestResults(data) {
  const {request, items, similar} = data;
  const statuses = {queued: 'Queued for Grokbot', partial: 'Some markets unavailable', complete: 'Hunt complete'};
  const links = request.matches.map(m =>
    `<li><strong>${m.match === 'exact' ? 'Exact' : 'Similar'}</strong> · <a href="${esc(m.url)}" target="_blank" rel="noopener noreferrer">${esc(m.title)} ↗</a></li>`
  ).join('');
  const exact = request.kind === 'link' ? 'Same link' : 'Matching your request';
  const grid = rows => `<div class="masonry">${rows.map(pinCardHtml).join('')}</div>`;
  return `<div class="request-status" role="status">
      <span>${statuses[request.status]}${!links && request.status !== 'queued' ? ' · No new finds' : ''}</span>
      <button class="chip" data-action="clear-request">Clear ×</button>
    </div>
    ${links ? `<h3>Marketplace finds</h3><ul class="market-finds">${links}</ul>` : ''}
    ${items.length ? `<h3>${exact}</h3>${grid(items)}` : '<p>No exact matches in Lemon.</p>'}
    ${similar.length ? `<h3>Similar pieces</h3>${grid(similar)}` : ''}`;
}

document.getElementById('historyBtn').addEventListener('click', async () => {
  requestHistory.textContent = 'Loading…';
  try {
    const {requests} = await api('/api/requests');
    requestHistory.replaceChildren();
    if (!requests.length) requestHistory.textContent = 'No requests yet.';
    requests.forEach(entry => {
      const button = document.createElement('button');
      button.textContent = entry.text;
      const status = document.createElement('small');
      status.textContent = entry.status + ' · ' + new Date(entry.created_at).toLocaleDateString();
      button.append(status);
      button.onclick = () => {
        requestHistory.hidePopover();
        showRequest(entry);
      };
      requestHistory.append(button);
    });
  } catch {
    requestHistory.textContent = 'Couldn’t load requests.';
  }
});

requestField.addEventListener('input', () => {
  if (!requestField.value && VIEW === 'explore') {
    activeRequest = null;
    loadFeed();
  }
});
document.getElementById('prefaceForm').addEventListener('submit', async e => {
  e.preventDefault();
  const text = requestField.value.trim();
  if (!text) return showRequest(null);
  const submit = document.getElementById('requestSubmit');
  if (submit.disabled) return;
  submit.disabled = true;
  try {
    const entry = await api('/api/requests', {
      method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({text}),
    });
    if (entry.error) throw Error(entry.error);
    if (requestField.value.trim() === text) showRequest(entry);
  } catch (err) {
    document.getElementById('lensStatus').textContent = err.message || 'Couldn’t queue your request.';
  } finally {
    submit.disabled = false;
  }
});

document.getElementById('maxPriceSel').addEventListener('change', () => { if (VIEW === 'explore') loadFeed(); else if (VIEW === 'gems') loadGems(); });
document.getElementById('strictFit').addEventListener('change', () => { if (VIEW === 'explore') loadFeed(); else if (VIEW === 'gems') loadGems(); });

document.querySelectorAll('.subbar .chip').forEach(btn => {
  btn.addEventListener('click', () => {
    CATEGORY = btn.dataset.preset === 'all' ? '' : btn.dataset.preset;
    if (searchCategory && searchCategory !== CATEGORY) document.getElementById('prefaceInput').value = '';
    highlightCategory(CATEGORY);
    SEED_ID = null;
    loadFeed();
  });
});

document.getElementById('snapModal').addEventListener('click', e => {
  if (e.target === e.currentTarget) e.currentTarget.close();
});

document.getElementById('showNotes').addEventListener('change', e => {
  document.body.classList.toggle('show-notes', e.target.checked);
});

document.addEventListener('keydown', e => {
  if (document.querySelector('dialog[open]')) return;
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes((e.target || {}).tagName)) return;
  if (e.key === '/' || ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k')) {
    e.preventDefault();
    document.getElementById('prefaceInput').focus();
  }
});

document.addEventListener('click', e => {
  const target = e.target.closest('[data-action]');
  if (!target) return;
  const action = target.dataset.action;
  if (itemMenu.contains(target)) itemMenu.hidePopover();
  if (action === 'options') openOptions(target);
  else if (action === 'peak-detail') openPeakDetail(target);
  else if (action === 'ask-fit') askFit(target);
  else if (action === 'copy-draft') copyDraft();
  else if (action === 'set-view') setView(target.dataset.view);
  else if (action === 'render-mannequin') renderMannequinNow(target.dataset.backend || '');
  else if (action === 'open-snapshot') openSnapshot(Number(target.dataset.id), target.dataset.key || '');
  else if (action === 'toggle-prospect') toggleProspect(target, target.dataset.key || '');
  else if (action === 'dismiss-pin') dismissPin(target, target.dataset.key || '');
  else if (action === 'clear-request') showRequest(null);
  else if (action === 'clear-lens') clearLens();
  else if (action === 'clear-nudge') { document.getElementById('prefaceInput').value = ''; loadFeed(); }
  else if (action === 'filter-brand') filterBrand(target.dataset.brand || '');
  else if (action === 'apply-recipe') applyRecipe(Number(target.dataset.idx));
  else if (action === 'toggle-modal-closet') toggleModalCloset(target.dataset.closetId || '');
  else if (action === 'close-modal') document.getElementById('snapModal')?.close();
  else if (action === 'filter-prospect-cat') { PROSPECT_CAT = target.dataset.cat || ''; renderProspects(); }
  else if (action === 'sweep-liveness') sweepSavedLiveness(target);
  else if (action === 'render-studio') renderStudioOutfit();
  else if (action === 'closet-filter') {
    closetFilter = target.dataset.filter;
    renderStudioGrid();
  } else if (action === 'toggle-studio-piece') {
    const key = target.dataset.key;
    if (studioSelection.has(key)) studioSelection.delete(key);
    else studioSelection.add(key);
    target.setAttribute('aria-pressed', String(studioSelection.has(key)));
    updateStudioSelection();
  }
  else if (action === 'find-inspo') findByInspo(target.dataset.inspoId || '');
  else if (action === 'unflag-pin') unflagPin(target.dataset.key || '');
  else if (action === 'reload-cohorts') reloadCohorts();
  else if (action === 'show-blind-metrics') showBlindMetrics();
  else if (action === 'vote-blind') voteBlind(Number(target.dataset.label), target.dataset.save === '1');
});

loadFeed();
