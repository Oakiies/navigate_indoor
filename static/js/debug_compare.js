let selectedDebugComparisonMode = 'orb';
const debugMapImageCache = {};
let currentDebugRequestToken = 0;
let currentDebugRenderToken = 0;
let debugKeyboardListenerAttached = false;

function formatDebugMs(seconds) {
    const numeric = Number(seconds || 0);
    return `${(numeric * 1000).toFixed(1)} ms`;
}

function getDebugComparisonModes(frame = null) {
    const fromFrame = frame && Array.isArray(frame.comparison_modes) && frame.comparison_modes.length > 0
        ? frame.comparison_modes
        : null;
    const fromData = debugData && Array.isArray(debugData.comparison_modes) && debugData.comparison_modes.length > 0
        ? debugData.comparison_modes
        : null;
    return fromFrame || fromData || ['orb'];
}

function buildLegacyComparisonFrame(frame) {
    return {
        orb: {
            slot: 'orb',
            requested_mode: 'orb',
            effective_mode: 'orb',
            success: true,
            localize_time: Number(frame.localize_time || 0),
            position: frame.position || null,
            display_position: frame.position || null,
            raw_position: frame.raw_position || frame.position || null,
            orientation: frame.orientation ?? null,
            display_orientation: frame.orientation ?? null,
            num_matches: Number(frame.num_matches || 0),
            num_inliers: Number(frame.num_inliers || 0),
            matched_keyframe: frame.matched_keyframe ?? null,
            method: frame.method || 'Unknown',
            retrieved_keyframes: frame.retrieved_keyframes || [],
            query_keypoints: frame.query_keypoints || [],
            floor_id: frame.current_floor || null,
        },
    };
}

function getFrameComparisons(frame) {
    if (frame && frame.comparisons && typeof frame.comparisons === 'object' && Object.keys(frame.comparisons).length > 0) {
        return frame.comparisons;
    }
    return buildLegacyComparisonFrame(frame || {});
}

function getActiveDebugComparison(frame) {
    const comparisons = getFrameComparisons(frame);
    const modes = getDebugComparisonModes(frame).filter((mode) => comparisons[mode]);
    if (!modes.length) {
        return { mode: 'orb', entry: buildLegacyComparisonFrame(frame || {}).orb, comparisons };
    }
    if (!comparisons[selectedDebugComparisonMode]) {
        selectedDebugComparisonMode = modes.includes('orb') ? 'orb' : modes[0];
    }
    return {
        mode: selectedDebugComparisonMode,
        entry: comparisons[selectedDebugComparisonMode],
        comparisons,
    };
}

function getDebugDisplayPosition(entry) {
    if (!entry) return null;
    return entry.display_position || entry.position || entry.raw_position || null;
}

function getDebugDisplayOrientation(entry) {
    if (!entry) return null;
    if (entry.display_orientation !== undefined && entry.display_orientation !== null) {
        return entry.display_orientation;
    }
    return entry.orientation;
}

function ensureDebugComparisonControls(frame = null) {
    const modal = document.getElementById('debugModal');
    if (!modal) return;

    let toolbar = document.getElementById('debugComparisonBar');
    if (!toolbar) {
        toolbar = document.createElement('div');
        toolbar.id = 'debugComparisonBar';
        toolbar.className = 'shrink-0 px-6 py-3 border-b border-gray-800 bg-[#11161d] flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between';
        toolbar.innerHTML = `
            <div class="flex items-center gap-3 flex-wrap">
                <span class="text-[11px] font-bold uppercase tracking-[0.22em] text-slate-400">Compare Mode</span>
                <select id="debugComparisonMode" class="bg-[#0b0f14] border border-white/10 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:ring-1 focus:ring-slate-400"></select>
                <span id="debugComparisonModeHint" class="text-xs text-slate-500">Switch the debug view between both pipelines.</span>
            </div>
            <div id="debugComparisonSummary" class="grid grid-cols-1 sm:grid-cols-2 gap-2 w-full lg:w-auto"></div>
        `;
        const header = modal.firstElementChild;
        if (header && header.nextSibling) {
            modal.insertBefore(toolbar, header.nextSibling);
        } else {
            modal.appendChild(toolbar);
        }
    }

    const select = document.getElementById('debugComparisonMode');
    const modes = getDebugComparisonModes(frame);
    if (!select) return;

    const previousValue = select.value || selectedDebugComparisonMode;
    select.innerHTML = '';
    modes.forEach((mode) => {
        const option = document.createElement('option');
        option.value = mode;
        option.textContent = mode === 'superpoint' ? 'SuperPoint + SuperGlue' : 'ORB';
        select.appendChild(option);
    });

    if (modes.includes(previousValue)) {
        selectedDebugComparisonMode = previousValue;
    } else if (modes.includes('orb')) {
        selectedDebugComparisonMode = 'orb';
    } else {
        selectedDebugComparisonMode = modes[0];
    }
    select.value = selectedDebugComparisonMode;

    if (!select.dataset.bound) {
        select.addEventListener('change', () => {
            selectedDebugComparisonMode = select.value;
            updateDebugFrame(currentDebugFrame);
        });
        select.dataset.bound = '1';
    }
}

function getComparisonPosition(frame, comparisons, mode) {
    const entry = comparisons?.[mode];
    const direct = getDebugDisplayPosition(entry);
    if (direct) return direct;
    if (mode === 'orb') {
        if (Array.isArray(frame?.position)) return frame.position;
        if (Array.isArray(frame?.raw_position)) return frame.raw_position;
        if (frame?.localization && frame.localization.x !== undefined && frame.localization.y !== undefined) {
            return [Number(frame.localization.x), Number(frame.localization.y)];
        }
    }
    return null;
}


function getComparisonDelta(frame, comparisons) {
    const orbPos = getComparisonPosition(frame, comparisons, 'orb');
    const spPos = getComparisonPosition(frame, comparisons, 'superpoint');
    if (!orbPos || !spPos) return null;
    const dx = Number(spPos[0]) - Number(orbPos[0]);
    const dy = Number(spPos[1]) - Number(orbPos[1]);
    const distance = Math.hypot(dx, dy);
    return { dx, dy, distance, orbPos, spPos };
}


function formatTimingBreakdown(entry) {
    const timing = entry?.timing || {};
    const feature = Number(timing.feature_extract || 0) * 1000;
    const retrieval = Number(timing.retrieval_initial || 0) * 1000 + Number(timing.retrieval_fallback || 0) * 1000;
    const matching = Number(timing.matching || 0) * 1000;
    const pnp = Number(timing.pnp || 0) * 1000;
    return `fx ${feature.toFixed(1)} | ret ${retrieval.toFixed(1)} | match ${matching.toFixed(1)} | pnp ${pnp.toFixed(1)}`;
}


function renderDebugComparisonSummary(frame) {
    const summary = document.getElementById('debugComparisonSummary');
    if (!summary) return;

    const comparisons = getFrameComparisons(frame);
    const modes = getDebugComparisonModes(frame).filter((mode) => comparisons[mode]);
    summary.innerHTML = '';

    modes.forEach((mode) => {
        const entry = comparisons[mode];
        const card = document.createElement('div');
        const isActive = mode === selectedDebugComparisonMode;
        card.className = `rounded-xl border px-3 py-2 text-xs ${isActive ? 'border-white/30 bg-white/10' : 'border-white/10 bg-white/5'}`;
        const status = entry && entry.success ? 'OK' : 'MISS';
        const matches = entry ? Number(entry.num_matches || 0) : 0;
        const inliers = entry ? Number(entry.num_inliers || 0) : 0;
        const method = entry ? (entry.effective_mode || entry.method || mode) : mode;
        card.innerHTML = `
            <div class="flex items-center justify-between gap-2 mb-1">
                <span class="font-semibold text-white">${mode === 'superpoint' ? 'SuperPoint' : 'ORB'}</span>
                <span class="text-[10px] uppercase tracking-[0.18em] ${entry && entry.success ? 'text-emerald-300' : 'text-rose-300'}">${status}</span>
            </div>
            <div class="text-slate-300">${formatDebugMs(entry ? entry.localize_time : 0)} | ${matches} matches | ${inliers} inliers</div>
            <div class="text-slate-500 mt-1">${method}</div>
            <div class="text-[10px] text-slate-500 mt-1 font-mono">${formatTimingBreakdown(entry)}</div>
            <div class="text-[10px] text-slate-500 mt-1">${(() => {
                const delta = getComparisonDelta(frame, comparisons);
                return delta ? `delta ${delta.distance.toFixed(1)} px` : 'delta -';
            })()}</div>
        `;
        summary.appendChild(card);
    });
}

async function loadDebugMapImage(floorId) {
    const key = floorId || 'default';
    if (debugMapImageCache[key]) {
        return debugMapImageCache[key];
    }

    const img = new Image();
    img.src = floorId ? `/api/map?floor_id=${encodeURIComponent(floorId)}` : '/api/map';
    await new Promise((resolve, reject) => {
        img.onload = resolve;
        img.onerror = reject;
    });
    debugMapImageCache[key] = img;
    return img;
}
async function loadDebugData() {
    try {
        const response = await fetch(`/api/debug/data?_=${Date.now()}`, { cache: 'no-store' });
        if (!response.ok) {
            throw new Error('Debug data not available');
        }
        debugData = await response.json();
        ensureDebugComparisonControls();
        console.log('Debug data loaded:', debugData);
        return debugData;
    } catch (error) {
        console.error('Failed to load debug data:', error);
        showToast('Failed to load debug data', 'error');
        return null;
    }
}

async function updateDebugFrame(frameIdx) {
    if (!debugData || !debugData.frames || frameIdx >= debugData.frames.length) return;

    const requestToken = ++currentDebugRequestToken;
    let frame = debugData.frames[frameIdx];
    try {
        const res = await fetch(`/api/debug/frames/${frameIdx}?_=${Date.now()}`, { cache: 'no-store' });
        if (res.ok) {
            frame = await res.json();
            debugData.frames[frameIdx] = frame;
        }
    } catch (e) {
        console.error('Failed to fetch frame details', e);
    }

    if (requestToken !== currentDebugRequestToken) {
        return;
    }

    currentDebugFrame = frameIdx;
    ensureDebugComparisonControls(frame);
    const { entry: activeEntry, comparisons } = getActiveDebugComparison(frame);

    document.getElementById('totalFrames').textContent = debugData.frames.length;
    const frameInput = document.getElementById('frameInput');
    if (frameInput) {
        frameInput.value = frameIdx + 1;
        frameInput.max = debugData.frames.length;
    }

    const queryFrameImg = document.getElementById('debugFrameImage');
    if (queryFrameImg) {
        const filename = frame.frame_path || `query_${frameIdx.toString().padStart(4, '0')}.jpg`;
        queryFrameImg.src = `/api/query-frame/${filename}?_=${Date.now()}`;
    }

    const pos = getDebugDisplayPosition(activeEntry) || [0, 0];
    document.getElementById('debugPosition').textContent = `(${Number(pos[0] || 0).toFixed(1)}, ${Number(pos[1] || 0).toFixed(1)})`;
    document.getElementById('debugMatchCount').textContent = Number(activeEntry?.num_matches || 0);
    document.getElementById('debugInlierCount').textContent = Number(activeEntry?.num_inliers || 0);
    document.getElementById('debugMethod').textContent = activeEntry?.method || activeEntry?.effective_mode || 'Unknown';
    document.getElementById('debugTime').textContent = formatDebugMs(activeEntry?.localize_time || 0);
    document.getElementById('debugOrientation').textContent = activeEntry?.display_orientation !== undefined && activeEntry?.display_orientation !== null
        ? `${Number(activeEntry.display_orientation).toFixed(1)}°`
        : '-';

    renderDebugComparisonSummary(frame);

    const carousel = document.getElementById('debugCarousel');
    carousel.innerHTML = '';
    const retrievedKeyframes = activeEntry?.retrieved_keyframes || [];
    if (retrievedKeyframes.length > 0) {
        retrievedKeyframes.forEach((kf) => {
            const container = document.createElement('div');
            container.className = 'flex-none w-40 h-full bg-black rounded-lg border border-slate-700 overflow-hidden relative group cursor-pointer hover:border-indigo-500 transition-all';
            const isMatch = activeEntry?.matched_keyframe && kf.keyframe_id === activeEntry.matched_keyframe;
            if (isMatch) container.classList.add('border-emerald-500', 'border-2');

            const img = document.createElement('img');
            const query = new URLSearchParams();
            const floorId = activeEntry?.floor_id || frame.current_floor;
            if (floorId) query.set('floor_id', floorId);
            query.set('mode', selectedDebugComparisonMode);
            img.src = `/api/keyframe/${kf.keyframe_id}?${query.toString()}`;
            img.className = 'w-full h-full object-cover opacity-60 group-hover:opacity-100 transition-opacity';
            container.onclick = () => showMatchVisualization(frameIdx, kf.keyframe_id);

            const info = document.createElement('div');
            info.className = 'absolute bottom-0 left-0 right-0 bg-black/80 px-2 py-1 flex flex-col';
            info.innerHTML = `
                <span class="text-[10px] text-indigo-300 font-bold">ID: ${kf.keyframe_id}</span>
                <span class="text-[10px] text-white font-mono">Scr: ${Number(kf.score || 0).toFixed(3)}</span>
            `;

            container.appendChild(img);
            container.appendChild(info);
            if (isMatch) {
                const badge = document.createElement('div');
                badge.className = 'absolute top-1 right-1 bg-emerald-500 text-white text-[9px] font-bold px-1.5 py-0.5 rounded';
                badge.textContent = 'MATCH';
                container.appendChild(badge);
            }
            carousel.appendChild(container);
        });
    } else {
        carousel.innerHTML = '<p class="text-slate-500 m-auto text-sm">No matches found</p>';
    }

    const renderToken = ++currentDebugRenderToken;
    await drawDebugMap(frame, comparisons, activeEntry, renderToken);
}

function debugGoToFrame() {
    const frameInput = document.getElementById('frameInput');
    const frameNum = parseInt(frameInput?.value, 10);

    if (!debugData || !debugData.frames) {
        showToast('No debug data loaded', 'warning');
        return;
    }

    if (!Number.isFinite(frameNum) || frameNum < 1 || frameNum > debugData.frames.length) {
        showToast(`Frame must be between 1 and ${debugData.frames.length}`, 'error');
        return;
    }

    updateDebugFrame(frameNum - 1);
}

async function drawDebugMap(frame, comparisons, activeEntry, renderToken = currentDebugRenderToken) {
    const canvas = document.getElementById('debugMapCanvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const floorId = activeEntry?.floor_id || frame.current_floor || ((typeof state !== 'undefined' && state.currentFloor) || (typeof state !== 'undefined' && state.viewFloor) || null);

    let mapImage;
    try {
        mapImage = await loadDebugMapImage(floorId);
    } catch (e) {
        return;
    }

    if (renderToken !== currentDebugRenderToken) {
        return;
    }

    canvas.width = mapImage.width;
    canvas.height = mapImage.height;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(mapImage, 0, 0);

    const palette = {
        orb: { color: '#38bdf8', fill: 'rgba(56, 189, 248, 0.98)', halo: 'rgba(56, 189, 248, 0.24)', textBg: 'rgba(8, 47, 73, 0.9)' },
        superpoint: { color: '#f8fafc', fill: 'rgba(248, 250, 252, 0.98)', halo: 'rgba(248, 250, 252, 0.28)', textBg: 'rgba(15, 23, 42, 0.92)' },
    };

    const delta = getComparisonDelta(frame, comparisons);

    if (delta) {
        ctx.save();
        ctx.beginPath();
        ctx.setLineDash([10, 8]);
        ctx.moveTo(delta.orbPos[0], delta.orbPos[1]);
        ctx.lineTo(delta.spPos[0], delta.spPos[1]);
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.72)';
        ctx.lineWidth = 3;
        ctx.stroke();
        ctx.setLineDash([]);

        const midX = (delta.orbPos[0] + delta.spPos[0]) / 2;
        const midY = (delta.orbPos[1] + delta.spPos[1]) / 2;
        const label = `${delta.distance.toFixed(1)} px`;
        ctx.font = '600 16px ui-monospace, SFMono-Regular, Menlo, monospace';
        const textWidth = ctx.measureText(label).width;
        ctx.fillStyle = 'rgba(15, 23, 42, 0.82)';
        ctx.fillRect(midX - textWidth / 2 - 8, midY - 14, textWidth + 16, 24);
        ctx.fillStyle = '#e2e8f0';
        ctx.fillText(label, midX - textWidth / 2, midY + 3);
        ctx.restore();
    }

    const modeOrder = ['orb', 'superpoint'];
    let drawnCount = 0;

    modeOrder.forEach((mode) => {
        const entry = comparisons?.[mode];
        const position = getComparisonPosition(frame, comparisons, mode);
        if (!position) return;
        drawnCount += 1;

        const isActive = mode === selectedDebugComparisonMode;
        const colors = palette[mode] || palette.orb;
        const theta = getDebugDisplayOrientation(entry);
        const coreRadius = mode === 'orb' ? (isActive ? 10 : 9) : (isActive ? 6 : 5);
        const ringRadius = mode === 'orb' ? (isActive ? 15 : 13) : (isActive ? 10 : 9);

        ctx.save();

        // halo
        ctx.beginPath();
        ctx.arc(position[0], position[1], ringRadius + 8, 0, Math.PI * 2);
        ctx.fillStyle = colors.halo;
        ctx.fill();

        if (mode === 'orb') {
            // ORB as an outer ring so it remains visible even when SP overlaps exactly
            ctx.beginPath();
            ctx.arc(position[0], position[1], ringRadius, 0, Math.PI * 2);
            ctx.strokeStyle = colors.color;
            ctx.lineWidth = isActive ? 4.5 : 3.5;
            ctx.stroke();

            ctx.beginPath();
            ctx.arc(position[0], position[1], coreRadius, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(8, 47, 73, 0.85)';
            ctx.fill();
        } else {
            // SuperPoint as the inner bright dot
            ctx.beginPath();
            ctx.arc(position[0], position[1], ringRadius, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(15, 23, 42, 0.72)';
            ctx.fill();

            ctx.beginPath();
            ctx.arc(position[0], position[1], coreRadius, 0, Math.PI * 2);
            ctx.fillStyle = colors.fill;
            ctx.fill();
            ctx.strokeStyle = 'rgba(15, 23, 42, 0.85)';
            ctx.lineWidth = 2;
            ctx.stroke();
        }

        const lineLen = isActive ? 125 : 80;
        if (theta !== undefined && theta !== null) {
            const rad = Number(theta) * Math.PI / 180;
            ctx.beginPath();
            ctx.moveTo(position[0], position[1]);
            ctx.lineTo(position[0] + Math.cos(rad) * lineLen, position[1] + Math.sin(rad) * lineLen);
            ctx.strokeStyle = colors.color;
            ctx.lineWidth = isActive ? 5 : 3;
            ctx.stroke();
        }

        const baseLabel = mode === 'superpoint' ? 'SP' : 'ORB';
        const angleLabel = theta !== undefined && theta !== null
            ? `${baseLabel} ${Number(theta).toFixed(1)} deg`
            : `${baseLabel} -`;
        ctx.font = '700 15px ui-sans-serif, system-ui, sans-serif';
        const textWidth = ctx.measureText(angleLabel).width;
        const boxW = textWidth + 18;
        const boxH = 24;
        const labelOffsetX = mode === 'orb' ? -boxW - 8 : 8;
        const labelOffsetY = mode === 'orb' ? -ringRadius - 18 : ringRadius + 10;
        const boxX = position[0] + labelOffsetX;
        const boxY = position[1] + labelOffsetY;
        ctx.fillStyle = colors.textBg;
        ctx.fillRect(boxX, boxY, boxW, boxH);
        ctx.strokeStyle = isActive ? 'rgba(255,255,255,0.45)' : 'rgba(255,255,255,0.18)';
        ctx.lineWidth = 1.5;
        ctx.strokeRect(boxX, boxY, boxW, boxH);
        ctx.fillStyle = mode === 'superpoint' ? '#f8fafc' : '#e0f2fe';
        ctx.fillText(angleLabel, boxX + 9, boxY + 16);
        ctx.restore();
    });

    if (drawnCount === 0) {
        ctx.save();
        ctx.fillStyle = 'rgba(15, 23, 42, 0.78)';
        ctx.fillRect(24, 24, 220, 42);
        ctx.fillStyle = '#e2e8f0';
        ctx.font = '600 16px ui-sans-serif, system-ui, sans-serif';
        ctx.fillText('No localization points for this frame', 38, 50);
        ctx.restore();
    }
}

async function showDebugModal() {
    const data = await loadDebugData();
    if (!data || !data.frames || data.frames.length === 0) {
        showToast('No debug data available', 'warning');
        return;
    }

    currentDebugFrame = 0;
    ensureDebugComparisonControls(data.frames[0]);
    setupDebugUIListeners();
    updateDebugFrame(0);
    document.getElementById('debugModal').classList.remove('hidden');
}

function setupDebugUIListeners() {
    const prevBtn = document.getElementById('prevDebugFrame');
    const nextBtn = document.getElementById('nextDebugFrame');
    const closeBtn = document.getElementById('closeDebugModal');
    const goBtn = document.getElementById('goToFrame');
    const frameInput = document.getElementById('frameInput');

    if (prevBtn) prevBtn.onclick = () => navigateDebugFrame(-1);
    if (nextBtn) nextBtn.onclick = () => navigateDebugFrame(1);
    if (closeBtn) closeBtn.onclick = closeDebugModal;
    if (goBtn) goBtn.onclick = debugGoToFrame;
    if (frameInput) {
        frameInput.onkeypress = (e) => { if (e.key === 'Enter') debugGoToFrame(); };
    }

    if (!debugKeyboardListenerAttached) {
        document.addEventListener('keydown', (e) => {
            const debugModal = document.getElementById('debugModal');
            if (!debugModal || debugModal.classList.contains('hidden')) return;
            if (e.key === 'ArrowLeft') navigateDebugFrame(-1);
            if (e.key === 'ArrowRight') navigateDebugFrame(1);
            if (e.key === 'Escape') {
                const matchViz = document.getElementById('matchVizOverlay');
                if (matchViz && !matchViz.classList.contains('hidden')) {
                    matchViz.classList.add('hidden');
                } else {
                    closeDebugModal();
                }
            }
        });
        debugKeyboardListenerAttached = true;
    }

    const closeMatchVizBtn = document.getElementById('closeMatchViz');
    if (closeMatchVizBtn) {
        closeMatchVizBtn.onclick = () => {
            document.getElementById('matchVizOverlay').classList.add('hidden');
        };
    }
}

function closeDebugModal() {
    document.getElementById('debugModal').classList.add('hidden');
}

function navigateDebugFrame(direction) {
    if (!debugData || !debugData.frames) return;
    const newIdx = currentDebugFrame + direction;
    if (newIdx >= 0 && newIdx < debugData.frames.length) {
        updateDebugFrame(newIdx);
    }
}

async function showMatchVisualization(frameIdx, keyframeId) {
    const overlay = document.getElementById('matchVizOverlay');
    const img = document.getElementById('matchVizImage');
    const label = document.getElementById('matchVizId');

    overlay.classList.remove('hidden');
    img.style.opacity = '0.5';
    if (label) label.textContent = `${keyframeId} (Loading...)`;

    const frame = debugData && debugData.frames ? debugData.frames[frameIdx] : null;
    const active = frame ? getActiveDebugComparison(frame).entry : null;
    const query = new URLSearchParams();
    const floorId = active?.floor_id || frame?.current_floor;
    if (floorId) query.set('floor_id', floorId);
    query.set('mode', selectedDebugComparisonMode);
    img.src = `/api/debug/match-viz/${frameIdx}/${keyframeId}?${query.toString()}`;

    img.onload = () => {
        img.style.opacity = '1';
        if (label) {
            const modeLabel = selectedDebugComparisonMode === 'superpoint' ? 'SuperPoint' : 'ORB';
            label.textContent = `${keyframeId} • ${modeLabel}`;
        }
    };

    img.onerror = () => {
        showToast('Failed to load match visualization', 'error');
        overlay.classList.add('hidden');
    };
}

document.getElementById('showDebugBtn')?.addEventListener('click', (event) => {
    event.preventDefault();
    event.stopImmediatePropagation();
    showDebugModal();
}, true);
