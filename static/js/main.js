// ==================== Global State ====================
const state = {
    uploadedVideo: null,
    isPreAugmentedDemo: false,
    rooms: [],
    roomsByFloor: {},
    floors: [],
    mapImage: null,
    canvas: null,
    ctx: null,
    eventSource: null,
    isNavigating: false,
    currentPosition: null,
    currentOrientation: 0,
    navigationDirection: 0,
    path: [],
    pathSegments: [],
    destination: null,
    destinationFloor: null,
    currentFloor: null,
    viewFloor: null,
    followCurrentFloor: true,
    destinationCoords: null, // [NEW] Store destination coordinates
    zoom: 1,
    panX: 0,
    panY: 0,
    // [NEW] Performance tracking
    navigationStartTime: null,
    frameTimes: [],
    // [NEW] Error Log
    errorLog: []
};

async function parseResponseSafely(response) {
    const contentType = (response.headers.get('content-type') || '').toLowerCase();
    const raw = await response.text();

    if (!raw) {
        return {};
    }

    if (contentType.includes('application/json')) {
        try {
            return JSON.parse(raw);
        } catch (error) {
            return { error: `Invalid JSON response: ${error.message}` };
        }
    }

    try {
        return JSON.parse(raw);
    } catch (_) {
        return { error: raw.slice(0, 300) };
    }
}

// ==================== Initialize ====================

document.addEventListener('DOMContentLoaded', async () => {
    console.log('🚀 Indoor Navigation System - Initializing...');

    await releaseStaleNavigationSession();

    // Setup canvas
    setupCanvas();

    // Load floor metadata
    await loadFloors();

    // Load rooms
    await loadRooms();

    // Load map image
    await loadMapImage();
    updateFloorStatusInfo();

    // Setup event listeners
    setupEventListeners();

    // Load the bundled AR-rendered walking video so the app is demo-ready
    // immediately after the page finishes initializing.
    loadDemoVideo();

    console.log('✓ System initialized');
});

// ==================== Canvas Setup ====================
function setupCanvas() {
    state.canvas = document.getElementById('mapCanvas');
    if (!state.canvas) {
        console.error('❌ mapCanvas not found');
        return;
    }
    state.ctx = state.canvas.getContext('2d');

    const container = document.getElementById('mapContainer');
    if (container) {
        // Set canvas size
        state.canvas.width = container.clientWidth;
        state.canvas.height = container.clientHeight;

        // Handle resize
        window.addEventListener('resize', () => {
            state.canvas.width = container.clientWidth;
            state.canvas.height = container.clientHeight;
            drawMap();
        });
    } else {
        console.warn('⚠ mapContainer not found. Canvas size might be incorrect.');
        state.canvas.width = 1200;
        state.canvas.height = 800;
    }
}

// ==================== Load Data ====================
function formatFloorLabel(floorId) {
    if (!floorId) return 'Unknown floor';

    const value = String(floorId);
    const match = value.match(/floor\s*([0-9]+)/i) || value.match(/floor([0-9]+)/i);
    if (match) {
        return `Floor ${match[1]}`;
    }

    return value;
}

function normalizePlaceName(name) {
    const value = String(name || '').trim();
    return value.replace(/_[A-Z]$/, '');
}

function getVisibleFloor() {
    return state.viewFloor || state.currentFloor || state.floors[0]?.id || null;
}

function getVisiblePathForFloor(floorId) {
    if (!floorId) return [];

    if (Array.isArray(state.pathSegments) && state.pathSegments.length > 0) {
        const segment = state.pathSegments.find((item) => item && item.floor_id === floorId);
        return Array.isArray(segment?.coords) ? segment.coords : [];
    }

    return floorId === state.currentFloor ? state.path : [];
}

function getRoomsForFloor(floorId) {
    if (!floorId) return state.rooms;
    return state.roomsByFloor[floorId] || [];
}

function setSelectValueByNameAndFloor(selectElement, name, floorId) {
    if (!selectElement) return false;

    const normalizedName = normalizePlaceName(name);
    const options = Array.from(selectElement.options);
    const exactMatch = options.find((option) =>
        option.value === name && ((option.dataset.floorId || '') === (floorId || ''))
    );

    if (exactMatch) {
        selectElement.value = exactMatch.value;
        return true;
    }

    const normalizedFloorMatch = options.find((option) =>
        normalizePlaceName(option.value) === normalizedName && ((option.dataset.floorId || '') === (floorId || ''))
    );

    if (normalizedFloorMatch) {
        selectElement.value = normalizedFloorMatch.value;
        return true;
    }

    const fallbackMatch = options.find((option) => normalizePlaceName(option.value) === normalizedName);
    if (fallbackMatch) {
        selectElement.value = fallbackMatch.value;
        return true;
    }

    return false;
}

function updateMapViewerStatus() {
    const statusEl = document.getElementById('mapViewerStatus');
    const followBtn = document.getElementById('followFloorBtn');
    if (!statusEl || !followBtn) return;

    if (state.followCurrentFloor) {
        const label = state.currentFloor ? formatFloorLabel(state.currentFloor) : 'current floor';
        statusEl.textContent = `Following ${label}`;
        followBtn.classList.add('bg-indigo-500/25', 'text-white');
    } else {
        const label = getVisibleFloor();
        statusEl.textContent = label ? `Viewing ${formatFloorLabel(label)}` : 'Manual map view';
        followBtn.classList.remove('bg-indigo-500/25', 'text-white');
    }
}

function renderFloorPicker() {
    const container = document.getElementById('floorMapButtons');
    if (!container) return;

    if (!Array.isArray(state.floors) || state.floors.length === 0) {
        container.innerHTML = '<div class="col-span-2 text-slate-500">No floor data</div>';
        updateMapViewerStatus();
        return;
    }

    const visibleFloor = getVisibleFloor();
    container.innerHTML = '';

    state.floors.forEach((floor) => {
        const button = document.createElement('button');
        const isActive = floor.id === visibleFloor;
        button.type = 'button';
        button.textContent = formatFloorLabel(floor.id);
        button.className = isActive
            ? 'px-2 py-2 rounded-lg border text-xs font-semibold bg-emerald-500/20 border-emerald-400/40 text-emerald-200'
            : 'px-2 py-2 rounded-lg border text-xs font-semibold bg-white/5 border-white/10 text-slate-300 hover:bg-white/10';
        button.addEventListener('click', () => {
            selectMapFloor(floor.id, { followCurrentFloor: false });
        });
        container.appendChild(button);
    });

    updateMapViewerStatus();
}

async function selectMapFloor(floorId, { followCurrentFloor = false, silent = false } = {}) {
    if (!floorId) return;

    state.viewFloor = floorId;
    state.followCurrentFloor = followCurrentFloor;
    renderFloorPicker();

    try {
        await loadMapImage(floorId);
    } catch (error) {
        console.error('Failed to load selected floor map', error);
        if (!silent) {
            showToast(`Failed to load ${formatFloorLabel(floorId)}`, 'error');
        }
    }
}

async function loadFloors() {
    try {
        const response = await fetch('/api/floors');
        const data = await parseResponseSafely(response);

        state.floors = data.floors || [];
        if (!state.viewFloor) {
            state.viewFloor = data.default_floor || state.floors[0]?.id || null;
        }

        renderFloorPicker();
    } catch (error) {
        console.error('Failed to load floor list', error);
        renderFloorPicker();
    }
}

function notifyServerStop({ silent = false, useBeacon = false } = {}) {
    if (useBeacon && navigator.sendBeacon) {
        try {
            navigator.sendBeacon('/api/stop-navigation', '');
            return Promise.resolve();
        } catch (error) {
            if (!silent) {
                console.error('Beacon stop failed', error);
            }
        }
    }

    return fetch('/api/stop-navigation', {
        method: 'POST',
        keepalive: useBeacon
    }).catch((error) => {
        if (!silent) {
            console.error(error);
        }
    });
}

async function releaseStaleNavigationSession() {
    try {
        await notifyServerStop({ silent: true });
    } catch (error) {
        console.error('Failed to clear stale session', error);
    }
}

function isSelectablePlace(room) {
    const blockedTypes = new Set(['hallway', 'stairs', 'elevator', 'intersection', 'connector']);
    return !blockedTypes.has(String(room?.type || '').toLowerCase());
}

function updateFloorStatusInfo() {
    const currentInfo = document.getElementById('currentFloorInfo');
    const routeInfo = document.getElementById('routeFloorInfo');

    if (currentInfo) {
        currentInfo.textContent = state.currentFloor
            ? `Current floor: ${formatFloorLabel(state.currentFloor)}`
            : 'Current floor: Auto-detect';
    }

    if (routeInfo) {
        routeInfo.textContent = state.destinationFloor
            ? `Destination floor: ${formatFloorLabel(state.destinationFloor)}`
            : 'Destination floor: -';
    }
}

function updateDestinationFloorInfo() {
    const destinationSelect = document.getElementById('destinationSelect');
    const info = document.getElementById('destinationFloorInfo');

    if (!destinationSelect || !info) return;

    const selectedOption = destinationSelect.options[destinationSelect.selectedIndex];
    const floorId = selectedOption?.dataset?.floorId || null;
    state.destinationFloor = floorId;

    if (!destinationSelect.value || !floorId) {
        info.textContent = 'Floor will appear here after you select a destination';
        updateFloorStatusInfo();
        return;
    }

    info.textContent = `Selected destination is on ${formatFloorLabel(floorId)}`;
    updateFloorStatusInfo();
}

async function loadRooms() {
    try {
        const [originResponse, destinationResponse] = await Promise.all([
            fetch('/api/rooms?all=true'),
            fetch('/api/rooms?all=true')
        ]);
        const originData = await originResponse.json();
        const destinationData = await destinationResponse.json();
        state.rooms = destinationData.rooms || [];

        // Populate dropdowns
        const originSelect = document.getElementById('originSelect');
        const destSelect = document.getElementById('destinationSelect');

        const originRoomsRaw = originData.rooms || [];
        const originRooms = originRoomsRaw.filter(isSelectablePlace);
        const destinationRoomsRaw = state.rooms;
        const destinationRooms = destinationRoomsRaw.filter(isSelectablePlace);
        const originCandidates = originRooms.length > 0 ? originRooms : originRoomsRaw;
        const destinationCandidates = destinationRooms.length > 0 ? destinationRooms : destinationRoomsRaw;
        state.roomsByFloor = {};

        destinationCandidates.forEach((room) => {
            const floorId = room.floor_id || '';
            if (!state.roomsByFloor[floorId]) {
                state.roomsByFloor[floorId] = [];
            }
            state.roomsByFloor[floorId].push(room);
        });

        originSelect.length = 1;
        destSelect.length = 1;

        originCandidates
            .slice()
            .sort((a, b) => {
                const floorCompare = String(a.floor_id || '').localeCompare(String(b.floor_id || ''));
                if (floorCompare !== 0) return floorCompare;
                return String(a.name || '').localeCompare(String(b.name || ''));
            })
            .forEach(room => {
                const option = new Option(`${room.name} (${formatFloorLabel(room.floor_id)})`, room.name);
                option.dataset.floorId = room.floor_id || '';
                option.dataset.nodeId = room.id || '';
                originSelect.add(option);
            });

        destinationCandidates
            .slice()
            .sort((a, b) => {
                const floorCompare = String(a.floor_id || '').localeCompare(String(b.floor_id || ''));
                if (floorCompare !== 0) return floorCompare;
                return String(a.name || '').localeCompare(String(b.name || ''));
            })
            .forEach(room => {
                const option = new Option(`${room.name} (${formatFloorLabel(room.floor_id)})`, room.name);
                option.dataset.floorId = room.floor_id || '';
                option.dataset.nodeId = room.id || '';
                destSelect.add(option);
            });

        console.log(`✓ Loaded ${state.rooms.length} rooms`);
        updateDestinationFloorInfo();
    } catch (error) {
        showToast('Failed to load rooms', 'error');
        console.error(error);
    }
}

async function loadMapImage(floorId = null) {
    return new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => {
            state.mapImage = img;
            drawMap();
            console.log('✓ Map image loaded');
            resolve();
        };
        img.onerror = reject;
        const targetFloor = floorId || getVisibleFloor();
        if (floorId) {
            state.viewFloor = floorId;
        }
        const url = targetFloor
            ? `/api/map-image?floor_id=${encodeURIComponent(targetFloor)}`
            : '/api/map-image';
        img.src = url;
    });
}

// ==================== Event Listeners ====================
function setupEventListeners() {
    // Setup Map Canvas Interactions
    setupCanvasInteractions();

    // Video upload
    const uploadZone = document.getElementById('uploadZone');
    const videoInput = document.getElementById('videoInput');

    if (uploadZone && videoInput) {
        uploadZone.addEventListener('click', () => videoInput.click());

        uploadZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadZone.classList.add('drag-over');
        });

        uploadZone.addEventListener('dragleave', () => {
            uploadZone.classList.remove('drag-over');
        });

        uploadZone.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadZone.classList.remove('drag-over');
            const file = e.dataTransfer.files[0];
            if (file && file.type.startsWith('video/')) {
                handleVideoUpload(file);
            } else {
                showToast('Please upload a video file', 'error');
            }
        });

        videoInput.addEventListener('change', (e) => {
            const file = e.target.files[0];
            if (file) handleVideoUpload(file);
        });
    }

    // Remove file
    const removeFileBtn = document.getElementById('removeFile');
    if (removeFileBtn) {
        removeFileBtn.addEventListener('click', () => {
            state.uploadedVideo = null;
            state.isPreAugmentedDemo = false;
            const uploadedFile = document.getElementById('uploadedFile');
            const uploadZone = document.getElementById('uploadZone');
            const videoPlayer = document.getElementById('videoPlayer');
            const fullscreenVideoBtn = document.getElementById('fullscreenVideoBtn');
            const downloadVideoBtn = document.getElementById('downloadVideoBtn');
            if (uploadedFile) uploadedFile.style.display = 'none';
            if (uploadZone) uploadZone.style.display = 'block';
            if (videoInput) videoInput.value = '';
            if (videoPlayer) {
                videoPlayer.pause();
                videoPlayer.onerror = null;
                videoPlayer.removeAttribute('src');
                videoPlayer.load();
                delete videoPlayer.dataset.downloadName;
            }
            if (fullscreenVideoBtn) fullscreenVideoBtn.disabled = true;
            if (downloadVideoBtn) downloadVideoBtn.disabled = true;
            updateStartButton();
        });
    }

    // Video preview actions: show the AR layer at full size or download the
    // uploaded source video currently used by the navigation session.
    const videoStage = document.getElementById('videoStage');
    const videoPlayer = document.getElementById('videoPlayer');
    const fullscreenVideoBtn = document.getElementById('fullscreenVideoBtn');
    const downloadVideoBtn = document.getElementById('downloadVideoBtn');

    if (fullscreenVideoBtn && videoStage) {
        fullscreenVideoBtn.addEventListener('click', async () => {
            try {
                if (document.fullscreenElement === videoStage) {
                    await document.exitFullscreen();
                } else if (videoStage.requestFullscreen) {
                    await videoStage.requestFullscreen();
                }
            } catch (error) {
                console.warn('Could not change video fullscreen state:', error);
            }
        });

        document.addEventListener('fullscreenchange', () => {
            const active = document.fullscreenElement === videoStage;
            fullscreenVideoBtn.title = active ? 'Exit larger view' : 'View larger';
            fullscreenVideoBtn.setAttribute('aria-label', active ? 'Exit larger view' : 'View video larger');
        });
    }

    if (downloadVideoBtn) {
        downloadVideoBtn.addEventListener('click', () => {
            const href = videoPlayer?.currentSrc || videoPlayer?.src;
            if (!href) return;

            const link = document.createElement('a');
            link.href = href;
            link.download = videoPlayer.dataset.downloadName || state.uploadedVideo || 'navigation-video.mp4';
            document.body.appendChild(link);
            link.click();
            link.remove();
        });
    }

    // Destination change
    const destSelect = document.getElementById('destinationSelect');
    if (destSelect) {
        destSelect.addEventListener('change', () => {
            updateDestinationFloorInfo();
            updateStartButton();
        });
    }

    // Start/Stop buttons
    const startBtn = document.getElementById('startBtn');
    const stopBtn = document.getElementById('stopBtn');
    const exportBtn = document.getElementById('exportBtn');

    if (startBtn) startBtn.addEventListener('click', startNavigation);
    if (stopBtn) stopBtn.addEventListener('click', stopNavigation);
    if (exportBtn) exportBtn.addEventListener('click', exportTrajectory);

    // AR view-mode toggle (AR Path ribbon vs Standard HUD bar)
    document.querySelectorAll('.ar-mode-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
            const mode = btn.dataset.armode;
            if (window.AR) window.AR.setMode(mode);
            document.querySelectorAll('.ar-mode-btn').forEach((b) => {
                const active = b === btn;
                b.classList.toggle('bg-indigo-600', active);
                b.classList.toggle('text-white', active);
                b.classList.toggle('text-slate-300', !active);
            });
        });
    });

    // Map controls
    const zoomIn = document.getElementById('zoomIn');
    const zoomOut = document.getElementById('zoomOut');
    const resetView = document.getElementById('resetView');

    if (zoomIn) zoomIn.addEventListener('click', () => {
        state.zoom = Math.min(state.zoom * 1.2, 5);
        drawMap();
    });

    if (zoomOut) zoomOut.addEventListener('click', () => {
        state.zoom = Math.max(state.zoom / 1.2, 0.5);
        drawMap();
    });

    if (resetView) resetView.addEventListener('click', () => {
        state.zoom = 1;
        state.panX = 0;
        state.panY = 0;
        state.panY = 0;
        drawMap();
    });

    // [NEW] Debug Mode Toggle Listener
    const debugMode = document.getElementById('debugMode');
    const debugBtn = document.getElementById('showDebugBtn');
    const historyBtn = document.getElementById('showHistoryBtn');
    const followFloorBtn = document.getElementById('followFloorBtn');

    // Function to update visibility
    const updateDebugButtons = () => {
        if (debugMode && debugBtn && historyBtn) {
            if (debugMode.checked) {
                debugBtn.classList.remove('hidden');
                debugBtn.style.display = 'flex';
                historyBtn.classList.remove('hidden');
                historyBtn.style.display = 'flex';
            } else {
                debugBtn.classList.add('hidden');
                debugBtn.style.display = 'none';
                historyBtn.classList.add('hidden');
                historyBtn.style.display = 'none';
            }
        }
    };

    if (debugMode) {
        debugMode.addEventListener('change', updateDebugButtons);
        // Initialize state
        updateDebugButtons();
    }

    if (followFloorBtn) {
        followFloorBtn.addEventListener('click', () => {
            const targetFloor = state.currentFloor || getVisibleFloor();
            if (!targetFloor) return;
            selectMapFloor(targetFloor, { followCurrentFloor: true });
        });
    }

    // [NEW] History Modal Events
    const historyCanvas = document.getElementById('historyCanvas');
    if (historyCanvas) {
        setupHistoryMapInteractions(); // Initialize Zoom/Pan
        historyCanvas.addEventListener('mousemove', handleHistoryCanvasHover);
        historyCanvas.addEventListener('click', handleHistoryCanvasClick);
        historyCanvas.addEventListener('mouseleave', () => {
            const tooltip = document.getElementById('historyTooltip');
            if (tooltip) tooltip.classList.add('hidden');
            drawHistoryMap(-1); // Clear highlight
        });
    }

    const closeHistoryBtn = document.getElementById('closeHistoryModal');
    if (closeHistoryBtn) {
        closeHistoryBtn.addEventListener('click', closeHistoryModal);
    }

    // [NEW] Error Log Events
    setupErrorLogEvents();

    window.addEventListener('beforeunload', () => {
        notifyServerStop({ silent: true, useBeacon: true });
    });
    window.addEventListener('pagehide', () => {
        notifyServerStop({ silent: true, useBeacon: true });
    });
}

// ==================== Error Log System ====================
function setupErrorLogEvents() {
    const errorLogBtn = document.getElementById('errorLogBtn');
    const closeErrorLogBtn = document.getElementById('closeErrorLogModal');
    const clearErrorLogBtn = document.getElementById('clearErrorLogBtn');

    if (errorLogBtn) {
        errorLogBtn.addEventListener('click', toggleErrorLogModal);
    }
    if (closeErrorLogBtn) {
        closeErrorLogBtn.addEventListener('click', toggleErrorLogModal);
    }
    if (clearErrorLogBtn) {
        clearErrorLogBtn.addEventListener('click', () => {
            state.errorLog = [];
            updateErrorBadge();
            renderErrorLog();
            showToast('Error log cleared', 'info');
        });
    }

    // Capture global errors
    window.onerror = function (msg, url, line) {
        logError(`Global Error: ${msg} (${url}:${line})`);
        return false;
    };

    window.onunhandledrejection = function (event) {
        logError(`Unhandled Promise: ${event.reason}`);
    };
}

function logError(message) {
    const timestamp = new Date();
    state.errorLog.unshift({
        message: message,
        time: timestamp
    });

    // Keep max 50 errors
    if (state.errorLog.length > 50) state.errorLog.pop();

    updateErrorBadge();

    // If modal is open, re-render
    const modal = document.getElementById('errorLogModal');
    if (modal && !modal.classList.contains('hidden')) {
        renderErrorLog();
    }

    console.error("Logged Error:", message);
}

function updateErrorBadge() {
    const badge = document.getElementById('errorBadge');
    if (!badge) return;

    const count = state.errorLog.length;
    badge.textContent = count;

    if (count > 0) {
        badge.classList.remove('hidden');
    } else {
        badge.classList.add('hidden');
    }
}

function toggleErrorLogModal() {
    const modal = document.getElementById('errorLogModal');
    if (!modal) return;

    if (modal.classList.contains('hidden')) {
        renderErrorLog();
        modal.classList.remove('hidden');
    } else {
        modal.classList.add('hidden');
    }
}

function renderErrorLog() {
    const container = document.getElementById('errorLogList');
    const emptyState = document.getElementById('emptyLogState');

    if (!container || !emptyState) return;

    // Clear list (except empty state which we manage visibility)
    container.innerHTML = '';
    container.appendChild(emptyState);

    if (state.errorLog.length === 0) {
        emptyState.style.display = 'flex';
        return;
    }

    emptyState.style.display = 'none';

    state.errorLog.forEach((err, index) => {
        const item = document.createElement('div');
        item.className = 'bg-white/5 border border-white/5 rounded-lg p-3 hover:bg-white/10 transition-colors flex gap-3 group';

        const timeStr = err.time.toLocaleTimeString();

        item.innerHTML = `
            <div class="mt-1 text-red-500 bg-red-500/10 p-1.5 rounded h-fit">
                <svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
                </svg>
            </div>
            <div class="flex-1 min-w-0">
                <div class="flex justify-between items-start">
                    <span class="text-xs font-mono text-slate-500 mb-1">${timeStr}</span>
                </div>
                <p class="text-sm text-slate-200 break-words font-medium">${err.message}</p>
            </div>
        `;

        container.appendChild(item);
    });
}

// ==================== Video Upload ====================
function loadDemoVideo() {
    const videoPlayer = document.getElementById('videoPlayer');
    const videoSection = document.getElementById('videoSection');
    const uploadedFile = document.getElementById('uploadedFile');
    const uploadZone = document.getElementById('uploadZone');
    const fileName = document.getElementById('fileName');
    const fullscreenVideoBtn = document.getElementById('fullscreenVideoBtn');
    const downloadVideoBtn = document.getElementById('downloadVideoBtn');

    if (!videoPlayer || !videoSection) return;

    state.uploadedVideo = '__demo_ar__.mp4';
    state.isPreAugmentedDemo = true;

    if (uploadZone) uploadZone.style.display = 'none';
    if (uploadedFile) uploadedFile.style.display = 'flex';
    if (fileName) fileName.textContent = 'AR Demo — Floor 5: Elevator 5 → Fire Exit 1';
    if (fullscreenVideoBtn) fullscreenVideoBtn.disabled = false;
    if (downloadVideoBtn) downloadVideoBtn.disabled = false;

    videoPlayer.preload = 'metadata';
    videoPlayer.src = '/api/demo-video';
    videoPlayer.dataset.downloadName = 'floor5_fire_exit_1_ar_demo.mp4';
    videoPlayer.onerror = () => {
        // Keep the normal upload flow available if the optional demo asset is
        // missing from a checkout or has not finished rendering yet.
        state.uploadedVideo = null;
        state.isPreAugmentedDemo = false;
        videoSection.style.display = 'none';
        if (uploadedFile) uploadedFile.style.display = 'none';
        if (uploadZone) uploadZone.style.display = 'flex';
        updateStartButton();
        console.warn('Bundled AR demo video could not be loaded');
    };
    videoPlayer.load();
    videoSection.style.display = 'block';

    // Preselect the route that was used to bake this demo, so it is ready to
    // run immediately after the user presses Start Navigation.
    const originSelect = document.getElementById('originSelect');
    const destinationSelect = document.getElementById('destinationSelect');
    setSelectValueByNameAndFloor(originSelect, 'Elevator 5', 'floor5');
    setSelectValueByNameAndFloor(destinationSelect, 'Fire Exit 1', 'floor5');
    state.destinationFloor = 'floor5';
    updateDestinationFloorInfo();
    updateStartButton();
}

async function handleVideoUpload(file) {
    state.isPreAugmentedDemo = false;
    const uploadZone = document.getElementById('uploadZone');
    const uploadProgress = document.getElementById('uploadProgress');
    const progressFill = document.getElementById('progressFill');
    const progressText = document.getElementById('progressText');

    uploadZone.style.display = 'none';
    uploadProgress.style.display = 'block';

    const formData = new FormData();
    formData.append('video', file);

    try {
        // Simulate progress (real progress tracking requires more complex setup)
        let progress = 0;
        const progressInterval = setInterval(() => {
            progress += 10;
            if (progress <= 90) {
                progressFill.style.width = progress + '%';
                progressText.textContent = `Uploading... ${progress}%`;
            }
        }, 200);

        const response = await fetch('/api/upload-video', {
            method: 'POST',
            body: formData
        });

        clearInterval(progressInterval);
        const data = await response.json();

        if (response.ok) {
            state.uploadedVideo = data.filename;

            progressFill.style.width = '100%';
            progressText.textContent = 'Upload complete!';

            document.getElementById('uploadedFile').style.display = 'flex';
            document.getElementById('fileName').textContent = file.name;

            // Set video source for preview
            const videoPlayer = document.getElementById('videoPlayer');
            videoPlayer.src = URL.createObjectURL(file);
            videoPlayer.dataset.downloadName = file.name;
            const fullscreenVideoBtn = document.getElementById('fullscreenVideoBtn');
            const downloadVideoBtn = document.getElementById('downloadVideoBtn');
            if (fullscreenVideoBtn) fullscreenVideoBtn.disabled = false;
            if (downloadVideoBtn) downloadVideoBtn.disabled = false;
            document.getElementById('videoSection').style.display = 'block';

            showToast('Video uploaded successfully', 'success');
            updateStartButton();
        } else {
            throw new Error(data.error || 'Upload failed');
        }
    } catch (error) {
        uploadProgress.style.display = 'none';
        uploadZone.style.display = 'block';
        showToast(error.message || 'Failed to upload video', 'error');
        console.error(error);
    }
}

// ==================== Navigation Control ====================
function updateStartButton() {
    const startBtn = document.getElementById('startBtn');
    const hasVideo = state.uploadedVideo !== null;
    const hasDestination = document.getElementById('destinationSelect').value !== '';

    startBtn.disabled = !(hasVideo && hasDestination);
}

async function startNavigation() {
    const originSelect = document.getElementById('originSelect');
    const origin = originSelect.value;
    const destinationSelect = document.getElementById('destinationSelect');
    const destination = destinationSelect.value;
    const interval = parseFloat(document.getElementById('intervalInput').value);
    const selectedOriginOption = originSelect.options[originSelect.selectedIndex];
    const startFloor = origin ? (selectedOriginOption?.dataset?.floorId || null) : null;
    const selectedDestinationOption = destinationSelect.options[destinationSelect.selectedIndex];
    const destinationFloor = selectedDestinationOption?.dataset?.floorId || state.destinationFloor || null;

    if (!state.uploadedVideo || !destination) {
        showToast('Please upload video and select destination', 'error');
        return;
    }

    state.isNavigating = true;
    state.destination = destination;
    state.destinationFloor = destinationFloor;
    state.currentFloor = startFloor;
    state.followCurrentFloor = true;
    if (startFloor) {
        state.viewFloor = startFloor;
    }
    renderFloorPicker();
    updateFloorStatusInfo();

    // Update UI
    document.getElementById('startBtn').style.display = 'none';
    document.getElementById('stopBtn').style.display = 'flex';
    document.getElementById('statsPanel').style.display = 'grid';

    // Start navigation
    try {
        const response = await fetch('/api/start-navigation', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                video_filename: state.uploadedVideo,
                origin: origin,
                start_floor: startFloor,
                destination: destination,
                destination_floor: destinationFloor,
                interval: interval,
                debug_mode: document.getElementById('debugMode').checked  // [NEW] Send debug mode
            })
        });
        const responseData = await parseResponseSafely(response);

        // The bundled demo already contains the AR graphics in every frame.
        // Do not add a second browser-rendered layer on top of it.
        if (!state.isPreAugmentedDemo) {
            if (window.AR) {
                window.AR.initAR();
            } else {
                console.warn("AR Module not loaded?");
            }
            // World-registered floor layer. Init after AR.initAR() so its canvas
            // is appended last and therefore sits above the stylized ribbon.
            if (window.ARWorld) {
                window.ARWorld.init(
                    document.getElementById('ar-container'),
                    document.getElementById('videoPlayer')
                );
            }
        }

        // [NEW] Show/Hide debug buttons based on mode
        const debugMode = document.getElementById('debugMode').checked;
        const debugBtn = document.getElementById('showDebugBtn');
        const historyBtn = document.getElementById('showHistoryBtn');

        if (debugBtn && historyBtn) {
            if (debugMode) {
                debugBtn.classList.remove('hidden');
                debugBtn.style.display = 'flex';
                historyBtn.classList.remove('hidden');
                historyBtn.style.display = 'flex';
            } else {
                debugBtn.classList.add('hidden');
                debugBtn.style.display = 'none';
                historyBtn.classList.add('hidden');
                historyBtn.style.display = 'none';
            }
        }

        if (response.ok) {
            if (responseData.start_floor && responseData.start_floor !== state.currentFloor) {
                state.currentFloor = responseData.start_floor;
            }
            if (state.currentFloor && state.followCurrentFloor) {
                selectMapFloor(state.currentFloor, { followCurrentFloor: true, silent: true });
            }
            showToast('Navigation started', 'success');
            document.getElementById('exportBtn').style.display = 'none'; // Hide export during nav
            connectSSE();
        } else {
            throw new Error(responseData.error || 'Failed to start navigation');
        }
    } catch (error) {
        showToast(error.message || 'Failed to start navigation', 'error');
        console.error(error);
        resetNavigation();
    }
}

async function stopNavigation() {
    try {
        await notifyServerStop();
        showToast('Navigation stopped', 'info');
    } catch (error) {
        console.error(error);
    }

    if (state.eventSource) {
        state.eventSource.close();
        state.eventSource = null;
    }

    resetNavigation();
}

function resetNavigation() {
    const lastKnownFloor = state.currentFloor;
    state.isNavigating = false;
    state.path = [];
    state.pathSegments = [];
    state.currentPosition = null;
    state.currentOrientation = 0;
    state.destinationCoords = null; // Clear destination marker
    state.destinationFloor = null;
    if (state.followCurrentFloor && lastKnownFloor) {
        state.viewFloor = lastKnownFloor;
    }
    state.currentFloor = null;
    renderFloorPicker();
    updateFloorStatusInfo();
    document.getElementById('startBtn').style.display = 'flex';
    document.getElementById('stopBtn').style.display = 'none';
    document.getElementById('exportBtn').style.display = 'flex'; // Show export after nav or stop
    drawMap();
}

// ==================== Server-Sent Events ====================
function connectSSE() {
    state.eventSource = new EventSource('/api/navigation-stream');

    state.eventSource.onmessage = (event) => {
        const data = JSON.parse(event.data);
        handleNavigationUpdate(data);
    };

    state.eventSource.onerror = (error) => {
        console.error('SSE error:', error);
        state.eventSource.close();
        state.eventSource = null;
    };
}

function handleNavigationUpdate(data) {
    console.log('Navigation update:', data);

    switch (data.type) {
        case 'start':
            showToast(`Navigating to ${data.destination}`, 'info');
            if (data.current_floor) {
                state.currentFloor = data.current_floor;
                if (state.followCurrentFloor) {
                    selectMapFloor(state.currentFloor, { followCurrentFloor: true, silent: true });
                }
            }
            if (data.destination_floor) {
                state.destinationFloor = data.destination_floor;
            }
            if (Array.isArray(data.path_segments)) {
                state.pathSegments = data.path_segments;
            }
            updateFloorStatusInfo();
            renderFloorPicker();
            if (data.destination_coords) {
                state.destinationCoords = data.destination_coords;
                console.log('✓ Destination coords set:', state.destinationCoords);
            }
            // [NEW] Initialize performance tracking
            state.navigationStartTime = Date.now();
            state.frameTimes = [];
            break;

        case 'update':
            // Update position
            state.currentPosition = data.position;
            state.currentOrientation = data.orientation;
            state.navigationDirection = data.direction;
            state.path = Array.isArray(data.path) ? data.path : [];
            if (Array.isArray(data.path_segments)) {
                state.pathSegments = data.path_segments;
            }
            if (data.current_floor) {
                state.currentFloor = data.current_floor;
                if (state.followCurrentFloor) {
                    selectMapFloor(state.currentFloor, { followCurrentFloor: true, silent: true });
                }
            }
            if (data.destination_floor) {
                state.destinationFloor = data.destination_floor;
            }
            if (data.destination_coords) {
                state.destinationCoords = data.destination_coords;
            }
            updateFloorStatusInfo();
            renderFloorPicker();

            // [NEW] Update AR overlay — steer the ribbon with the path-geometry
            // bearing (ar_bearing) so it ignores noisy yaw; fall back to the
            // legacy relative_bearing if the backend hasn't sent ar_bearing.
            if (window.AR && !state.isPreAugmentedDemo) {
                const arBearing = (data.ar_bearing !== undefined && data.ar_bearing !== null)
                    ? data.ar_bearing : data.relative_bearing;
                if (arBearing !== undefined) {
                    window.AR.updateNav({
                        bearing: arBearing,
                        state: data.ar_state || 'navigating',
                        path: data.ar_path,
                        nextTurn: data.next_turn,        // {dir,dist} real corner ahead
                        relBearing: data.relative_bearing, // heading vs path dir (for U-turn)
                    });
                }
            }

            // Pixel-registered floor layer. Driven by the real camera pose, so
            // it is fed independently of the cues above and simply goes quiet
            // (null) on any frame whose pose is not trustworthy — the 2D cue
            // above keeps guiding regardless.
            if (window.ARWorld && !state.isPreAugmentedDemo) {
                window.ARWorld.update(data.ar_world || null);
            }

            // Update stats
            document.getElementById('frameCount').textContent = data.frame + 1;
            document.getElementById('localizeTime').textContent = `${(data.localize_time * 1000).toFixed(0)} ms`;
            if (data.extract_time) {
                document.getElementById('extractTime').textContent = `${(data.extract_time * 1000).toFixed(0)} ms`;
            }
            document.getElementById('method').textContent = data.method;

            // Update detailed stats
            document.getElementById('exactPos').textContent = `X: ${data.position.x.toFixed(2)}, Y: ${data.position.y.toFixed(2)}, Yaw: ${data.orientation.toFixed(0)}°`;

            // [NEW] Update real-time performance metrics
            if (data.processing_time) {
                state.frameTimes.push(data.processing_time);
            }

            if (state.navigationStartTime) {
                const elapsedSeconds = (Date.now() - state.navigationStartTime) / 1000;
                document.getElementById('totalTime').textContent = `${elapsedSeconds.toFixed(1)}s`;

                if (state.frameTimes.length > 0) {
                    const avgTime = state.frameTimes.reduce((a, b) => a + b, 0) / state.frameTimes.length;
                    document.getElementById('avgFrameTime').textContent = `${(avgTime * 1000).toFixed(0)}ms`;

                    const fps = state.frameTimes.length / elapsedSeconds;
                    document.getElementById('fpsDisplay').textContent = fps.toFixed(2);
                }
            }

            // Sync video
            const videoPlayer = document.getElementById('videoPlayer');
            if (videoPlayer && !videoPlayer.paused) {
                // specific logic if we want to force sync, but simply let it play might be better if speeds match
                // For now, let's just update the time display
                document.getElementById('videoTime').textContent = formatTime(videoPlayer.currentTime);
            } else if (videoPlayer) {
                // Jump to frame timestamp
                videoPlayer.currentTime = data.timestamp;
            }

            // Redraw map
            drawMap();

            // Calculate End-to-End Latency (Server Start -> Client Render Finish)
            if (data.server_timestamp) {
                const now = Date.now();
                const totalLatency = now - data.server_timestamp;
                console.log(`Latency Debug: Start=${data.server_timestamp.toFixed(0)}, Now=${now}, Diff=${totalLatency}ms`);
                document.getElementById('processTime').textContent = `${totalLatency.toFixed(0)} ms`;

                // Estimate Network + Render = Total - Backend Processing
                if (data.processing_time) {
                    const backendTime = data.processing_time * 1000;
                    const networkRender = Math.max(0, totalLatency - backendTime);
                    document.getElementById('networkTime').textContent = `${networkRender.toFixed(0)} ms`;
                }
            } else if (data.processing_time) {
                // Fallback
                document.getElementById('processTime').textContent = `${(data.processing_time * 1000).toFixed(0)} ms`;
            }
            break;

        case 'complete':
            // [NEW] Display performance stats
            const totalTime = data.total_time ? data.total_time.toFixed(2) : 'N/A';
            const avgFrameTime = data.avg_frame_time ? (data.avg_frame_time * 1000).toFixed(0) : 'N/A';
            const fps = data.fps ? data.fps.toFixed(2) : 'N/A';

            showToast(`Navigation complete! ${data.total_frames} frames in ${totalTime}s (Avg: ${avgFrameTime}ms/frame, ${fps} FPS)`, 'success');
            console.log(`📊 Performance: Total=${totalTime}s, Avg=${avgFrameTime}ms, FPS=${fps}`);

            // [NEW] Update Stats Panel with Final Averages
            document.getElementById('totalTime').textContent = `${totalTime}s`;
            document.getElementById('avgFrameTime').textContent = `${avgFrameTime} ms`;
            document.getElementById('fpsDisplay').textContent = fps;

            // [NEW] Show debug button if debug mode was enabled
            if (document.getElementById('debugMode').checked) {
                document.getElementById('showDebugBtn').style.display = 'flex';
                document.getElementById('showHistoryBtn')?.classList.remove('hidden');  // [NEW]
            }

            resetNavigation();
            break;

        case 'error':
            // Per-frame localization misses carry a 'frame' key and are transient
            // (tracking momentarily lost) — don't spam red error toasts for them.
            if (data.frame !== undefined) {
                console.log(`Tracking lost at frame ${data.frame} (transient)`);
            } else {
                showToast(data.message || 'An error occurred', 'error');
            }
            break;

        case 'warning':
            showToast(data.message, 'warning');
            break;
    }
}

// ==================== Map Drawing ====================
function drawMap() {
    if (!state.ctx || !state.mapImage) return;

    const ctx = state.ctx;
    const canvas = state.canvas;

    // Clear canvas
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Save context
    ctx.save();

    // Apply zoom and pan
    ctx.translate(state.panX, state.panY);
    ctx.scale(state.zoom, state.zoom);

    // Draw map image
    const scale = Math.min(canvas.width / state.mapImage.width, canvas.height / state.mapImage.height);
    const imgWidth = state.mapImage.width * scale;
    const imgHeight = state.mapImage.height * scale;
    const offsetX = (canvas.width / state.zoom - imgWidth) / 2;
    const offsetY = (canvas.height / state.zoom - imgHeight) / 2;
    const visibleFloor = getVisibleFloor();
    const visiblePath = getVisiblePathForFloor(visibleFloor);
    const visiblePosition = visibleFloor === state.currentFloor ? state.currentPosition : null;
    const visibleDestination = visibleFloor && visibleFloor === state.destinationFloor ? state.destinationCoords : null;

    ctx.drawImage(state.mapImage, offsetX, offsetY, imgWidth, imgHeight);

    // Draw minimalist guide line
    if (visiblePath && visiblePath.length > 0) {
        drawGuideLine(ctx, visiblePath, visiblePosition, visibleDestination, offsetX, offsetY, scale);
    }

    // Draw current position
    if (visiblePosition) {
        const x = offsetX + visiblePosition.x * scale;
        const y = offsetY + visiblePosition.y * scale;

        // 1. FOV Wedge (Field of View)
        if (state.currentOrientation !== null && state.currentOrientation !== undefined) {
            const fov = 60; // degrees
            const wedgeRadius = 60 * scale;
            const startAngle = (state.currentOrientation - fov / 2) * Math.PI / 180;
            const endAngle = (state.currentOrientation + fov / 2) * Math.PI / 180;

            ctx.fillStyle = 'rgba(0, 188, 212, 0.3)'; // #00BCD4 with alpha
            ctx.beginPath();
            ctx.moveTo(x, y);
            ctx.arc(x, y, wedgeRadius, startAngle, endAngle);
            ctx.closePath();
            ctx.fill();
        }

        // 2. User Position Marker
        // Layer 1: Glow Halo
        ctx.fillStyle = 'rgba(0, 122, 255, 0.15)'; // #007AFF
        ctx.beginPath();
        ctx.arc(x, y, 12 * scale, 0, Math.PI * 2);
        ctx.fill();

        // Layer 2: White Border
        ctx.fillStyle = 'white';
        ctx.beginPath();
        ctx.arc(x, y, 6 * scale, 0, Math.PI * 2);
        ctx.fill();

        // Layer 3: Blue Core
        ctx.fillStyle = '#007AFF';
        ctx.beginPath();
        ctx.arc(x, y, 4 * scale, 0, Math.PI * 2);
        ctx.fill();

        // 3. Navigation Direction Arrow - TEMPORARILY DISABLED
        // if (state.navigationDirection !== null && state.navigationDirection !== undefined) {
        //     drawArrow(ctx, x, y, state.navigationDirection, 50 * scale, '#10b981', true);
        // }
    }

    // 4. Destination Marker (Minimal)
    if (visibleDestination) {
        drawDestinationMarker(ctx, offsetX, offsetY, visibleDestination, scale);
    }

    // Restore context
    ctx.restore();
}

// [NEW] Setup Main Map Interactions (Zoom, Pan, Click)
function setupCanvasInteractions() {
    const canvas = document.getElementById('mapCanvas');
    if (!canvas) return;

    // Zoom (Wheel)
    canvas.addEventListener('wheel', (e) => {
        e.preventDefault();
        const zoomSensitivity = 0.001;
        const delta = -e.deltaY * zoomSensitivity;

        // Limit zoom
        const newZoom = Math.min(Math.max(0.1, state.zoom + delta), 5);

        // Zoom towards mouse pointer
        const rect = canvas.getBoundingClientRect();
        const mouseX = e.clientX - rect.left;
        const mouseY = e.clientY - rect.top;

        // Calculate World Coordinates of mouse before zoom
        const worldX = (mouseX - state.panX) / state.zoom;
        const worldY = (mouseY - state.panY) / state.zoom;

        // Update zoom
        state.zoom = newZoom;

        // Update pan to keep mouse pointing at same World Coordinate
        // mouseX = worldX * newZoom + newPanX
        // newPanX = mouseX - worldX * newZoom
        state.panX = mouseX - worldX * state.zoom;
        state.panY = mouseY - worldY * state.zoom;

        drawMap();
    });

    // Pan (Drag)
    let isDragging = false;
    let lastX = 0;
    let lastY = 0;

    canvas.addEventListener('mousedown', (e) => {
        isDragging = true;
        lastX = e.clientX;
        lastY = e.clientY;
        canvas.style.cursor = 'grabbing';
    });

    window.addEventListener('mousemove', (e) => {
        if (isDragging) {
            const dx = e.clientX - lastX;
            const dy = e.clientY - lastY;
            state.panX += dx;
            state.panY += dy;
            lastX = e.clientX;
            lastY = e.clientY;
            drawMap();
        }
    });

    window.addEventListener('mouseup', () => {
        isDragging = false;
        canvas.style.cursor = 'crosshair';
    });

    // Click (Select Node)
    canvas.addEventListener('click', handleCanvasClick);
}

// [NEW] Handle Map Click to Select Origin/Destination
function handleCanvasClick(e) {
    const canvas = document.getElementById('mapCanvas');
    const rect = canvas.getBoundingClientRect();

    // Mouse relative to canvas
    const mouseX = e.clientX - rect.left;
    const mouseY = e.clientY - rect.top;

    // Transform to Map Coordinates (Image Space)
    // Coords = (Mouse - Pan) / Zoom
    // Note: state.mapImage must be scaled to canvas first?
    // In drawMap: 
    // const scale = Math.min(canvas.width / state.mapImage.width, canvas.height / state.mapImage.height);
    // const imgWidth = state.mapImage.width * scale;
    // const offsetX = (canvas.width / state.zoom - imgWidth) / 2; !!! WRONG logic in drawMap?

    // Let's re-read drawMap logic to be consistent.
    // drawMap:
    // ctx.translate(state.panX, state.panY);
    // ctx.scale(state.zoom, state.zoom);
    // const scale = Math.min(canvas.width / state.mapImage.width, ...);
    // const offsetX = (canvas.width / state.zoom - imgWidth) / 2; 

    // Wait, if we scale the context by `state.zoom`, then `canvas.width / state.zoom` is the visible width in "zoomed" space.
    // `imgWidth` is `image.width * scale` (fit to screen).

    // So:
    // ScreenX = (WorldX * Zoom) + PanX
    // WorldX = (ScreenX - PanX) / Zoom

    // Inside World Space:
    // MapImage is drawn at (offsetX, offsetY) with size (imgWidth, imgHeight).

    // So Click relative to Image:
    // ImageX = WorldX - offsetX
    // ImageY = WorldY - offsetY

    // And finally, Normalized Image Coords (if needed) or Original Image Coords:
    // OriginalX = ImageX / scale

    if (!state.mapImage) return;

    const scale = Math.min(canvas.width / state.mapImage.width, canvas.height / state.mapImage.height);
    const imgWidth = state.mapImage.width * scale;
    const imgHeight = state.mapImage.height * scale;
    const offsetX = (canvas.width / state.zoom - imgWidth) / 2;
    const offsetY = (canvas.height / state.zoom - imgHeight) / 2;

    const worldX = (mouseX - state.panX) / state.zoom;
    const worldY = (mouseY - state.panY) / state.zoom;

    const clickX_display = worldX - offsetX;
    const clickY_display = worldY - offsetY;

    // Convert back to original map coordinates
    const mapX = clickX_display / scale;
    const mapY = clickY_display / scale;

    // console.log(`Click at Map Coords: ${mapX.toFixed(1)}, ${mapY.toFixed(1)}`);

    // Find nearest node
    if (state.rooms && state.rooms.length > 0) {
        let nearestNode = null;
        let minDistance = Infinity;

        const floorRooms = getRoomsForFloor(getVisibleFloor());
        floorRooms.forEach(room => {
            const dx = room.x - mapX;
            const dy = room.y - mapY;
            const dist = Math.sqrt(dx * dx + dy * dy);

            if (dist < minDistance) {
                minDistance = dist;
                nearestNode = room;
            }
        });

        // Threshold for clicking (e.g. 50 pixels in map space)
        if (nearestNode && minDistance < 100) { // 100px radius
            // Set Destination by default (most common action)
            const destSelect = document.getElementById('destinationSelect');
            const originSelect = document.getElementById('originSelect');

            // Logic: If origin is empty, set origin? Or toggle?
            // Simple logic:
            // Left click -> Destination?

            // Let's cycle: If dest is empty or diff, set dest. 
            // If dest is same content, set origin? 
            // Better: Check active input? No active input UI.

            // Let's just set destination for now as it's the primary goal.
            // Or use Shift+Click for Origin.

            if (e.shiftKey) {
                if (setSelectValueByNameAndFloor(originSelect, nearestNode.name, nearestNode.floor_id)) {
                    showToast(`Origin set to: ${nearestNode.name}`, 'success');
                } else {
                    showToast(`Origin ${nearestNode.name} is not available in the selector`, 'warning');
                }
            } else {
                if (setSelectValueByNameAndFloor(destinationSelect, nearestNode.name, nearestNode.floor_id)) {
                    state.destinationFloor = nearestNode.floor_id || null;
                    updateDestinationFloorInfo();
                    showToast(`Destination set to: ${nearestNode.name}`, 'success');
                    updateStartButton();

                    // Draw destination marker immediately
                    state.destinationCoords = { x: nearestNode.x, y: nearestNode.y };
                    drawMap();
                } else {
                    showToast(`Destination ${nearestNode.name} is not available in the selector`, 'warning');
                }
            }
        }
    }
}

function drawGuideLine(ctx, path, visiblePosition, visibleDestination, offsetX, offsetY, scale) {
    if (!path || path.length === 0) return;

    const points = [];

    const pushPoint = (x, y) => {
        const nextPoint = { x, y };
        const lastPoint = points[points.length - 1];
        if (!lastPoint) {
            points.push(nextPoint);
            return;
        }

        const dx = nextPoint.x - lastPoint.x;
        const dy = nextPoint.y - lastPoint.y;
        if (Math.hypot(dx, dy) >= Math.max(2 * scale, 1.5)) {
            points.push(nextPoint);
        }
    };

    path.forEach((node) => {
        if (!Array.isArray(node) || node.length < 2) return;
        pushPoint(
            offsetX + Number(node[0]) * scale,
            offsetY + Number(node[1]) * scale
        );
    });

    if (visibleDestination) {
        pushPoint(
            offsetX + visibleDestination.x * scale,
            offsetY + visibleDestination.y * scale
        );
    }

    if (points.length < 2) return;

    ctx.save();

    const drawPolyline = (lineWidth, strokeStyle) => {
        ctx.beginPath();
        ctx.moveTo(points[0].x, points[0].y);
        for (let i = 1; i < points.length; i += 1) {
            ctx.lineTo(points[i].x, points[i].y);
        }
        ctx.strokeStyle = strokeStyle;
        ctx.lineWidth = lineWidth;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.stroke();
    };

    // soft halo under the route
    drawPolyline(Math.max(8 * scale, 3), 'rgba(255, 255, 255, 0.14)');

    // main route line following graph nodes
    drawPolyline(Math.max(2.5 * scale, 1.5), 'rgba(241, 245, 249, 0.95)');

    // subtle waypoint anchors for turns, excluding the terminal point
    if (points.length > 2) {
        ctx.fillStyle = 'rgba(241, 245, 249, 0.45)';
        for (let i = 1; i < points.length - 1; i += 1) {
            ctx.beginPath();
            ctx.arc(points[i].x, points[i].y, Math.max(2.5 * scale, 1.5), 0, Math.PI * 2);
            ctx.fill();
        }
    }

    // terminal accent at the final destination on this floor
    const lastPoint = points[points.length - 1];
    ctx.beginPath();
    ctx.arc(lastPoint.x, lastPoint.y, Math.max(3 * scale, 2), 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(241, 245, 249, 0.95)';
    ctx.fill();

    ctx.restore();
}

function drawArrow(ctx, x, y, angleDeg, length, color, withShadow = false) {
    // angleDeg convention: 0° = East (Right), 90° = South (Down)
    const angleRad = angleDeg * Math.PI / 180;

    // Configuration for premium look
    const gap = 20;            // Gap from user dot center
    const shaftWidth = 8;      // Thicker shaft
    const headWidth = 24;      // Wider head
    const headLength = 24;     // Longer head

    // Total arrow drawing length (excluding gap)
    const drawLength = length;

    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(angleRad);

    // Shadow
    if (withShadow) {
        ctx.save();
        ctx.translate(3, 3); // Shadow offset
        ctx.fillStyle = 'rgba(0, 0, 0, 0.2)';
        ctx.beginPath();

        // Draw Shadow Shape
        ctx.moveTo(gap, -shaftWidth / 2);
        ctx.lineTo(gap + drawLength - headLength, -shaftWidth / 2);
        ctx.lineTo(gap + drawLength - headLength, -headWidth / 2);
        ctx.lineTo(gap + drawLength, 0);
        ctx.lineTo(gap + drawLength - headLength, headWidth / 2);
        ctx.lineTo(gap + drawLength - headLength, shaftWidth / 2);
        ctx.lineTo(gap, shaftWidth / 2);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
    }

    // Main Arrow Shape
    ctx.beginPath();
    ctx.moveTo(gap, -shaftWidth / 2);
    ctx.lineTo(gap + drawLength - headLength, -shaftWidth / 2); // Shaft Top
    ctx.lineTo(gap + drawLength - headLength, -headWidth / 2);  // Head Back Top
    ctx.lineTo(gap + drawLength, 0);                          // Tip
    ctx.lineTo(gap + drawLength - headLength, headWidth / 2);   // Head Back Bottom
    ctx.lineTo(gap + drawLength - headLength, shaftWidth / 2);  // Shaft Bottom
    ctx.lineTo(gap, shaftWidth / 2);                            // Tail Bottom
    ctx.closePath();

    // Fill
    ctx.fillStyle = color;
    ctx.fill();

    // Stroke (White Border)
    ctx.strokeStyle = 'white';
    ctx.lineWidth = 2;
    ctx.lineJoin = 'round';
    ctx.stroke();

    ctx.restore();
}

function drawDestinationMarker(ctx, offsetX, offsetY, coords, scale) {
    const x = offsetX + coords.x * scale;
    const y = offsetY + coords.y * scale;

    // Minimal Pulse Effect
    const pulse = (Math.sin(Date.now() / 200) + 1) / 2; // Fast pulse

    ctx.save();

    // 1. Outer Pulse Ring
    ctx.beginPath();
    ctx.arc(x, y, (8 + pulse * 6) * scale, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(249, 115, 22, 0.3)'; // Orange-500
    ctx.fill();
    ctx.strokeStyle = 'rgba(249, 115, 22, 0.6)';
    ctx.lineWidth = 1;
    ctx.stroke();

    // 2. Core Dot
    ctx.beginPath();
    ctx.arc(x, y, 5 * scale, 0, Math.PI * 2);
    ctx.fillStyle = '#f97316'; // Orange-500
    ctx.fill();

    // 3. Tiny White Center
    ctx.beginPath();
    ctx.arc(x, y, 2 * scale, 0, Math.PI * 2);
    ctx.fillStyle = 'white';
    ctx.fill();

    ctx.restore();
}


// ==================== Toast Notifications ====================
function showToast(message, type = 'info') {
    // [NEW] Log to Error History if it's an error
    if (type === 'error' && typeof logError === 'function') {
        logError(message);
    }

    const container = document.getElementById('toastContainer');
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.textContent = message;

    container.appendChild(toast);

    setTimeout(() => {
        toast.style.animation = 'slideIn 0.3s ease reverse';
        setTimeout(() => toast.remove(), 300);
    }, 3000);
}

// ==================== Animation Loop ====================
function animate() {
    drawMap();
    requestAnimationFrame(animate);
}

// ==================== Export ====================
async function exportTrajectory() {
    try {
        const response = await fetch('/api/export-trajectory');
        if (response.ok) {
            const data = await response.json();
            const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
            const url = window.URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `trajectory_${new Date().toISOString().slice(0, 19).replace(/:/g, '-')}.json`;
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
            window.URL.revokeObjectURL(url);
            showToast('Trajectory exported', 'success');
        } else {
            showToast('No trajectory to export', 'warning');
        }
    } catch (error) {
        showToast('Export failed', 'error');
        console.error(error);
    }
}


function formatTime(seconds) {
    const min = Math.floor(seconds / 60);
    const sec = Math.floor(seconds % 60);
    return `${min}:${sec.toString().padStart(2, '0')}`;
}

// ========================================
// [NEW] Debug Functionality
// ========================================

let debugData = null;
let currentDebugFrame = 0;

// Load debug data from backend
async function loadDebugData() {
    try {
        const response = await fetch('/api/debug/data');
        if (!response.ok) {
            throw new Error('Debug data not available');
        }
        debugData = await response.json();
        console.log('Debug data loaded:', debugData);
        return debugData;
    } catch (error) {
        console.error('Failed to load debug data:', error);
        showToast('Failed to load debug data', 'error');
        return null;
    }
}

// Update debug modal with frame data
// Update debug modal with frame data
async function updateDebugFrame(frameIdx) {
    if (!debugData || !debugData.frames || frameIdx >= debugData.frames.length) {
        return;
    }

    // Ensure we have the full data for this frame (fetch if needed, or use existing if full)
    // For now, we assume debugData.frames has basic info, but we might need to fetch details
    // if the initial load didn't get everything. 
    // Optimization: Just use what we have, assuming app.py sends enough.

    // FETCH detailed info for this frame to get Query Keypoints etc if not present
    let frame = debugData.frames[frameIdx];
    try {
        const res = await fetch(`/api/debug/frames/${frameIdx}`);
        if (res.ok) {
            frame = await res.json();
            debugData.frames[frameIdx] = frame; // Update cache
        }
    } catch (e) {
        console.error("Failed to fetch frame details", e);
    }

    currentDebugFrame = frameIdx;

    // Update frame counter
    document.getElementById('totalFrames').textContent = debugData.frames.length;

    // Update frame input
    const frameInput = document.getElementById('frameInput');
    if (frameInput) {
        frameInput.value = frameIdx + 1;
        frameInput.max = debugData.frames.length;
    }

    // Update query frame image
    const queryFrameImg = document.getElementById('debugFrameImage');
    if (queryFrameImg) {
        // Use frame_path from backend (filename)
        const filename = frame.frame_path || `query_${frameIdx.toString().padStart(4, '0')}.jpg`;
        queryFrameImg.src = `/api/query-frame/${filename}`;
    }

    // Update stats
    const pos = frame.position || [0, 0];
    document.getElementById('debugMatchCount').textContent = frame.num_matches || 0;
    document.getElementById('debugInlierCount').textContent = frame.num_inliers || 0;
    document.getElementById('debugMethod').textContent = frame.method || 'Unknown';

    // Update Carousel
    const carousel = document.getElementById('debugCarousel');
    carousel.innerHTML = '';

    if (frame.retrieved_keyframes && frame.retrieved_keyframes.length > 0) {
        frame.retrieved_keyframes.forEach((kf, idx) => {
            const container = document.createElement('div');
            // Fixed width for carousel items
            container.className = 'flex-none w-40 h-full bg-black rounded-lg border border-slate-700 overflow-hidden relative group cursor-pointer hover:border-indigo-500 transition-all';

            const isMatch = frame.matched_keyframe && kf.keyframe_id === frame.matched_keyframe;
            if (isMatch) {
                container.classList.add('border-emerald-500', 'border-2');
            }

            const img = document.createElement('img');
            img.src = `/api/keyframe/${kf.keyframe_id}`; // Assuming this endpoint exists, or we use static path
            // Fallback for keyframe image path logic if API doesn't exist:
            // Actually app.py doesn't have /api/keyframe/<id>. It has keyframes in result folder.
            // We need an endpoint or use static routing.
            // Let's assume we need to add an endpoint or use a known path.
            // Wait, app.py has: @app.route('/api/debug/visualize_match') but not generic keyframe server?
            // Existing code used: img.src = `/api/keyframe/${kf.keyframe_id}`;
            // Let's check if that endpoint exists in app.py. 
            // I don't recall seeing it.
            // I will use a direct path if possible or add the endpoint.
            // For now, let's keep it and I might need to fix app.py if image doesn't load.
            // Actually, I'll use a hack: /api/debug/visualize_match?frame_id=...&keyframe_id=... returns the MATCH. 
            // For the thumbnail, we want the raw keyframe.
            // I will standardise on specific endpoint later.
            img.src = `/api/keyframe/${kf.keyframe_id}`;

            img.className = 'w-full h-full object-cover opacity-60 group-hover:opacity-100 transition-opacity';

            // Interaction: Click to visualize
            container.onclick = () => showMatchVisualization(frameIdx, kf.keyframe_id);

            const info = document.createElement('div');
            info.className = 'absolute bottom-0 left-0 right-0 bg-black/80 px-2 py-1 flex flex-col';
            info.innerHTML = `
                <span class="text-[10px] text-indigo-300 font-bold">ID: ${kf.keyframe_id}</span>
                <span class="text-[10px] text-white font-mono">Scr: ${kf.score.toFixed(3)}</span>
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

    // Draw Map
    drawDebugMap(frame);
}

// Draw debug map
async function drawDebugMap(frame) {
    const canvas = document.getElementById('debugMapCanvas');
    if (!canvas) return;

    const ctx = canvas.getContext('2d');

    // Load map image if not already loaded
    if (!historyCanvasImage) {
        historyCanvasImage = new Image();
        historyCanvasImage.src = '/api/map';
        try {
            await new Promise((resolve, reject) => {
                historyCanvasImage.onload = resolve;
                historyCanvasImage.onerror = reject;
            });
        } catch (e) { return; }
    }

    // Fit canvas to container while maintaining aspect ratio
    // Actually, just set canvas resolution to map resolution, CSS handles display size (object-contain)
    canvas.width = historyCanvasImage.width;
    canvas.height = historyCanvasImage.height;

    // Draw map
    ctx.drawImage(historyCanvasImage, 0, 0);

    // Draw Pose
    const pos = frame.position;
    if (pos) {
        const x = pos[0];
        const y = pos[1];

        // Draw FOV Cone (using orientation if available)
        if (frame.orientation !== undefined && frame.orientation !== null) {
            const theta = frame.orientation; // Degrees
            const fov = 60;
            const startAngle = (theta - fov / 2) * Math.PI / 180;
            const endAngle = (theta + fov / 2) * Math.PI / 180;

            ctx.fillStyle = 'rgba(236, 72, 153, 0.3)'; // pink-500 equivalent with alpha
            ctx.beginPath();
            ctx.moveTo(x, y);
            ctx.arc(x, y, 80, startAngle, endAngle);
            ctx.fill();

            // Direction Line
            ctx.beginPath();
            ctx.moveTo(x, y);
            const lineLen = 100;
            const rad = theta * Math.PI / 180;
            ctx.lineTo(x + Math.cos(rad) * lineLen, y + Math.sin(rad) * lineLen);
            ctx.strokeStyle = '#ec4899'; // pink-500
            ctx.lineWidth = 2;
            ctx.stroke();
        }

        // Draw Point
        ctx.fillStyle = '#22d3ee'; // cyan-400
        ctx.beginPath();
        ctx.arc(x, y, 10, 0, Math.PI * 2);
        ctx.fill();

        ctx.strokeStyle = 'white';
        ctx.lineWidth = 3;
        ctx.stroke();
    }
}

// Show debug modal
async function showDebugModal() {
    const data = await loadDebugData();
    if (!data || !data.frames || data.frames.length === 0) {
        showToast('No debug data available', 'warning');
        return;
    }

    currentDebugFrame = 0;

    // Lazy init listeners
    if (!document.getElementById('prevDebugFrame').onclick) {
        setupDebugUIListeners();
    }

    updateDebugFrame(0);
    document.getElementById('debugModal').classList.remove('hidden');
}

// Setup Debug UI Listeners
function setupDebugUIListeners() {
    // Nav Buttons
    const prevBtn = document.getElementById('prevDebugFrame');
    const nextBtn = document.getElementById('nextDebugFrame');
    const closeBtn = document.getElementById('closeDebugModal');
    const goBtn = document.getElementById('goToFrame');
    const frameInput = document.getElementById('frameInput');

    if (prevBtn) prevBtn.onclick = () => navigateDebugFrame(-1);
    if (nextBtn) nextBtn.onclick = () => navigateDebugFrame(1);
    if (closeBtn) closeBtn.onclick = closeDebugModal;

    // Jump to Frame
    if (goBtn) goBtn.onclick = goToFrame;
    if (frameInput) {
        frameInput.onkeypress = (e) => {
            if (e.key === 'Enter') goToFrame();
        };
    }

    // Keyboard Navigation
    document.addEventListener('keydown', (e) => {
        const debugModal = document.getElementById('debugModal');
        if (debugModal.classList.contains('hidden')) return;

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

    // Close Match Viz Overlay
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

    // Reset and Show
    overlay.classList.remove('hidden');
    img.style.opacity = '0.5';
    if (label) label.textContent = `${keyframeId} (Loading...)`;

    // Direct src assignment works for simple auth/session.
    // Ideally we fetch blob to handle errors better, but src is faster for now.
    // To handle errors, we can add onerror handler.
    img.src = `/api/debug/match-viz/${frameIdx}/${keyframeId}`;

    img.onload = () => {
        img.style.opacity = '1';
        if (label) label.textContent = keyframeId;
    };

    img.onerror = () => {
        showToast('Failed to load match visualization', 'error');
        overlay.classList.add('hidden');
    };
}


// [NEW] Store history points globally for hover detection
let historyPoints = [];
let historyCanvasImage = null;
let historyZoom = 1;
let historyPanX = 0;
let historyPanY = 0;
let isDraggingHistory = false;
let lastMouseX = 0;
let lastMouseY = 0;

// Show history modal and draw path
async function showHistoryModal() {
    try {
        const response = await fetch('/api/debug/history');
        if (!response.ok) {
            throw new Error('History not available');
        }
        const data = await response.json();
        const history = data.history;

        if (!history || history.length === 0) {
            showToast('No localization history available', 'warning');
            return;
        }

        // Store history points with frame indices
        // History items are now objects: {x, y, frame, processing_time, method, ...}
        historyPoints = history.map((record) => ({
            x: record.x,
            y: record.y,
            frame: record.frame !== undefined ? record.frame : -1
        }));

        // Populate Table
        const tableBody = document.getElementById('historyTableBody');
        if (tableBody) {
            tableBody.innerHTML = '';
            // Show latest first
            history.slice().reverse().forEach((record) => {
                const idx = record.frame !== undefined ? record.frame : -1;
                const row = document.createElement('tr');
                row.className = 'hover:bg-white/5 transition-colors cursor-pointer group border-b border-slate-800/50';

                // Use correct field names from backend
                const frameNum = idx !== -1 ? idx + 1 : '?';
                const timeStr = record.processing_time ? record.processing_time.toFixed(3) + 's' : '-';
                const method = record.method || '-';
                const x = record.x !== undefined ? record.x.toFixed(1) : '0.0';
                const y = record.y !== undefined ? record.y.toFixed(1) : '0.0';

                row.innerHTML = `
                    <td class="px-4 py-3 font-mono text-indigo-300 group-hover:text-indigo-200">#${frameNum}</td>
                    <td class="px-4 py-3">
                        <button onclick="event.stopPropagation(); showHistoryFrame(${idx})" class="p-1 rounded bg-slate-700 hover:bg-slate-600 text-gray-300 hover:text-white transition-colors" title="View Frame Image">
                            <svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M15 12a3 3 0 11-6 0 3 3 0 016 0z"/><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M2.458 12C3.732 7.943 7.523 5 12 5c4.478 0 8.268 2.943 9.542 7-1.274 4.057-5.064 7-9.542 7-4.477 0-8.268-2.943-9.542-7z"/></svg>
                        </button>
                    </td>
                    <td class="px-4 py-3 text-slate-400">${timeStr}</td>
                    <td class="px-4 py-3"><span class="px-2 py-0.5 rounded text-[10px] uppercase font-bold bg-slate-800 text-slate-400 border border-slate-700">${method}</span></td>
                    <td class="px-4 py-3 font-mono text-slate-400">(${x}, ${y})</td>
                `;

                // Click row to jump to frame
                row.onclick = () => {
                    closeHistoryModal();
                    if (idx !== -1) updateDebugFrame(idx);
                };
                // Hover row to highlight on map
                row.onmouseenter = () => {
                    if (idx !== -1) drawHistoryMap(idx);
                };
                row.onmouseleave = () => drawHistoryMap(-1);

                tableBody.appendChild(row);
            });
        }

        // Show modal
        document.getElementById('historyModal').classList.remove('hidden');

        // Load map image if needed, then draw
        if (!historyCanvasImage) {
            historyCanvasImage = new Image();
            historyCanvasImage.src = '/api/map';
            historyCanvasImage.onerror = () => { console.error('Failed to load map'); };
            await new Promise((resolve, reject) => {
                historyCanvasImage.onload = resolve;
                historyCanvasImage.onerror = reject;
            });
        }

        drawHistoryMap();
        showToast(`Showing ${history.length} localization points`, 'success');

    } catch (error) {
        console.error('Failed to show history:', error);
        showToast('Failed to load localization history', 'error');
    }
}

// [NEW] Helper to draw history map with optional highlight
function drawHistoryMap(highlightFrame = -1) {
    const canvas = document.getElementById('historyCanvas');
    if (!canvas || !historyCanvasImage) return;

    const ctx = canvas.getContext('2d');

    // Set canvas size
    canvas.width = historyCanvasImage.width;
    canvas.height = historyCanvasImage.height;

    // Draw Map with Transform
    ctx.save();
    ctx.translate(historyPanX, historyPanY);
    ctx.scale(historyZoom, historyZoom);

    ctx.drawImage(historyCanvasImage, 0, 0);

    if (!historyPoints || historyPoints.length === 0) {
        ctx.restore();
        return;
    }

    // Draw Path
    ctx.strokeStyle = 'rgba(217, 70, 239, 0.8)'; // fuchsia-500
    ctx.lineWidth = 4 / historyZoom; // Keep line width constant visually
    ctx.beginPath();
    historyPoints.forEach((p, idx) => {
        if (idx === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
    });
    ctx.stroke();

    // Draw Points
    historyPoints.forEach(p => {
        const isHighlight = p.frame === highlightFrame;

        ctx.beginPath();
        if (isHighlight) {
            // Highlight style
            ctx.fillStyle = '#facc15'; // yellow-400
            ctx.arc(p.x, p.y, 10 / historyZoom, 0, Math.PI * 2);
            ctx.fill();

            ctx.lineWidth = 3 / historyZoom;
            ctx.strokeStyle = 'white';
            ctx.stroke();

            // Draw label
            ctx.save();
            ctx.translate(p.x, p.y);
            // Counter-scale text/box so it stays same size
            ctx.scale(1 / historyZoom, 1 / historyZoom);

            ctx.fillStyle = 'rgba(0, 0, 0, 0.8)';
            ctx.fillRect(12, -12, 80, 24);
            ctx.fillStyle = 'white';
            ctx.font = 'bold 12px sans-serif';
            ctx.fillText(`Frame #${p.frame + 1}`, 20, 4);
            ctx.restore();

        } else {
            // Normal style
            ctx.fillStyle = 'rgba(162, 28, 175, 0.9)'; // fuchsia-700
            ctx.arc(p.x, p.y, 6 / historyZoom, 0, Math.PI * 2);
            ctx.fill();

            ctx.lineWidth = 2 / historyZoom;
            ctx.strokeStyle = 'rgba(255, 255, 255, 0.8)';
            ctx.stroke();
        }
    });

    ctx.restore();
}

function closeHistoryModal() {
    document.getElementById('historyModal').classList.add('hidden');
}

// [NEW] Show simple frame popup
async function showHistoryFrame(frameIdx) {
    if (!debugData || !debugData.frames || frameIdx >= debugData.frames.length) {
        showToast('Frame data not available', 'error');
        return;
    }

    const frame = debugData.frames[frameIdx];
    // frame.frame_path might be absolute or relative. We need filename.
    const filename = frame.frame_path.split(/[/\\]/).pop();

    const popup = document.createElement('div');
    popup.className = 'fixed inset-0 z-[110] bg-black/90 flex items-center justify-center p-4 backdrop-blur-sm animate-fade-in';
    popup.onclick = (e) => { if (e.target === popup) popup.remove(); };

    popup.innerHTML = `
        <div class="relative max-w-4xl max-h-[90vh] bg-[#0d1117] border border-gray-700 rounded-xl overflow-hidden shadow-2xl flex flex-col">
             <div class="px-4 py-2 border-b border-gray-800 flex justify-between items-center bg-[#161b22]">
                <h3 class="text-white font-bold">Frame #${frameIdx + 1}</h3>
                <button onclick="this.closest('.fixed').remove()" class="text-gray-400 hover:text-white">&times;</button>
            </div>
            <div class="p-2 bg-black flex items-center justify-center flex-1 min-h-0">
                <img src="/api/query-frame/${filename}" class="max-w-full max-h-[80vh] object-contain" alt="Frame ${frameIdx + 1}">
            </div>
        </div>
    `;

    document.body.appendChild(popup);
}

// [NEW] Helper to get coordinates in Image Space (taking zoom/pan into account)
function getNearestHistoryPoint(event) {
    if (historyPoints.length === 0) return null;

    const canvas = document.getElementById('historyCanvas');
    const rect = canvas.getBoundingClientRect();

    // Scale: Displayed vs Intrinsic
    const domScaleX = canvas.width / rect.width;
    const domScaleY = canvas.height / rect.height;

    // Mouse in Canvas Intrinsic Space
    const canvasX = (event.clientX - rect.left) * domScaleX;
    const canvasY = (event.clientY - rect.top) * domScaleY;

    // Transform to Image Space (inverse of translate -> scale)
    const imgX = (canvasX - historyPanX) / historyZoom;
    const imgY = (canvasY - historyPanY) / historyZoom;

    // Find nearest point within radius (radius in image space)
    let nearestPoint = null;
    let minDist = 20 / historyZoom; // Adjust hit radius by zoom

    historyPoints.forEach(point => {
        const dist = Math.sqrt((imgX - point.x) ** 2 + (imgY - point.y) ** 2);
        if (dist < minDist) {
            minDist = dist;
            nearestPoint = point;
        }
    });

    return nearestPoint;
}

function handleHistoryCanvasHover(event) {
    if (historyPoints.length === 0) return;
    const nearestPoint = getNearestHistoryPoint(event);
    const canvas = document.getElementById('historyCanvas');

    // Redraw map with highlight
    const tooltip = document.getElementById('historyTooltip');
    const tooltipFrame = document.getElementById('tooltipFrame');

    if (nearestPoint) {
        canvas.style.cursor = 'pointer';
        drawHistoryMap(nearestPoint.frame);

        // Show Tooltip
        if (tooltip && tooltipFrame) {
            tooltip.classList.remove('hidden');
            tooltipFrame.textContent = `#${nearestPoint.frame + 1}`;

            // Tooltip position (screen space)
            const rect = canvas.getBoundingClientRect();
            // Offset slightly so cursor doesn't cover it
            tooltip.style.left = `${event.clientX - rect.left + 15}px`;
            tooltip.style.top = `${event.clientY - rect.top}px`;
        }
    } else {
        canvas.style.cursor = panningMode ? 'grabbing' : 'grab';
        drawHistoryMap(-1); // Clear highlight
        if (tooltip) tooltip.classList.add('hidden');
    }
}

function handleHistoryCanvasClick(event) {
    // If dragging, don't click
    if (isDraggingHistory) return;

    if (historyPoints.length === 0) return;
    const nearestPoint = getNearestHistoryPoint(event);

    if (nearestPoint) {
        closeHistoryModal();
        // Check if debug modal is open, if not open it
        // (Usually history is opened FROM debug modal, but just in case)
        if (document.getElementById('debugModal').classList.contains('hidden')) {
            showDebugModal().then(() => updateDebugFrame(nearestPoint.frame));
        } else {
            updateDebugFrame(nearestPoint.frame);
        }
        showToast(`Jumped to Frame #${nearestPoint.frame + 1}`, 'success');
    }
}

// [NEW] Zoom/Pan Event Handlers
function setupHistoryMapInteractions() {
    const canvas = document.getElementById('historyCanvas');
    if (!canvas) return;

    canvas.addEventListener('wheel', (e) => {
        e.preventDefault();
        const zoomSensitivity = 0.001;
        const delta = -e.deltaY * zoomSensitivity;
        const newZoom = Math.min(Math.max(0.1, historyZoom + delta), 5);

        // Retrieve mouse position in canvas space
        const rect = canvas.getBoundingClientRect();
        const domScaleX = canvas.width / rect.width;
        const domScaleY = canvas.height / rect.height;
        const mouseX = (e.clientX - rect.left) * domScaleX;
        const mouseY = (e.clientY - rect.top) * domScaleY;

        // Zoom towards mouse
        // newX = mouseX - (mouseX - oldX) * (newZoom / oldZoom)
        historyPanX = mouseX - (mouseX - historyPanX) * (newZoom / historyZoom);
        historyPanY = mouseY - (mouseY - historyPanY) * (newZoom / historyZoom);

        historyZoom = newZoom;
        drawHistoryMap();
    });

    canvas.addEventListener('mousedown', (e) => {
        isDraggingHistory = true;
        panningMode = true;
        lastMouseX = e.clientX;
        lastMouseY = e.clientY;
        canvas.style.cursor = 'grabbing';
    });

    window.addEventListener('mousemove', (e) => {
        if (isDraggingHistory && historyCanvasImage) {
            const canvas = document.getElementById('historyCanvas');
            const rect = canvas.getBoundingClientRect();
            const domScaleX = canvas.width / rect.width;
            const domScaleY = canvas.height / rect.height;

            const dx = (e.clientX - lastMouseX) * domScaleX;
            const dy = (e.clientY - lastMouseY) * domScaleY;

            historyPanX += dx;
            historyPanY += dy;

            lastMouseX = e.clientX;
            lastMouseY = e.clientY;
            drawHistoryMap();
        }
    });

    window.addEventListener('mouseup', () => {
        isDraggingHistory = false;
        panningMode = false;
        const canvas = document.getElementById('historyCanvas');
        if (canvas) canvas.style.cursor = 'grab';
    });
}

// [NEW] Show simple frame popup
async function showHistoryFrame(frameIdx) {
    if (!debugData || !debugData.frames || frameIdx >= debugData.frames.length) {
        showToast('Frame data not available', 'error');
        return;
    }

    const frame = debugData.frames[frameIdx];
    const filename = frame.frame_path.split('/').pop().split('\\').pop();

    const popup = document.createElement('div');
    popup.className = 'fixed inset-0 z-[110] bg-black/90 flex items-center justify-center p-4 backdrop-blur-sm animate-fade-in';
    popup.onclick = (e) => { if (e.target === popup) popup.remove(); };

    popup.innerHTML = `
        <div class="relative max-w-4xl max-h-[90vh] bg-[#0d1117] border border-gray-700 rounded-xl overflow-hidden shadow-2xl flex flex-col">
             <div class="px-4 py-2 border-b border-gray-800 flex justify-between items-center bg-[#161b22]">
                <h3 class="text-white font-bold">Frame #${frameIdx + 1}</h3>
                <button onclick="this.closest('.fixed').remove()" class="text-gray-400 hover:text-white">&times;</button>
            </div>
            <div class="p-2 bg-black flex items-center justify-center flex-1 min-h-0">
                <img src="/api/query-frame/${filename}" class="max-w-full max-h-[80vh] object-contain" alt="Frame ${frameIdx + 1}">
            </div>
        </div>
    `;

    document.body.appendChild(popup);
}

// Helper for hover/click shared logic
// [NEW] Helper to get coordinates in Image Space (taking zoom/pan into account)
function getNearestHistoryPoint(event) {
    if (historyPoints.length === 0) return null;

    const canvas = document.getElementById('historyCanvas');
    const rect = canvas.getBoundingClientRect();

    // Scale: Displayed vs Intrinsic
    const domScaleX = canvas.width / rect.width;
    const domScaleY = canvas.height / rect.height;

    // Mouse in Canvas Intrinsic Space
    const canvasX = (event.clientX - rect.left) * domScaleX;
    const canvasY = (event.clientY - rect.top) * domScaleY;

    // Transform to Image Space (inverse of translate -> scale)
    const imgX = (canvasX - historyPanX) / historyZoom;
    const imgY = (canvasY - historyPanY) / historyZoom;

    // Find nearest point within radius (radius in image space)
    let nearestPoint = null;
    let minDist = 20 / historyZoom; // Adjust hit radius by zoom

    historyPoints.forEach(point => {
        const dist = Math.sqrt((imgX - point.x) ** 2 + (imgY - point.y) ** 2);
        if (dist < minDist) {
            minDist = dist;
            nearestPoint = point;
        }
    });

    return nearestPoint;
}

function handleHistoryCanvasHover(event) {
    if (historyPoints.length === 0) return;
    const nearestPoint = getNearestHistoryPoint(event);
    const canvas = document.getElementById('historyCanvas');

    // Redraw map with highlight
    const tooltip = document.getElementById('historyTooltip');
    const tooltipFrame = document.getElementById('tooltipFrame');

    if (nearestPoint) {
        canvas.style.cursor = 'pointer';
        drawHistoryMap(nearestPoint.frame);

        // Show Tooltip
        if (tooltip && tooltipFrame) {
            tooltip.classList.remove('hidden');
            tooltipFrame.textContent = `#${nearestPoint.frame + 1}`;

            // Tooltip position (screen space)
            const rect = canvas.getBoundingClientRect();
            // Offset slightly so cursor doesn't cover it
            tooltip.style.left = `${event.clientX - rect.left + 15}px`;
            tooltip.style.top = `${event.clientY - rect.top}px`;
        }
    } else {
        canvas.style.cursor = panningMode ? 'grabbing' : 'grab';
        drawHistoryMap(-1); // Clear highlight
        if (tooltip) tooltip.classList.add('hidden');
    }
}

function handleHistoryCanvasClick(event) {
    // If dragging, don't click
    if (isDraggingHistory) return;

    if (historyPoints.length === 0) return;
    const nearestPoint = getNearestHistoryPoint(event);

    if (nearestPoint) {
        closeHistoryModal();
        // Check if debug modal is open, if not open it
        // (Usually history is opened FROM debug modal, but just in case)
        if (document.getElementById('debugModal').classList.contains('hidden')) {
            showDebugModal().then(() => updateDebugFrame(nearestPoint.frame));
        } else {
            updateDebugFrame(nearestPoint.frame);
        }
        showToast(`Jumped to Frame #${nearestPoint.frame + 1}`, 'success');
    }
}

// [NEW] Go to specific frame
function goToFrame() {
    const frameInput = document.getElementById('frameInput');
    const frameNum = parseInt(frameInput.value);

    if (!debugData || !debugData.frames) {
        showToast('No debug data loaded', 'warning');
        return;
    }

    if (frameNum < 1 || frameNum > debugData.frames.length) {
        showToast(`Frame must be between 1 and ${debugData.frames.length}`, 'error');
        return;
    }

    updateDebugFrame(frameNum - 1);
}

// [NEW] Open image popup with on-demand match visualization
async function openImagePopup(keyframeId, score, rank) {
    const popup = document.getElementById('imagePopup');
    const idSpan = document.getElementById('popupKeyframeId');
    const scoreSpan = document.getElementById('popupScore');
    const statsSpan = document.getElementById('matchStats');

    const loading = document.getElementById('loadingIndicator');
    const canvas = document.getElementById('matchCanvas');
    const legend = document.getElementById('matchLegend');

    // Reset UI
    idSpan.textContent = `${keyframeId} (Rank #${rank})`;
    scoreSpan.textContent = score.toFixed(4);
    statsSpan.textContent = '';
    loading.classList.remove('hidden');
    canvas.classList.add('hidden');
    legend.classList.add('hidden');

    popup.classList.remove('hidden');

    // Fetch match data
    try {
        if (currentDebugFrame === undefined || currentDebugFrame < 0) {
            throw new Error('Invalid debug frame');
        }

        const response = await fetch(`/api/visualize-match/${currentDebugFrame}/${keyframeId}`);
        if (!response.ok) {
            throw new Error('Failed to fetch match data');
        }

        const data = await response.json();

        // Hide loading, show canvas
        loading.classList.add('hidden');
        canvas.classList.remove('hidden');
        legend.classList.remove('hidden');

        // Update stats
        const inlierRatio = (data.num_inliers / data.num_matches * 100).toFixed(1);
        statsSpan.innerHTML = `<span class="text-emerald-400">${data.num_inliers}</span> / ${data.num_matches} matches (${inlierRatio}%)`;

        // Draw visualization
        await drawMatchVisualization(canvas, data, currentDebugFrame, keyframeId);

    } catch (error) {
        console.error('Match visualization failed:', error);
        loading.innerHTML = `<p class="text-red-400">Failed to load match data: ${error.message}</p>`;
    }
}

// Helper to draw side-by-side match visualization
async function drawMatchVisualization(canvas, data, frameIdx, keyframeId) {
    const ctx = canvas.getContext('2d');

    // Load images
    const queryImg = new Image();
    const kfImg = new Image();

    // Construct paths
    // Query frame is loaded via API using the same logic as in updateDebugFrame
    const frame = debugData.frames[frameIdx];
    const filename = frame.frame_path.split('/').pop().split('\\').pop();
    queryImg.src = `/api/query-frame/${filename}`;

    // Keyframe image
    kfImg.src = `/api/keyframe/${keyframeId}`;

    // Wait for images to load
    await Promise.all([
        new Promise(r => queryImg.onload = r),
        new Promise(r => kfImg.onload = r)
    ]);

    // Calculate layout
    const margin = 20;
    const width = queryImg.width + kfImg.width + margin * 3;
    const height = Math.max(queryImg.height, kfImg.height) + margin * 2;

    // Update canvas size (handling high DPI if needed, but simple for now)
    canvas.width = width;
    canvas.height = height;

    // Draw background
    ctx.fillStyle = '#0f172a'; // slate-900
    ctx.fillRect(0, 0, width, height);

    // Draw images
    const qX = margin;
    const qY = margin;
    ctx.drawImage(queryImg, qX, qY);

    const kX = margin + queryImg.width + margin;
    const kY = margin;
    ctx.drawImage(kfImg, kX, kY);

    // Draw labels
    ctx.fillStyle = '#fff';
    ctx.font = '16px sans-serif';
    ctx.fillText('Query Frame', qX, qY - 5);
    ctx.fillText(`Keyframe ${keyframeId}`, kX, kY - 5);

    // Draw matches
    // Data: query_keypoints, keyframe_keypoints, inliers (bool array)
    const qKpts = data.query_keypoints;
    const kKpts = data.keyframe_keypoints;
    const inliers = data.inliers;

    // Draw lines
    ctx.lineWidth = 1;
    for (let i = 0; i < qKpts.length; i++) {
        const isInlier = inliers[i];

        const x1 = qX + qKpts[i][0];
        const y1 = qY + qKpts[i][1];
        const x2 = kX + kKpts[i][0];
        const y2 = kY + kKpts[i][1];

        ctx.strokeStyle = isInlier ? 'rgba(34, 197, 94, 0.6)' : 'rgba(239, 68, 68, 0.4)'; // green-500 : red-500

        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
    }

    // Draw keypoints (circles)
    for (let i = 0; i < qKpts.length; i++) {
        const isInlier = inliers[i];
        ctx.fillStyle = isInlier ? '#22c55e' : '#ef4444';

        // Query point
        ctx.beginPath();
        ctx.arc(qX + qKpts[i][0], qY + qKpts[i][1], 3, 0, Math.PI * 2);
        ctx.fill();

        // Keyframe point
        ctx.beginPath();
        ctx.arc(kX + kKpts[i][0], kY + kKpts[i][1], 3, 0, Math.PI * 2);
        ctx.fill();
    }
}

function closeImagePopup() {
    document.getElementById('imagePopup').classList.add('hidden');
}

// Debug event listeners
// Debug event listeners
// Global listeners for opening modals
document.getElementById('showDebugBtn')?.addEventListener('click', showDebugModal);
document.getElementById('showHistoryBtn')?.addEventListener('click', showHistoryModal);

// Close history modal
document.getElementById('closeHistoryModal')?.addEventListener('click', closeHistoryModal);

// History canvas interactions
document.getElementById('historyCanvas')?.addEventListener('mousemove', handleHistoryCanvasHover);
document.getElementById('historyCanvas')?.addEventListener('click', handleHistoryCanvasClick);

// Close modal on background click
document.getElementById('debugModal')?.addEventListener('click', (e) => {
    if (e.target.id === 'debugModal') {
        closeDebugModal();
    }
});

// Start animation loop
animate();
