const state = {
    stream: null,
    running: false,
    inFlight: false,
    timer: null,
    mapImage: null,
    mapImageUrl: '',
    mapFloorId: null,
    latest: null,
    offscreen: document.createElement('canvas'),
    rooms: [],
    floors: []
};

const els = {
    video: document.getElementById('cameraVideo'),
    miniCanvas: document.getElementById('miniMapCanvas'),
    mapFloorPill: document.getElementById('mapFloorPill'),
    cameraStatus: document.getElementById('cameraStatus'),
    navStatus: document.getElementById('navStatus'),
    floorSelect: document.getElementById('floorSelect'),
    destinationSelect: document.getElementById('destinationSelect'),
    intervalInput: document.getElementById('intervalInput'),
    startBtn: document.getElementById('startCameraBtn'),
    stopBtn: document.getElementById('stopCameraBtn'),
    quickStartBtn: document.getElementById('quickStartCameraBtn'),
    quickStopBtn: document.getElementById('quickStopCameraBtn'),
    resultTag: document.getElementById('resultTag'),
    statFloor: document.getElementById('statFloor'),
    statXY: document.getElementById('statXY'),
    statYaw: document.getElementById('statYaw'),
    statDirection: document.getElementById('statDirection'),
    statMethod: document.getElementById('statMethod'),
    statMatch: document.getElementById('statMatch'),
    statTime: document.getElementById('statTime')
};

function formatFloorLabel(floorId) {
    if (!floorId) return '-';
    const str = String(floorId);
    const match = str.match(/floor\s*([0-9]+)/i) || str.match(/floor([0-9]+)/i);
    if (match) return `Floor ${match[1]}`;
    return str;
}

function normalizeAngle(deg) {
    let value = Number(deg || 0);
    while (value > 180) value -= 360;
    while (value <= -180) value += 360;
    return value;
}

function setCameraStatus(text, ok = false) {
    els.cameraStatus.textContent = text;
    if (ok) {
        els.cameraStatus.classList.add('ok');
    } else {
        els.cameraStatus.classList.remove('ok');
    }
}

function setNavStatus(text, ok = false) {
    els.navStatus.textContent = text;
    if (ok) {
        els.navStatus.classList.add('ok');
    } else {
        els.navStatus.classList.remove('ok');
    }
}

async function loadFloorsAndRooms() {
    try {
        const [floorsRes, roomsRes] = await Promise.all([
            fetch('/api/floors'),
            fetch('/api/rooms?all=true')
        ]);
        const floorsData = await floorsRes.json();
        const roomsData = await roomsRes.json();

        state.floors = floorsData.floors || [];
        state.rooms = roomsData.rooms || [];

        state.floors.forEach((floor) => {
            const opt = document.createElement('option');
            opt.value = floor.id;
            opt.textContent = floor.label || formatFloorLabel(floor.id);
            els.floorSelect.appendChild(opt);
        });

        const sortedRooms = [...state.rooms].sort((a, b) => {
            const aName = String(a.name || '');
            const bName = String(b.name || '');
            if (aName === bName) {
                return String(a.floor_id || '').localeCompare(String(b.floor_id || ''));
            }
            return aName.localeCompare(bName, undefined, { numeric: true, sensitivity: 'base' });
        });

        sortedRooms.forEach((room) => {
            const opt = document.createElement('option');
            opt.value = room.name || '';
            opt.dataset.floorId = room.floor_id || '';
            const floorLabel = room.floor_id ? ` (${formatFloorLabel(room.floor_id)})` : '';
            opt.textContent = `${room.name}${floorLabel}`;
            els.destinationSelect.appendChild(opt);
        });
    } catch (error) {
        console.error('Failed to load floors/rooms:', error);
        setNavStatus('Failed to load floors/rooms');
    }
}

function getCaptureIntervalMs() {
    const parsed = Number(els.intervalInput.value);
    if (!Number.isFinite(parsed)) return 1200;
    return Math.max(200, Math.min(5000, Math.round(parsed)));
}

function syncCameraButtons() {
    const running = !!state.running;
    if (els.startBtn) els.startBtn.disabled = running;
    if (els.stopBtn) els.stopBtn.disabled = !running;
    if (els.quickStartBtn) els.quickStartBtn.disabled = running;
    if (els.quickStopBtn) els.quickStopBtn.disabled = !running;
}

async function startCamera() {
    if (state.running) return;
    try {
        const constraints = {
            audio: false,
            video: {
                facingMode: { ideal: 'environment' },
                width: { ideal: 1280 },
                height: { ideal: 720 }
            }
        };

        state.stream = await navigator.mediaDevices.getUserMedia(constraints);
        els.video.srcObject = state.stream;
        await els.video.play();

        state.running = true;
        syncCameraButtons();
        setCameraStatus('Camera running', true);
        setNavStatus('Streaming frames to server...', true);
        loopCapture();
    } catch (error) {
        console.error('Failed to start camera:', error);
        setCameraStatus('Camera permission denied');
    }
}

function stopCamera() {
    state.running = false;
    if (state.timer) {
        clearTimeout(state.timer);
        state.timer = null;
    }
    if (state.stream) {
        state.stream.getTracks().forEach((track) => track.stop());
        state.stream = null;
    }
    els.video.srcObject = null;
    syncCameraButtons();
    state.inFlight = false;
    setCameraStatus('Camera stopped');
    setNavStatus('Waiting for frames');
}

function loopCapture() {
    if (!state.running) return;
    const interval = getCaptureIntervalMs();
    state.timer = setTimeout(async () => {
        if (!state.inFlight) {
            await sendCurrentFrame();
        }
        loopCapture();
    }, interval);
}

function captureFrameBlob() {
    const vw = els.video.videoWidth;
    const vh = els.video.videoHeight;
    if (!vw || !vh) return Promise.resolve(null);

    const maxWidth = 960;
    const scale = Math.min(1, maxWidth / vw);
    const cw = Math.max(1, Math.round(vw * scale));
    const ch = Math.max(1, Math.round(vh * scale));

    state.offscreen.width = cw;
    state.offscreen.height = ch;
    const ctx = state.offscreen.getContext('2d');
    ctx.drawImage(els.video, 0, 0, cw, ch);

    return new Promise((resolve) => {
        state.offscreen.toBlob((blob) => resolve(blob), 'image/jpeg', 0.78);
    });
}

async function sendCurrentFrame() {
    const blob = await captureFrameBlob();
    if (!blob) return;

    const formData = new FormData();
    formData.append('frame', blob, 'live_frame.jpg');

    const floorId = els.floorSelect.value;
    if (floorId) {
        formData.append('floor_id', floorId);
    }

    const selectedDestOption = els.destinationSelect.options[els.destinationSelect.selectedIndex];
    const destination = els.destinationSelect.value;
    const destinationFloor = selectedDestOption?.dataset?.floorId || '';
    if (destination) {
        formData.append('destination', destination);
        if (destinationFloor) {
            formData.append('destination_floor', destinationFloor);
        }
    }

    state.inFlight = true;
    try {
        const response = await fetch('/api/live-localize', {
            method: 'POST',
            body: formData
        });
        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || `HTTP ${response.status}`);
        }

        state.latest = data;
        updateResultPanel(data);
        await ensureMapLoaded(data.map_image_url, data.floor_id);
        drawMiniMap();
    } catch (error) {
        console.error('Live localization failed:', error);
        setNavStatus(`Localization error: ${error.message}`);
    } finally {
        state.inFlight = false;
    }
}

function updateResultPanel(data) {
    if (!data || !data.success) {
        const reason = data?.message || data?.error || 'Localization failed';
        els.resultTag.textContent = reason;
        setNavStatus(reason);
        return;
    }

    const pos = data.position || {};
    const x = Number(pos.x);
    const y = Number(pos.y);
    const yaw = Number(data.orientation || 0);
    const rel = Number(data.relative_bearing || 0);
    const method = data.method || '-';
    const inliers = Number(data.num_inliers || 0);
    const matches = Number(data.num_matches || 0);
    const ms = Number(data.localize_time || 0) * 1000;

    els.resultTag.textContent = data.nav_text || '-';
    els.statFloor.textContent = formatFloorLabel(data.floor_id);
    els.statXY.textContent = Number.isFinite(x) && Number.isFinite(y)
        ? `${x.toFixed(1)}, ${y.toFixed(1)}`
        : '-';
    els.statYaw.textContent = `${normalizeAngle(yaw).toFixed(1)}\u00B0`;
    els.statDirection.textContent = `${normalizeAngle(rel).toFixed(1)}\u00B0 (${data.nav_text || '-'})`;
    els.statMethod.textContent = method;
    els.statMatch.textContent = `${inliers} / ${matches}`;
    els.statTime.textContent = `${ms.toFixed(1)} ms`;

    setNavStatus(`Localized (${method})`, true);
}

function ensureImageLoaded(url) {
    return new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = reject;
        img.src = url;
    });
}

async function ensureMapLoaded(url, floorId) {
    if (!url) return;
    if (state.mapImage && state.mapImageUrl === url) {
        if (floorId) {
            state.mapFloorId = floorId;
            if (els.mapFloorPill) {
                els.mapFloorPill.textContent = `Map: ${formatFloorLabel(floorId)}`;
            }
        }
        return;
    }

    try {
        state.mapImage = await ensureImageLoaded(url);
        state.mapImageUrl = url;
        state.mapFloorId = floorId || state.mapFloorId;
        if (els.mapFloorPill) {
            els.mapFloorPill.textContent = `Map: ${formatFloorLabel(state.mapFloorId)}`;
        }
    } catch (error) {
        console.error('Failed to load map image:', error);
    }
}

function drawGuideLineMainStyle(ctx, path, destination, mapX, mapY, scale) {
    if (!Array.isArray(path) || path.length === 0) return;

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
        pushPoint(mapX(node[0]), mapY(node[1]));
    });

    if (destination && Number.isFinite(Number(destination.x)) && Number.isFinite(Number(destination.y))) {
        pushPoint(mapX(destination.x), mapY(destination.y));
    }

    if (points.length < 2) return;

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

    ctx.save();
    drawPolyline(Math.max(8 * scale, 3), 'rgba(255, 255, 255, 0.14)');
    drawPolyline(Math.max(2.5 * scale, 1.5), 'rgba(241, 245, 249, 0.95)');

    if (points.length > 2) {
        ctx.fillStyle = 'rgba(241, 245, 249, 0.45)';
        for (let i = 1; i < points.length - 1; i += 1) {
            ctx.beginPath();
            ctx.arc(points[i].x, points[i].y, Math.max(2.5 * scale, 1.5), 0, Math.PI * 2);
            ctx.fill();
        }
    }

    const lastPoint = points[points.length - 1];
    ctx.beginPath();
    ctx.arc(lastPoint.x, lastPoint.y, Math.max(3 * scale, 2), 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(241, 245, 249, 0.95)';
    ctx.fill();
    ctx.restore();
}

function drawMiniMap() {
    const canvas = els.miniCanvas;
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#060b16';
    ctx.fillRect(0, 0, w, h);

    if (!state.mapImage) {
        ctx.fillStyle = '#94a3b8';
        ctx.font = '16px sans-serif';
        ctx.fillText('No map', 16, 28);
        return;
    }

    const scale = Math.min(w / state.mapImage.width, h / state.mapImage.height);
    const imgW = state.mapImage.width * scale;
    const imgH = state.mapImage.height * scale;
    const offX = (w - imgW) / 2;
    const offY = (h - imgH) / 2;

    ctx.drawImage(state.mapImage, offX, offY, imgW, imgH);

    const latest = state.latest;
    if (!latest || !latest.success) return;

    const mapX = (x) => offX + Number(x || 0) * scale;
    const mapY = (y) => offY + Number(y || 0) * scale;

    const path = Array.isArray(latest.path) ? latest.path : [];
    const destination = latest.destination_coords;
    if (path.length > 1) {
        drawGuideLineMainStyle(ctx, path, destination, mapX, mapY, scale);
    }

    if (destination && Number.isFinite(Number(destination.x)) && Number.isFinite(Number(destination.y))) {
        const dx = mapX(destination.x);
        const dy = mapY(destination.y);
        ctx.save();
        ctx.strokeStyle = 'rgba(245, 158, 11, 0.95)';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(dx, dy, 8, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
    }

    const pos = latest.position || {};
    if (!Number.isFinite(Number(pos.x)) || !Number.isFinite(Number(pos.y))) return;

    const ux = mapX(pos.x);
    const uy = mapY(pos.y);
    const yaw = Number(latest.orientation || 0);

    const fov = 60;
    const wedgeRadius = 60 * scale;
    const startAngle = (yaw - fov / 2) * Math.PI / 180;
    const endAngle = (yaw + fov / 2) * Math.PI / 180;
    ctx.fillStyle = 'rgba(0, 188, 212, 0.3)';
    ctx.beginPath();
    ctx.moveTo(ux, uy);
    ctx.arc(ux, uy, wedgeRadius, startAngle, endAngle);
    ctx.closePath();
    ctx.fill();

    ctx.save();
    ctx.fillStyle = 'rgba(0, 122, 255, 0.15)';
    ctx.beginPath();
    ctx.arc(ux, uy, 12, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = 'white';
    ctx.beginPath();
    ctx.arc(ux, uy, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#007AFF';
    ctx.beginPath();
    ctx.arc(ux, uy, 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
}

function bindEvents() {
    els.startBtn.addEventListener('click', startCamera);
    els.stopBtn.addEventListener('click', stopCamera);
    if (els.quickStartBtn) {
        els.quickStartBtn.addEventListener('click', startCamera);
    }
    if (els.quickStopBtn) {
        els.quickStopBtn.addEventListener('click', stopCamera);
    }
    window.addEventListener('beforeunload', stopCamera);
}

async function init() {
    bindEvents();
    syncCameraButtons();
    const isLocalhost = ['localhost', '127.0.0.1'].includes(window.location.hostname);
    if (!window.isSecureContext && !isLocalhost) {
        setCameraStatus('Insecure context: use HTTPS for mobile camera');
    }
    await loadFloorsAndRooms();
    drawMiniMap();
}

init();
