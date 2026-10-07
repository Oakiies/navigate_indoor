/**
 * Navigation instruction overlay over the video player.
 *
 * The pixel-registered floor AR is rendered by ar_world.js. This module keeps
 * only the small 2D instruction cue; the older fixed-camera ribbon remains
 * disabled because it can cover the real floor with a misleading path.
 *
 * A small HTML instruction card (styled in index_tailwind.html) carries the
 * current direction; the canvas is reserved for arrived / overshoot states.
 *
 * Public API:
 *   window.AR.initAR()
 *   window.AR.updateARDirection(deg)
 *   window.AR.updateNav({ bearing, state, path })
 *   window.AR.setMode('hud'|'ribbon')
 */

(function () {
    'use strict';

    let _container = null;
    let _bearing = 0, _targetBearing = 0;
    let _instruction = '';
    // The fixed-camera ribbon is intentionally disabled. Floor geometry comes
    // from ARWorld, which uses the per-frame camera pose and is registered to the
    // real floor.
    let _mode = 'hud';
    let _active = false, _rafId = null, _hasFix = false;
    let _navState = 'navigating';

    const FONT = 'Inter,"Noto Sans Thai",system-ui,sans-serif';

    const FGRID = [0, 14, 28, 42, 56, 70, 84, 98, 112, 126, 140, 154, 168, 182, 196];
    let _latGrid = null, _latTarget = null, _haveTarget = false;

    // Turn / curve state. The ribbon stays straight until the turn is close,
    // then eases into the curve (_curveW: 0 = straight .. 1 = full).
    let _curveW = 0, _turnSignaled = false, _turnDir = 0, _turnHexNum = 0x10b981;
    let _nextTurn = null;                    // {dir,dist} real distance to next corner (px)
    let _lastTurnDir = 0, _turnHoldUntil = 0; // hold the turn through/just past the corner
    const TURN_FAR = 70, TURN_NEAR = 22;    // REAL px distance window for easing the curve
    const TURN_HOLD_MS = 800;                // small bridge; backend keeps the turn sticky
    const LAT_CAP  = 42;                     // clamp lateral so the ribbon curve stays on-screen

    // U-turn: where the user should go is BEHIND them (heading vs path direction).
    // Uses relative_bearing (coarse ±180°, robust to moderate yaw noise) with
    // hysteresis so it doesn't flicker at the boundary.
    let _relAbs = 0, _relSign = 1, _uturn = false;
    // Fire "turn around" as soon as the destination is clearly behind the user.
    // 118°/90° (was 140/110) catches the real wrong-way stretches (relative_bearing
    // reaches 120-180° there, verified 98% correct) without tripping on the 80-95°
    // "following the corridor bend" case where the user is still making progress.
    const UTURN_ON = 118, UTURN_OFF = 90;

    let _hud = null, _hctx = null;
    let _instructionCard = null, _instructionThai = null, _instructionEnglish = null;

    let _gl = null, _renderer = null, _scene = null, _camera = null;
    let _ribbonGeom = null, _ribbonMat = null, _ribbonPos = null, _ribbon = null;
    let _chevrons = [];
    let _three = false;

    const U        = 0.02;   // world units per floor-plan pixel
    const RIBBON_W = 0.85;   // ribbon width (world units)
    const EYE_Y    = 1.55;   // camera height
    const N_CHEV   = 3;

    window.AR = { initAR, updateARDirection, updateNav, setMode };

    function initAR() {
        _container = document.getElementById('ar-container');
        if (!_container) return;

        _container.querySelectorAll('canvas.nav-hud, canvas.nav-3d').forEach((c) => c.remove());
        if (_rafId) cancelAnimationFrame(_rafId);
        _disposeThree();

        _gl = document.createElement('canvas');
        _gl.className = 'nav-3d';
        _gl.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;';
        _container.appendChild(_gl);

        _hud = document.createElement('canvas');
        _hud.className = 'nav-hud';
        _hud.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;';
        _container.appendChild(_hud);

        _instructionCard = document.getElementById('ar-instruction-card');
        _instructionThai = document.getElementById('ar-instruction-thai');
        _instructionEnglish = document.getElementById('ar-instruction-english');
        _hideInstructionCard();

        _bearing = _targetBearing = 0;
        _instruction = '';
        _mode = 'hud';
        _active = true;
        _hasFix = false;
        _navState = 'navigating';
        _latGrid = _latTarget = null;
        _haveTarget = false;
        _curveW = 0;
        _turnSignaled = false;
        _nextTurn = null;
        _lastTurnDir = 0;
        _turnHoldUntil = 0;
        _relAbs = 0;
        _uturn = false;

        _three = !!window.THREE;
        if (_three) { try { _initThree(); } catch (e) { console.warn('AR three.js init failed', e); _three = false; } }
        if (_gl) _gl.style.display = 'none';

        _resize();
        window.addEventListener('resize', _resize);
        _loop();
    }

    function updateARDirection(bearing) {
        _targetBearing = Number(bearing) || 0;
        _hasFix = true;
        const abs = Math.abs(_targetBearing);
        if (abs < 15)                _instruction = 'Go Straight';
        else if (_targetBearing > 0) _instruction = 'Turn Right';
        else                         _instruction = 'Turn Left';
    }

    function updateNav(opts) {
        if (typeof opts === 'number') { updateARDirection(opts); return; }
        if (!opts) return;
        if (opts.bearing !== undefined && opts.bearing !== null) updateARDirection(opts.bearing);
        if (opts.state === 'navigating' || opts.state === 'arrived' || opts.state === 'overshoot') {
            _navState = opts.state;
        }
        if (Array.isArray(opts.path)) _setLatTarget(opts.path);
        if (opts.nextTurn !== undefined) _nextTurn = opts.nextTurn || null;
        if (opts.relBearing !== undefined && opts.relBearing !== null) {
            const r = Number(opts.relBearing) || 0;
            _relSign = r >= 0 ? 1 : -1;
            _relAbs += (Math.abs(r) - _relAbs) * 0.32;  // smooth (responsive, ~3-frame)
        }
    }

    function setMode(mode) {
        // Keep this API for older callers, but never show the old fixed-camera
        // ribbon. The real floor AR is managed independently by ARWorld.
        _mode = 'hud';
        if (_gl) _gl.style.display = 'none';
    }

    /* ── lateral target (resample onto FGRID) ────────────────────────────── */
    function _setLatTarget(path) {
        const fs = [], ls = [];
        let maxF = -Infinity;
        for (const [f, l] of path) {
            if (f < maxF - 4) break;
            maxF = Math.max(maxF, f);
            fs.push(f); ls.push(l);
        }
        if (fs.length === 0) { _haveTarget = false; return; }

        const interp = (fq) => {
            if (fq <= fs[0]) return ls[0];
            for (let i = 1; i < fs.length; i++) {
                if (fq <= fs[i]) {
                    const span = fs[i] - fs[i - 1] || 1;
                    return ls[i - 1] + (ls[i] - ls[i - 1]) * (fq - fs[i - 1]) / span;
                }
            }
            return ls[ls.length - 1];
        };

        _latTarget = FGRID.map(interp);
        if (!_latGrid) _latGrid = _latTarget.slice();
        _haveTarget = true;
    }

    /* ── three.js setup ──────────────────────────────────────────────────── */
    function _initThree() {
        _renderer = new THREE.WebGLRenderer({ canvas: _gl, alpha: true, antialias: true });
        _renderer.setClearColor(0x000000, 0);

        _scene = new THREE.Scene();
        _camera = new THREE.PerspectiveCamera(58, 1, 0.05, 200);
        _camera.position.set(0, EYE_Y, -1.1);
        _camera.lookAt(0, 0, 5.0);

        const N = FGRID.length;
        _ribbonPos = new Float32Array(N * 2 * 3);
        const idx = [];
        for (let i = 0; i < N - 1; i++) {
            const a = i * 2;
            idx.push(a, a + 1, a + 3, a, a + 3, a + 2);
        }
        _ribbonGeom = new THREE.BufferGeometry();
        _ribbonGeom.setAttribute('position', new THREE.BufferAttribute(_ribbonPos, 3));
        _ribbonGeom.setIndex(idx);
        _ribbonMat = new THREE.MeshBasicMaterial({
            color: 0x10b981, transparent: true, opacity: 0.5,
            side: THREE.DoubleSide, depthWrite: false,
        });
        _ribbon = new THREE.Mesh(_ribbonGeom, _ribbonMat);
        _scene.add(_ribbon);

        const chevGeom = _chevronGeometry();
        _chevrons = [];
        for (let k = 0; k < N_CHEV; k++) {
            const m = new THREE.Mesh(chevGeom, new THREE.MeshBasicMaterial({
                color: 0xffffff, transparent: true, opacity: 0.9,
                side: THREE.DoubleSide, depthWrite: false,
            }));
            m.rotation.order = 'YXZ';      // heading (Y) then lay flat (X)
            m.rotation.x = Math.PI / 2;    // +X/2 so the tip points +Z (forward, away)
            _scene.add(m);
            _chevrons.push(m);
        }
    }

    function _chevronGeometry() {
        const s = 0.34, t = 0.12;
        const shape = new THREE.Shape();
        shape.moveTo(-s, -s);
        shape.lineTo(0, -s + t);
        shape.lineTo(s, -s);
        shape.lineTo(s, -s + t * 1.4);
        shape.lineTo(0, -s + t * 2.4);
        shape.lineTo(-s, -s + t * 1.4);
        shape.closePath();
        return new THREE.ShapeGeometry(shape);
    }

    function _disposeThree() {
        try {
            if (_ribbonGeom) _ribbonGeom.dispose();
            if (_ribbonMat) _ribbonMat.dispose();
            _chevrons.forEach((m) => { m.geometry.dispose(); m.material.dispose(); });
            if (_renderer) _renderer.dispose();
        } catch (e) { /* ignore */ }
        _renderer = _scene = _camera = _ribbon = _ribbonGeom = _ribbonMat = null;
        _chevrons = [];
    }

    /* ── resize ──────────────────────────────────────────────────────────── */
    function _resize() {
        if (!_container) return;
        const r = _container.getBoundingClientRect();
        if (!r.width || !r.height) return;
        const dpr = window.devicePixelRatio || 1;

        _hud.width = r.width * dpr;
        _hud.height = r.height * dpr;
        _hctx = _hud.getContext('2d');

        if (_three && _renderer) {
            _renderer.setPixelRatio(dpr);
            _renderer.setSize(r.width, r.height, false);
            _camera.aspect = r.width / r.height;
            _camera.updateProjectionMatrix();
        }
    }

    /* ── main loop ───────────────────────────────────────────────────────── */
    function _loop() {
        _rafId = requestAnimationFrame(_loop);
        if (!_active) return;

        const delta = ((_targetBearing - _bearing + 540) % 360) - 180;
        _bearing += delta * 0.12;
        if (_haveTarget && _latGrid && _latTarget) {
            for (let i = 0; i < _latGrid.length; i++) _latGrid[i] += (_latTarget[i] - _latGrid[i]) * 0.16;
        }

        // U-turn hysteresis: is where the user should go BEHIND their heading?
        if (_uturn && _relAbs < UTURN_OFF) _uturn = false;
        else if (!_uturn && _relAbs > UTURN_ON) _uturn = true;

        const ribbonMode = false;
        // Update the turn state every frame (used by BOTH the faint ribbon and the
        // primary symbolic cue), so the always-correct card works in either mode.
        if (_latGrid) _updateTurn();

        // Show "turn around" for a mid-route wrong facing, OR a backend overshoot
        // that the heading confirms (so motion-noise near the dest can't false-fire).
        const passed = _navState === 'overshoot' && _relAbs > UTURN_OFF;
        const wrongWay = _navState === 'navigating' && _uturn;
        const showUturn = _hasFix && (passed || wrongWay);

        if (ribbonMode && _navState !== 'arrived' && !showUturn && _latGrid) {
            _renderRibbon();
        } else if (_renderer) {
            _renderer.clear();
        }

        _clearHud();
        _hideInstructionCard();
        // The PRIMARY guidance is the symbolic cue (turn card / straight arrow),
        // driven by the reliable next_turn — it is always direction-correct. The
        // floor ribbon is only a faint decoration behind it.
        if (_navState === 'arrived')  _drawArrived();
        else if (passed)              _drawUturn('เลยจุดหมายแล้ว • หันกลับ', 'You passed it — turn around');
        else if (wrongWay)            _drawUturn('หันกลับ', 'Turn around — destination is behind you');
        else if (_hasFix)             _drawPrimaryGuidance();
        else if (_instruction)        _drawHud();
    }

    /* ── turn detection + curve easing ───────────────────────────────────── */
    function _updateTurn() {
        if (!_latGrid) return;
        // Time the turn by the REAL distance to the next corner (backend
        // next_turn), not the skewed local-frame lateral profile — so the
        // curve appears when the user actually reaches the corner in the video.
        let depth = Infinity, dir = 0;
        if (_nextTurn && typeof _nextTurn.dist === 'number') {
            depth = _nextTurn.dist;
            dir = _nextTurn.dir;
        } else {
            // Fallback (e.g. backend hasn't sent next_turn): detect the turn from
            // the local lateral profile so guidance is never completely silent.
            const lat0 = _latGrid[0];
            for (let i = 1; i < FGRID.length; i++) {
                if (Math.abs(_latGrid[i] - lat0) > 16) {
                    depth = FGRID[i];
                    dir = (_latGrid[i] - lat0) > 0 ? 1 : -1;
                    break;
                }
            }
        }
        let targetW = depth === Infinity
            ? 0 : Math.max(0, Math.min(1, (TURN_FAR - depth) / (TURN_FAR - TURN_NEAR)));

        // Hold the turn signal through the corner: the moment the user reaches
        // the vertex, next_turn jumps to the *next* corner (far) and the signal
        // would vanish while they're still turning. Keep showing the last turn
        // for a short window unless a new near turn takes over.
        const now = performance.now();
        if (targetW > 0.35 && dir !== 0) {
            _lastTurnDir = dir;
            _turnHoldUntil = now + TURN_HOLD_MS;
        } else if (now < _turnHoldUntil && _lastTurnDir !== 0) {
            dir = _lastTurnDir;
            targetW = Math.max(targetW, 0.7);
            depth = Math.min(depth, 20);      // keep the "turning now" colour
        }

        _curveW += (targetW - _curveW) * 0.12;
        _turnDir = dir;
        _turnSignaled = _curveW > 0.35 && dir !== 0;
        _turnHexNum = !_turnSignaled ? 0x10b981 : (depth < 25 ? 0xef4444 : 0xf59e0b);
    }

    /* ── 3D ribbon render ────────────────────────────────────────────────── */
    function _centerline() {
        // x is NEGATED: the camera looks toward +z, so world +x maps to screen
        // LEFT — negating keeps the user's right on the right. Lateral deviation
        // is scaled by _curveW so the lane reads straight until the turn nears,
        // and clamped so it can't fling off to the side.
        const cl = [];
        const lat0 = _latGrid[0];
        for (let i = 0; i < FGRID.length; i++) {
            let lat = lat0 + (_latGrid[i] - lat0) * _curveW;
            lat = Math.max(-LAT_CAP, Math.min(LAT_CAP, lat));
            cl.push(new THREE.Vector3(-lat * U, 0.02, FGRID[i] * U));
        }
        return cl;
    }

    function _sample(cl, f) {
        const N = cl.length;
        const i0 = Math.max(0, Math.min(N - 2, Math.floor(f)));
        const fr = Math.max(0, Math.min(1, f - i0));
        const a = cl[i0], b = cl[i0 + 1];
        return {
            x: a.x + (b.x - a.x) * fr,
            z: a.z + (b.z - a.z) * fr,
            ang: Math.atan2(b.x - a.x, b.z - a.z),
        };
    }

    function _renderRibbon() {
        const cl = _centerline();
        const N = cl.length;

        for (let i = 0; i < N; i++) {
            const a = cl[Math.max(i - 1, 0)];
            const b = cl[Math.min(i + 1, N - 1)];
            let tx = b.x - a.x, tz = b.z - a.z;
            const tl = Math.hypot(tx, tz) || 1; tx /= tl; tz /= tl;
            const px = tz, pz = -tx;
            const hw = RIBBON_W / 2;
            const o = i * 6;
            _ribbonPos[o]     = cl[i].x - px * hw;
            _ribbonPos[o + 1] = 0.02;
            _ribbonPos[o + 2] = cl[i].z - pz * hw;
            _ribbonPos[o + 3] = cl[i].x + px * hw;
            _ribbonPos[o + 4] = 0.02;
            _ribbonPos[o + 5] = cl[i].z + pz * hw;
        }
        _ribbonGeom.attributes.position.needsUpdate = true;
        _ribbonGeom.computeBoundingSphere();

        _ribbonMat.color.setHex(_turnHexNum);
        // Ribbon is now a FAINT floor decoration — the primary cue is the symbolic
        // card. Kept subtle so its (unregistered) placement can't mislead.
        _ribbonMat.opacity = 0.16 + 0.16 * _curveW;

        const phase = (performance.now() / 1500) % 1;
        for (let k = 0; k < _chevrons.length; k++) {
            const frac = (k / _chevrons.length + phase) % 1;   // 0 near → 1 far
            const s = _sample(cl, frac * (N - 1) * 0.8);       // stay off the far off-screen tip
            const m = _chevrons[k];
            m.position.set(s.x, 0.04, s.z);
            m.rotation.y = s.ang;          // face along the path (order 'YXZ', x = +90°)
            m.material.opacity = 0.08 + 0.30 * (1 - frac); // faint decoration
        }

        _renderer.render(_scene, _camera);
    }

    /* ── 2D overlay helpers ──────────────────────────────────────────────── */
    function _clearHud() {
        if (!_hctx) return;
        const dpr = window.devicePixelRatio || 1;
        _hctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        _hctx.clearRect(0, 0, _hud.width / dpr, _hud.height / dpr);
    }

    function _dims() {
        const dpr = window.devicePixelRatio || 1;
        return { W: _hud.width / dpr, H: _hud.height / dpr, ctx: _hctx };
    }

    // PRIMARY guidance — the Tailwind instruction card. The floor AR is
    // rendered separately by ARWorld.
    function _drawPrimaryGuidance() {
        if (_turnSignaled && _turnDir !== 0) {
            const thai = _turnDir > 0
                ? '\u0e40\u0e25\u0e35\u0e49\u0e22\u0e27\u0e02\u0e27\u0e32'
                : '\u0e40\u0e25\u0e35\u0e49\u0e22\u0e27\u0e0b\u0e49\u0e32\u0e22';
            const english = _turnDir > 0 ? 'TURN RIGHT' : 'TURN LEFT';
            _showInstructionCard(thai, english);
        } else {
            _showInstructionCard('\u0e15\u0e23\u0e07\u0e44\u0e1b', 'GO STRAIGHT');
        }
    }

    function _showInstructionCard(thai, english) {
        if (!_instructionCard) return;
        if (_instructionThai) _instructionThai.textContent = thai;
        if (_instructionEnglish) _instructionEnglish.textContent = english;
        _instructionCard.classList.remove('hidden');
    }

    function _hideInstructionCard() {
        if (_instructionCard) _instructionCard.classList.add('hidden');
    }

    function _banner(ctx, W, H, accent, text) {
        const padX = 16;
        const fs = Math.max(Math.min(W * 0.04, 20), 13);
        ctx.font = `bold ${fs}px ${FONT}`;
        const tw = ctx.measureText(text).width;
        const boxW = tw + padX * 2 + 24, boxH = fs + 18;
        const bx = (W - boxW) / 2, by = H * 0.06;
        ctx.fillStyle = 'rgba(8,8,18,0.66)';
        _roundRect(ctx, bx, by, boxW, boxH, boxH / 2); ctx.fill();
        ctx.fillStyle = accent;
        ctx.beginPath(); ctx.arc(bx + 18, by + boxH / 2, fs * 0.3, 0, Math.PI * 2); ctx.fill();
        ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
        ctx.fillStyle = 'rgba(255,255,255,0.96)';
        ctx.fillText(text, bx + 34, by + boxH / 2);
    }

    function _drawArrived() {
        const { W, H, ctx } = _dims();
        const cx = W / 2, cy = H * 0.42;
        const R = Math.min(W, H) * 0.11 * (1 + 0.06 * Math.sin(performance.now() / 280));
        ctx.beginPath(); ctx.arc(cx, cy, R * 1.7, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(16,185,129,0.18)'; ctx.fill();
        ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2);
        ctx.fillStyle = '#10b981'; ctx.shadowColor = 'rgba(16,185,129,0.6)'; ctx.shadowBlur = 24; ctx.fill();
        ctx.shadowBlur = 0;
        ctx.strokeStyle = '#fff'; ctx.lineWidth = Math.max(3, R * 0.16);
        ctx.lineCap = 'round'; ctx.lineJoin = 'round';
        ctx.beginPath();
        ctx.moveTo(cx - R * 0.42, cy + R * 0.02);
        ctx.lineTo(cx - R * 0.08, cy + R * 0.38);
        ctx.lineTo(cx + R * 0.46, cy - R * 0.34);
        ctx.stroke();
        _centerLabel(ctx, W, H, 'ถึงปลายทางแล้ว', 'You have arrived', '#10b981');
    }

    function _drawUturn(thai, eng) {
        const { W, H, ctx } = _dims();
        const cx = W / 2, cy = H * 0.42;
        const R = Math.min(W, H) * 0.12;
        const bob = Math.sin(performance.now() / 260) * R * 0.12;
        // U-turn head points to the side the destination lies (sign of rel bearing)
        const dir = _relSign >= 0 ? 1 : -1;
        ctx.beginPath(); ctx.arc(cx, cy, R * 1.7, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(245,158,11,0.16)'; ctx.fill();
        ctx.save(); ctx.translate(0, bob);
        ctx.strokeStyle = '#f59e0b'; ctx.lineWidth = Math.max(5, R * 0.24); ctx.lineCap = 'round';
        ctx.shadowColor = 'rgba(245,158,11,0.55)'; ctx.shadowBlur = 18;
        // half loop (U shape)
        ctx.beginPath(); ctx.arc(cx, cy, R * 0.8, Math.PI, 0, false); ctx.stroke();
        ctx.shadowBlur = 0;
        // arrowhead pointing down on the `dir` leg
        const hx = cx + dir * R * 0.8, hy = cy, hs = R * 0.42;
        ctx.fillStyle = '#f59e0b';
        ctx.beginPath();
        ctx.moveTo(hx, hy + hs); ctx.lineTo(hx - hs * 0.7, hy - hs * 0.1); ctx.lineTo(hx + hs * 0.7, hy - hs * 0.1);
        ctx.closePath(); ctx.fill();
        ctx.restore();
        _centerLabel(ctx, W, H, thai, eng, '#f59e0b');
    }

    function _centerLabel(ctx, W, H, thai, eng, accent) {
        const y = H * 0.66;
        const fs1 = Math.max(Math.min(W * 0.05, 24), 15), fs2 = Math.max(fs1 * 0.62, 11);
        ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.shadowColor = 'rgba(0,0,0,0.85)'; ctx.shadowBlur = 8;
        ctx.fillStyle = accent; ctx.font = `bold ${fs1}px ${FONT}`; ctx.fillText(thai, W / 2, y);
        ctx.fillStyle = 'rgba(255,255,255,0.82)'; ctx.font = `${fs2}px ${FONT}`;
        ctx.fillText(eng, W / 2, y + fs1 * 0.95);
        ctx.shadowBlur = 0;
    }

    function _roundRect(ctx, x, y, w, h, r) {
        ctx.beginPath();
        ctx.moveTo(x + r, y);
        ctx.arcTo(x + w, y, x + w, y + h, r);
        ctx.arcTo(x + w, y + h, x, y + h, r);
        ctx.arcTo(x, y + h, x, y, r);
        ctx.arcTo(x, y, x + w, y, r);
        ctx.closePath();
    }

    function _drawHud() {
        const { W, H, ctx } = _dims();
        const BAR_H = Math.max(Math.min(H * 0.30, 76), 52);
        const BAR_Y = H - BAR_H, FADE_H = BAR_H * 0.6, CX = W / 2;
        const grad = ctx.createLinearGradient(0, BAR_Y - FADE_H, 0, H);
        grad.addColorStop(0, 'rgba(0,0,0,0)');
        grad.addColorStop(0.5, 'rgba(8,8,18,0.76)');
        grad.addColorStop(1, 'rgba(8,8,18,0.92)');
        ctx.fillStyle = grad; ctx.fillRect(0, BAR_Y - FADE_H, W, BAR_H + FADE_H);
        const ARROW_R = Math.min(BAR_H * 0.28, 18), ARROW_CY = BAR_Y + BAR_H * 0.38;
        const abs = Math.abs(_bearing);
        const col = abs < 15 ? '#10b981' : abs < 50 ? '#f59e0b' : '#ef4444';
        ctx.save(); ctx.translate(CX, ARROW_CY); ctx.rotate(_bearing * Math.PI / 180);
        ctx.beginPath(); _arrow(ctx, ARROW_R); ctx.fillStyle = col; ctx.fill();
        ctx.strokeStyle = 'rgba(255,255,255,0.88)'; ctx.lineWidth = Math.max(1, ARROW_R * 0.1);
        ctx.lineJoin = 'round'; ctx.stroke(); ctx.restore();
        const FS = Math.max(Math.min(BAR_H * 0.22, 14), 10);
        ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.shadowColor = 'rgba(0,0,0,0.8)'; ctx.shadowBlur = 6;
        ctx.fillStyle = 'rgba(255,255,255,0.96)'; ctx.font = `bold ${FS}px ${FONT}`;
        ctx.fillText(_instruction, CX, BAR_Y + BAR_H * 0.72);
        ctx.shadowBlur = 0;
    }

    function _arrow(ctx, r) {
        const hw = r * 0.62, sw = r * 0.27, hy = r * 0.22, by = r * 0.88;
        ctx.moveTo(0, -r); ctx.lineTo(hw, hy); ctx.lineTo(sw, hy * 0.6); ctx.lineTo(sw, by);
        ctx.lineTo(-sw, by); ctx.lineTo(-sw, hy * 0.6); ctx.lineTo(-hw, hy); ctx.closePath();
    }

}());
