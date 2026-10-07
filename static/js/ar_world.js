/**
 * True pixel-registered AR layer — geometry that really sits on the floor of
 * the video, not a stylized overlay.
 *
 * The older ribbon in ar_view.js views its geometry through a FIXED virtual
 * camera, so it can never line up with the real floor no matter how the
 * geometry is tuned. Here the three.js camera is rebuilt every frame from the
 * localizer's actual pose (K, R, t), which is what makes drawn floor arrows
 * land on the floor the user is really walking on.
 *
 * The backend sends world-space polygons (services/ar_service.py) because all
 * the delicate parts — H_matrix inverse, floor plane, and above all the metres
 * per world unit scale — already live in core/ar_geometry.py and are verified
 * against real video there. This module only does camera setup and drawing.
 *
 * Conventions
 *   OpenCV camera : x right, y down, z forward  (what the backend sends)
 *   three.js/GL   : x right, y up,   z backward
 * so the pose conversion flips y and z; see _setPose.
 *
 * Public API:
 *   window.ARWorld.init(container, videoEl)
 *   window.ARWorld.update({ K, imgWH, R, t, chevrons })   // null ⇒ hide
 *   window.ARWorld.setVisible(bool)
 *   window.ARWorld.dispose()
 */

(function () {
    'use strict';

    const NEAR = 0.02;
    const FAR = 500;
    const COLOR = 0x28d2ff;         // floor chevrons
    const MARKER_COLOR = 0xffc83c;  // raised turn marker - distinct, it means something else
    const FADE = 0.35;          // how much dimmer the farthest chevron is

    let _container = null, _video = null, _canvas = null;
    let _renderer = null, _scene = null, _camera = null;
    let _meshes = [];
    let _imgW = 0, _imgH = 0;
    let _visible = true;
    let _ok = false;

    window.ARWorld = { init, update, setVisible, dispose };

    function init(container, videoEl) {
        dispose();
        _container = container || document.getElementById('ar-container');
        _video = videoEl || document.getElementById('videoPlayer');
        if (!_container || !window.THREE) return false;

        _canvas = document.createElement('canvas');
        _canvas.className = 'ar-world';
        _canvas.style.cssText = 'position:absolute;left:0;top:0;pointer-events:none;';
        _container.appendChild(_canvas);

        try {
            _renderer = new THREE.WebGLRenderer({ canvas: _canvas, alpha: true, antialias: true });
            _renderer.setClearColor(0x000000, 0);
            _renderer.setPixelRatio(window.devicePixelRatio || 1);
            _scene = new THREE.Scene();
            // Real intrinsics replace this on the first update.
            _camera = new THREE.PerspectiveCamera(60, 1, NEAR, FAR);
            _ok = true;
        } catch (e) {
            console.warn('ARWorld: WebGL init failed', e);
            _ok = false;
            return false;
        }

        window.addEventListener('resize', _layout);
        _layout();
        return true;
    }

    function setVisible(v) {
        _visible = !!v;
        if (_canvas) _canvas.style.display = _visible ? '' : 'none';
    }

    function dispose() {
        window.removeEventListener('resize', _layout);
        _clearMeshes();
        try { if (_renderer) _renderer.dispose(); } catch (e) { /* ignore */ }
        if (_canvas && _canvas.parentNode) _canvas.parentNode.removeChild(_canvas);
        _renderer = _scene = _camera = _canvas = null;
        _ok = false;
    }

    /**
     * Size the canvas to the VIDEO's displayed rect, not the container's.
     *
     * The player uses object-contain, so on any aspect mismatch the video is
     * letterboxed inside its box. Covering the whole container would stretch
     * the projection across the black bars and put every arrow in the wrong
     * place — the overlay has to occupy exactly the pixels the frame does.
     */
    function _layout() {
        if (!_ok || !_container || !_canvas) return;
        const box = _container.getBoundingClientRect();
        if (!box.width || !box.height) return;

        let w = box.width, h = box.height, left = 0, top = 0;
        const vw = (_video && _video.videoWidth) || _imgW;
        const vh = (_video && _video.videoHeight) || _imgH;
        if (vw && vh) {
            const scale = Math.min(box.width / vw, box.height / vh);
            w = vw * scale;
            h = vh * scale;
            left = (box.width - w) / 2;
            top = (box.height - h) / 2;
        }
        _canvas.style.left = left + 'px';
        _canvas.style.top = top + 'px';
        _canvas.style.width = w + 'px';
        _canvas.style.height = h + 'px';
        _renderer.setSize(w, h, false);
    }

    /**
     * Projection matrix straight from the pinhole intrinsics.
     *
     * Using fx/fy/cx/cy rather than a single fov keeps a non-centred principal
     * point honest; collapsing it to fov silently assumes cx,cy are the exact
     * image centre and shifts everything when they are not.
     */
    function _setIntrinsics(K, imgW, imgH) {
        const [fx, fy, cx, cy] = K;
        const m = _camera.projectionMatrix;
        m.set(
            2 * fx / imgW, 0, 1 - 2 * cx / imgW, 0,
            0, 2 * fy / imgH, 2 * cy / imgH - 1, 0,
            0, 0, -(FAR + NEAR) / (FAR - NEAR), -2 * FAR * NEAR / (FAR - NEAR),
            0, 0, -1, 0
        );
        if (_camera.projectionMatrixInverse) {
            _camera.projectionMatrixInverse.copy(m).invert();
        }
    }

    /**
     * Camera pose from the OpenCV extrinsics (X_cam = R * X_world + t).
     *
     * Camera centre in world is -Rᵀt, and the camera-to-world basis is Rᵀ with
     * its y and z axes negated to go from OpenCV's (y down, z forward) to
     * three.js's (y up, z backward).
     */
    function _setPose(R, t) {
        // Rᵀ, i.e. rt[i][j] = R[j][i]
        const rt = [
            [R[0][0], R[1][0], R[2][0]],
            [R[0][1], R[1][1], R[2][1]],
            [R[0][2], R[1][2], R[2][2]],
        ];
        const cx = -(rt[0][0] * t[0] + rt[0][1] * t[1] + rt[0][2] * t[2]);
        const cy = -(rt[1][0] * t[0] + rt[1][1] * t[1] + rt[1][2] * t[2]);
        const cz = -(rt[2][0] * t[0] + rt[2][1] * t[1] + rt[2][2] * t[2]);

        const m = new THREE.Matrix4();
        m.set(
            rt[0][0], -rt[0][1], -rt[0][2], cx,
            rt[1][0], -rt[1][1], -rt[1][2], cy,
            rt[2][0], -rt[2][1], -rt[2][2], cz,
            0, 0, 0, 1
        );
        m.decompose(_camera.position, _camera.quaternion, _camera.scale);
    }

    function _clearMeshes() {
        _meshes.forEach((mesh) => {
            if (_scene) _scene.remove(mesh);
            try { mesh.geometry.dispose(); mesh.material.dispose(); } catch (e) { /* ignore */ }
        });
        _meshes = [];
    }

    /**
     * Build a filled polygon from world-space points.
     *
     * A triangle fan is exact for the convex floor chevrons. The raised turn
     * marker is a concave arrow, so it is triangulated through THREE.Shape
     * instead - fanning it would fill across the notches between shaft and
     * head and render a blob rather than an arrow.
     */
    function _polygonMesh(points, opacity, color, concave) {
        let geom;
        if (concave) {
            // Flatten onto the polygon's own plane, triangulate there, then
            // map back, so the shape keeps its orientation in the world.
            const o = new THREE.Vector3(...points[0]);
            const a = new THREE.Vector3(...points[1]).sub(o).normalize();
            const nrm = new THREE.Vector3(...points[2]).sub(o).cross(a).normalize();
            const b = new THREE.Vector3().crossVectors(nrm, a).normalize();
            const shape = new THREE.Shape();
            points.forEach((p, i) => {
                const v = new THREE.Vector3(...p).sub(o);
                const u = v.dot(a), w = v.dot(b);
                if (i === 0) shape.moveTo(u, w); else shape.lineTo(u, w);
            });
            shape.closePath();
            const flat = new THREE.ShapeGeometry(shape);
            const pos = flat.attributes.position;
            const verts = new Float32Array(pos.count * 3);
            for (let i = 0; i < pos.count; i++) {
                const u = pos.getX(i), w = pos.getY(i);
                verts[i * 3] = o.x + a.x * u + b.x * w;
                verts[i * 3 + 1] = o.y + a.y * u + b.y * w;
                verts[i * 3 + 2] = o.z + a.z * u + b.z * w;
            }
            geom = new THREE.BufferGeometry();
            geom.setAttribute('position', new THREE.BufferAttribute(verts, 3));
            if (flat.index) geom.setIndex(flat.index);
            flat.dispose();
        } else {
            const verts = [];
            for (let i = 1; i < points.length - 1; i++) {          // triangle fan
                verts.push(
                    points[0][0], points[0][1], points[0][2],
                    points[i][0], points[i][1], points[i][2],
                    points[i + 1][0], points[i + 1][1], points[i + 1][2]
                );
            }
            geom = new THREE.BufferGeometry();
            geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(verts), 3));
        }
        const mat = new THREE.MeshBasicMaterial({
            color: color, transparent: true, opacity: opacity,
            side: THREE.DoubleSide, depthWrite: false, depthTest: false,
        });
        return new THREE.Mesh(geom, mat);
    }

    function update(data) {
        if (!_ok || !_renderer) return;
        if (!_visible || !data || !data.chevrons || !data.chevrons.length) {
            if (_renderer) { _clearMeshes(); _renderer.clear(); }
            return;
        }

        const [w, h] = data.imgWH || [0, 0];
        if (w && h && (w !== _imgW || h !== _imgH)) {
            _imgW = w; _imgH = h;
            _layout();
        }
        if (!_imgW || !_imgH) return;

        _setIntrinsics(data.K, _imgW, _imgH);
        _setPose(data.R, data.t);

        _clearMeshes();
        const isMarker = !!data.marker;
        // A held frame is redrawn from a slightly stale pose, so it is faded in
        // proportion to its age: it reads as losing confidence and slips away,
        // instead of sitting there looking as certain as a live fix.
        const stale = Math.max(0, Math.min(1, Number(data.heldAge) || 0));
        const conf = 1 - stale * 0.75;
        const alphas = Array.isArray(data.alphas) ? data.alphas : null;
        const n = data.chevrons.length;
        data.chevrons.forEach((poly, i) => {
            // The service fades each arrow by its distance, so one dims as it
            // is walked over while the next brightens in behind it.
            const base = alphas && i < alphas.length
                ? alphas[i]
                : (isMarker ? 0.95 : 1 - (i / Math.max(1, n - 1)) * FADE);
            if (base <= 0.01) return;
            // The floor arrow is concave (notches beside the shaft), so it
            // needs real triangulation - fanning would fill those notches in.
            const mesh = _polygonMesh(poly, base * conf,
                                      isMarker ? MARKER_COLOR : COLOR, true);
            _scene.add(mesh);
            _meshes.push(mesh);
        });

        _renderer.render(_scene, _camera);
    }
})();
