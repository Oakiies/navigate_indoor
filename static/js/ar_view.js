import * as THREE from 'https://unpkg.com/three@0.160.0/build/three.module.js';

let scene, camera, renderer;
let arrowGroup;
let animationId;
let targetRotation = 0;

// Expose to global window object for use in main.js
window.AR = {
    initAR: initAR,
    updateARDirection: updateARDirection
};

function initAR() {
    console.log("🚀 Initializing AR View...");

    const container = document.getElementById('ar-container');
    if (!container) {
        console.error("❌ AR Container not found!");
        return;
    }

    // 1. Setup Scene
    scene = new THREE.Scene();

    // 2. Setup Camera
    const aspect = container.clientWidth / container.clientHeight;
    camera = new THREE.PerspectiveCamera(75, aspect, 0.1, 1000);
    camera.position.set(0, 4, 3); // Higher up, slightly behind
    camera.lookAt(0, 0, 0);       // Look at arrow center

    // 3. Setup Renderer (Transparent)
    renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.setPixelRatio(window.devicePixelRatio);
    container.appendChild(renderer.domElement);

    // 4. Create Arrow Object
    createArrow();

    // 5. Lighting
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.7);
    scene.add(ambientLight);

    const dirLight = new THREE.DirectionalLight(0xffffff, 1);
    dirLight.position.set(5, 5, 5);
    scene.add(dirLight);

    // 6. Handle Resize
    window.addEventListener('resize', onWindowResize, false);

    // 7. Start Loop
    animate();
}

function createArrow() {
    arrowGroup = new THREE.Group();

    // Materials
    const material = new THREE.MeshStandardMaterial({
        color: 0x39FF14,  // Neon Green
        roughness: 0.1,
        metalness: 0.5,
        emissive: 0x114400,
        emissiveIntensity: 0.4,
        side: THREE.DoubleSide
    });

    const edgeMaterial = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        roughness: 0.2,
        metalness: 0.5
    });

    // 1. Define Arrow Shape (2D)
    const shape = new THREE.Shape();
    const width = 1.0;
    const length = 2.0;
    const tailWidth = 0.5;
    const tailLength = 1.2;

    // Draw stylized arrow
    shape.moveTo(0, length);           // Tip
    shape.lineTo(width, 0);            // Right wing
    shape.lineTo(tailWidth, 0);        // Right inner corner
    shape.lineTo(tailWidth, -tailLength); // Right tail bottom
    shape.lineTo(-tailWidth, -tailLength); // Left tail bottom
    shape.lineTo(-tailWidth, 0);       // Left inner corner
    shape.lineTo(-width, 0);           // Left wing
    shape.lineTo(0, length);           // Back to Tip

    // 2. Extrude to 3D
    const extrudeSettings = {
        steps: 2,
        depth: 0.3,
        bevelEnabled: true,
        bevelThickness: 0.1,
        bevelSize: 0.1,
        bevelOffset: 0,
        bevelSegments: 3
    };

    const geometry = new THREE.ExtrudeGeometry(shape, extrudeSettings);

    // Center geometry
    geometry.center();

    // 3. Create Mesh
    const arrowMesh = new THREE.Mesh(geometry, material);

    // Rotate to lie flat and point forward
    // Shape tip is +Y. We want Tip to be -Z (Forward) and Up to be +Y.
    // Rotate X -90 deg: +Y -> -Z, +Z -> +Y
    arrowMesh.rotation.x = -Math.PI / 2;

    arrowGroup.add(arrowMesh);

    // 4. Add a glow plane (optional)
    const glowGeo = new THREE.PlaneGeometry(3, 4);
    const glowMat = new THREE.MeshBasicMaterial({
        color: 0x39FF14, // Neon Green Glow
        transparent: true,
        opacity: 0.15,
        side: THREE.DoubleSide
    });
    const glow = new THREE.Mesh(glowGeo, glowMat);
    glow.rotation.x = -Math.PI / 2;
    glow.position.y = -0.5;
    arrowGroup.add(glow);

    scene.add(arrowGroup);
}

function updateARDirection(relativeBearing) {
    // relativeBearing is in degrees: 0 = Forward, 90 = Right, -90 = Left
    // Three.js rotation Y: Positive is Left (Counter-Clockwise)
    // So we need to invert the sign or map carefully.

    // Convert to Rad
    // We want the arrow to point in the direction we need to go relative to where we are looking.
    // If bearing is +90 (Right), arrow should rotate -90 degrees (or +270) to point right?
    // Let's test standard mapping:
    // Arrow default points -Z (Forward in ThreeJS)
    // Rotation Y axis.

    targetRotation = -THREE.MathUtils.degToRad(relativeBearing);
}

function animate() {
    requestAnimationFrame(animate);

    if (arrowGroup) {
        // Smooth rotation using Linear Interpolation (Lerp)
        // Only rotate on Y axis — this controls left/right direction
        arrowGroup.rotation.y = THREE.MathUtils.lerp(arrowGroup.rotation.y, targetRotation, 0.15);

        // Subtle floating animation
        arrowGroup.position.y = -0.5 + Math.sin(Date.now() * 0.003) * 0.1;

        // NOTE: Do NOT set rotation.x here — it was overriding the flat orientation
        // The arrow lies flat because arrowMesh.rotation.x = -PI/2 in createArrow()
    }

    renderer.render(scene, camera);
}

function onWindowResize() {
    const container = document.getElementById('ar-container');
    if (!container || !camera || !renderer) return;

    camera.aspect = container.clientWidth / container.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(container.clientWidth, container.clientHeight);
}
