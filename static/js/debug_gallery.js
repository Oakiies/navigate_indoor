
// Override updateDebugFrame for Dashboard Mode
async function updateDebugFrame(frameIdx) {
    if (!debugData || !debugData.frames || frameIdx >= debugData.frames.length) {
        return;
    }

    // Ensure we have the full data for this frame
    let frame = debugData.frames[frameIdx];
    try {
        // Optimization: check if detailed fields exist before fetching
        if (!frame.query_keypoints) {
            const res = await fetch(`/api/debug/frames/${frameIdx}`);
            if (res.ok) {
                frame = await res.json();
                debugData.frames[frameIdx] = frame; // Update cache
            }
        }
    } catch (e) {
        console.error("Failed to fetch frame details", e);
    }

    currentDebugFrame = frameIdx;

    // Update Header Controls
    const frameInput = document.getElementById('frameInput');
    const totalFrames = document.getElementById('totalFrames');

    if (frameInput) frameInput.value = frameIdx + 1;
    if (totalFrames) totalFrames.textContent = debugData.frames.length;

    // Update query frame image
    const queryFrameImg = document.getElementById('debugFrameImage');
    if (queryFrameImg) {
        const filename = frame.frame_path || `query_${frameIdx.toString().padStart(4, '0')}.jpg`;
        queryFrameImg.src = `/api/query-frame/${filename}`;
    }

    // Update Stats Row
    const pos = frame.localization ? [frame.localization.x, frame.localization.y] : (frame.position || [0, 0]);

    // Helper to safely set text
    const setText = (id, text) => {
        const el = document.getElementById(id);
        if (el) el.textContent = text;
    };

    setText('debugPosition', `(${pos[0].toFixed(1)}, ${pos[1].toFixed(1)})`);
    setText('debugMatchCount', frame.good_matches_count || frame.num_matches || 0);
    setText('debugInlierCount', frame.inliers_count || frame.num_inliers || 0);
    setText('debugMethod', frame.localization ? frame.localization.method : (frame.method || '-'));
    setText('debugTime', frame.localize_time ? `${(frame.localize_time * 1000).toFixed(0)}ms` : '-');

    // Update Orientation
    const orientation = frame.orientation !== undefined ? frame.orientation.toFixed(1) + '°' : '-';
    setText('debugOrientation', orientation);

    // Update Grid (Footer)
    const gridContainer = document.getElementById('debugGrid');

    if (gridContainer) {
        gridContainer.innerHTML = '';

        if (frame.retrieved_keyframes && frame.retrieved_keyframes.length > 0) {
            frame.retrieved_keyframes.forEach((kf, idx) => {
                const item = document.createElement('div');
                item.className = 'w-full aspect-[4/3] bg-[#161b22] rounded-xl border border-gray-800 overflow-hidden relative group cursor-pointer hover:border-blue-500 transition-all flex flex-col shadow-lg';

                const isMatch = frame.matched_keyframe && kf.keyframe_id === frame.matched_keyframe;
                if (isMatch) {
                    item.classList.add('border-green-500', 'ring-1', 'ring-green-500');
                }

                // Image Container
                const imgContainer = document.createElement('div');
                imgContainer.className = 'flex-1 w-full overflow-hidden bg-black relative';

                const img = document.createElement('img');
                img.src = `/api/keyframe/${kf.keyframe_id}`;
                img.className = 'w-full h-full object-cover opacity-80 group-hover:opacity-100 transition-opacity';
                imgContainer.appendChild(img);

                // Match Badge
                if (isMatch) {
                    const badge = document.createElement('div');
                    badge.className = 'absolute top-2 right-2 bg-green-500 text-black text-[10px] font-bold px-1.5 py-0.5 rounded shadow-lg';
                    badge.textContent = 'WINNER';
                    imgContainer.appendChild(badge);
                }

                // Info Section
                const info = document.createElement('div');
                info.className = 'h-10 px-3 flex justify-between items-center bg-[#161b22] border-t border-gray-800 shrink-0';
                info.innerHTML = `
                    <div class="flex flex-col justify-center">
                        <span class="text-[10px] text-gray-400 font-bold uppercase tracking-wider leading-tight">#${kf.keyframe_id}</span>
                        <span class="text-[9px] text-gray-600 leading-tight">Score</span>
                    </div>
                    <span class="text-xs font-mono font-bold text-white">${kf.score.toFixed(3)}</span>
                `;

                // Interaction: Click to visualize
                item.onclick = () => showMatchVisualization(frameIdx, kf.keyframe_id);

                item.appendChild(imgContainer);
                item.appendChild(info);
                gridContainer.appendChild(item);
            });
        } else {
            gridContainer.innerHTML = '<p class="text-gray-500 col-span-5 text-center py-4 text-sm">No matches found</p>';
        }
    }

    // Draw Map
    if (typeof drawDebugMap === 'function') {
        drawDebugMap(frame);
    }
}

// Match Visualization
// Match Visualization (Updated for Full Screen & Headers)
async function showMatchVisualization(frameIdx, keyframeId) {
    const frame = debugData.frames[frameIdx];
    if (!frame) return;

    // UI Elements
    const overlay = document.getElementById('matchVizOverlay');
    const img = document.getElementById('matchVizImage');
    const loading = document.getElementById('vizLoading');
    const matchVizId = document.getElementById('matchVizId');
    const vizMatchCount = document.getElementById('vizMatchCount');
    const vizInliers = document.getElementById('vizInliers');
    const vizInlierRatio = document.getElementById('vizInlierRatio');

    // Reset UI
    if (overlay) overlay.classList.remove('hidden');
    if (loading) loading.classList.remove('hidden');
    if (img) {
        img.src = '';
        img.classList.add('opacity-0');
    }

    // Set Initial Text
    if (matchVizId) matchVizId.textContent = keyframeId;
    if (vizMatchCount) vizMatchCount.textContent = '-';
    if (vizInliers) vizInliers.textContent = '-';
    if (vizInlierRatio) vizInlierRatio.textContent = '-';

    try {
        // Fetch Image & Headers
        const response = await fetch(`/api/debug/match-viz/${frameIdx}/${keyframeId}`);
        if (!response.ok) throw new Error('Network response was not ok');

        // Read Headers
        const numInliers = response.headers.get('X-Num-Inliers');
        const numMatches = response.headers.get('X-Num-Matches');

        // Update Stats
        if (numInliers && numMatches) {
            if (vizInliers) vizInliers.textContent = numInliers;
            if (vizMatchCount) vizMatchCount.textContent = numMatches;

            const nIn = parseInt(numInliers);
            const nMatch = parseInt(numMatches);
            if (nMatch > 0 && vizInlierRatio) {
                const ratio = (nIn / nMatch * 100).toFixed(1);
                vizInlierRatio.textContent = `${ratio}%`;
            }
        }

        // Display Image
        const blob = await response.blob();
        const objectURL = URL.createObjectURL(blob);

        if (img) {
            img.onload = () => {
                if (loading) loading.classList.add('hidden');
                img.classList.remove('opacity-0');
            };
            img.src = objectURL;
        }

    } catch (error) {
        console.error("Match Viz Error:", error);
        if (loading) loading.classList.add('hidden');
        // Maybe show error message in UI
    }
}
