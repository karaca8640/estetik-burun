Offline asset builders taken from the open-source Humanoid-Face-3D project (scripts/), used once to
create data/mediapipe_embedding_open.npz, data/region_masks_open.npz and data/uv_layout_open.npz from
FLAME 2023 Open (CC-BY-4.0) + the MediaPipe canonical face mesh (Apache-2.0).
They run inside that project's tree (they import its src/ package). Only change: a NumPy-2 fix of a 2D
cross product in build_clean_uv.py.
