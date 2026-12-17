# Standalone palletizing_v3 handoff: only the native writer helpers are kept
# (pkl2hdf5.py, images_to_video.py). Upstream's star-imports of action/create_actor/
# rand_create_cluttered_actor/... require the objaverse catalog and are not used by v3.
# collect_pallet_v3 loads pkl2hdf5 through a private synthetic package, so this init
# is intentionally minimal; import submodules directly (envs.utils.pkl2hdf5) if needed.