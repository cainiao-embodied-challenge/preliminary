# Standalone palletizing_v3 handoff package.
# Upstream RoboTwin's envs/__init__.py star-imports .utils and ._GLOBAL_CONFIGS,
# which drag in the objaverse asset catalog and SAPIEN bootstrap that v3 never uses.
# v3 (envs/palletizing_v3) is self-contained, so this init is intentionally minimal.