# Assets, NVIDIA library and Cosmos: what each can and cannot give you

Facts checked against NVIDIA docs on 2026-11-08; versions and names change, re-check before relying on them.

## Physical assets (meshes, collision, joints)
- **SimReady / Isaac Sim assets**: OpenUSD assets with physics properties. Browse with SimReady Explorer or the Isaac Sim Content Browser; the SimReady Central Library is also indexed on Hugging Face and can be referenced by URL or downloaded. Isaac Sim 6.x docs: https://docs.isaacsim.omniverse.nvidia.com/6.2.0/assets/usd_assets_overview.html , https://docs.omniverse.nvidia.com/simready/latest/simready-central.html
- **Coverage gap (reported by the project owner and consistent with a web search on 2026-11-08):** the SimReady Central Library centres on infrastructure and equipment (robot arms, grippers, racks, warehouse gear); I found no category for bolts, screws or nuts. NVIDIA's own CAD-prep guidance even recommends stripping small fasteners from assets. So for fasteners and other small hardware, go straight to procedural/parametric generation. Not verified by browsing the library itself: check the dataset (Hugging Face `nvidia/simready-assets`) if a part matters.
- Isaac Lab's Factory/IndustReal nut-and-bolt tasks use NIST Assembly Task Board parts; they might serve as a source of nut/bolt USD, but I did not confirm the files or their sizes (they are not M4-M8).
- Whether Isaac Sim/Lab is installed comes from `scripts/probe_env.sh` (on the author's machine: Isaac Sim 6.0.1 in `~/isaacsim`, Isaac Lab in `~/IsaacLab`). USD assets can also be converted for MuJoCo/Gazebo, but check scale, mass, collision meshes (MuJoCo wants convex pieces) and licence.
- **Procedural**: primitives or parametric CAD (CadQuery, `cq_warehouse` for ISO fasteners). Reproducible, no licence issue, exact size control. Used for the bolt-size variants (scaled mesh + scaled hole).
- Public CAD sites (McMaster-Carr, GrabCAD, TraceParts): licence/terms limit automated download; ask the user before using. Detailed threads are bad for physics: keep them visual, collide with primitives.

## Cosmos (world foundation models)
Cosmos produces **video/images and reasoning, not 3D assets or physics**.
- **Transfer**: turns sim output (segmentation, depth, edges) into photoreal video: use for appearance/domain randomization of the *vision* data (YOLO, visual policies). Does not change the physics.
- **Predict**: generates future video from text/image/video: synthetic scenes and world-model style data.
- **Reason**: vision-language model to annotate/critique/filter synthetic data.
- Open weights on Hugging Face/GitHub under NVIDIA's open model licence; they need a large GPU (this laptop has ~6 GB: probably remote/hosted inference). Confirm access (token, licence acceptance, GPU) with the user before starting; never assume.
- Source: https://www.nvidia.com/en-us/ai/cosmos/ , https://developer.nvidia.com/blog/scale-synthetic-data-and-physical-ai-reasoning-with-nvidia-cosmos-world-foundation-models

## Decision order for an asset the task needs
1. Already in the repo (`robosuite/models/assets`, task folders).
2. SimReady/Isaac library if a matching, physics-ready asset exists and the sim stack can load it.
3. Procedural/parametric generation.
4. Public CAD (licence check, ask first).
5. Cosmos only for visual realism of images/video, never as the source of a physical asset.
