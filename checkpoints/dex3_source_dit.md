# Model card: `dex3_source_dit` (Dex3 source policy, DiT design)

| | |
|---|---|
| File | `checkpoints/dex3_source_dit.pt` (sha256 `2eeee290…25d7`), metadata `checkpoints/dex3_source_dit.json` |
| Embodiment | Unitree G1_29DoF, fixed base, Dex3-1 hands (7 joints each), MuJoCo |
| Architecture | flow-matching diffusion transformer (DiT): 4 adaLN-zero blocks, width 256, 4 heads, 5.2 M parameters |
| Observation | 137-D Dex3 state (`checkpoints/dex3_source_v3.md` lists the layout); arm joint angles and velocities are masked out |
| Action | 26-D per step (per hand: palm position and rotation increments, 7 finger targets), predicted as chunks of 16 steps; 8 are executed, then the policy is queried again |
| Sampling | 5 Euler flow steps per chunk (5 and 10 tie on the training distribution) |
| Control rate | 50 Hz |
| Task distribution | 4 training objects (bar, plank, two rods); object position ±5 cm, yaw ±30°; mass, friction, actuator-gain and size randomisation |
| Training | behaviour cloning from the scripted Dex3 expert (1,000 episodes with DART noise), then 3 rounds of takeover DAgger (800 episodes each); round 1 selected on held-out training-distribution seeds (90.3% success); 426 k state–action pairs; about 1.9 h on one GPU (`scripts/train_source_dit.py`) |
| Data | simulation only; no Revo2 data, no real or teleoperated data |
| Stage A result | 92.7% task success over C1–C5, 80.1% over C6–C12 (`results/eval/dit_stageA_*.json`) |
| Status | frozen; Stages B and C load this exact file |
| Licence and version | MIT (repository `LICENSE`); this repository, <https://github.com/chrisantuseze/skylark_labs_takehome>, file identified by its sha256 |
