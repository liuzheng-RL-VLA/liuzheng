# Personal site — 刘铮 Zheng Liu

A single-page academic/portfolio site for autonomous driving, reinforcement learning and VLA roles. Static HTML + CSS + a little JavaScript for the theme toggle, the 中/EN switch and the project dialogs. No build step.

## Files

```
index.html                # the whole site
assets/
  avatar.jpg              # portrait (hero avatar)
  rl.png                  # Assetto Corsa first-person project screenshot (RL card)
  mpc.jpg                 # TMC Falcon race car photo, CC BY-SA 4.0, by Tiesto1306
  result_training_curve.png  # TQC/SAC/DDPG cumulative reward (RL results strip)
  result_speed_profiles.png  # fastest-lap speed profiles (RL results strip)
  track.png               # legacy thesis figure (unused)
  speed_profiles.png      # legacy thesis figure (unused)
  lap_decomposition.png   # legacy thesis figure (unused)
  trajectory.png          # legacy thesis figure (unused)
  robustness.png          # legacy thesis figure (unused)
README.md
.nojekyll
code/                     # TQC project code (code only: no datasets, checkpoints or logs)
```

The MPC card photo is by **Tiesto1306**, licensed **CC BY-SA 4.0**, via Wikimedia Commons.
The attribution is kept in the footer; no credit badge is drawn on the image.

Sections:

- Hero: avatar, greeting, positioning, email, phone
- 个人项目: RL racing (TQC results figures and a VLA multimodal policy section in the detail dialog), hierarchical iLMPC
- 开源贡献: assetto_corsa_gym fork, reproduced baselines
- 经历: education, thesis, internship, projects
- 技术栈: RL, perception, control, engineering, languages
- 联系我: email, GitHub, Berlin

Language: Chinese by default, `EN` button in the navigation switches every text node via `data-en` attributes; the choice is stored in `localStorage`. Theme: light/dark, same mechanism.

## Edit

- Copy: edit `index.html`; keep `data-en` in sync when changing Chinese text.
- Theme: `:root` and `:root[data-theme="dark"]` at the top of the `<style>` block.
- Images: replace `assets/avatar.jpg`, `assets/rl.png` or `assets/mpc.jpg`.
- RL project link: the card and dialog point to `https://github.com/liuzheng-RL-VLA/RL-VLA-end-to-end-control`; change them if the repository gets another name. The `code/` folder is the staging copy for that repo and is not part of the site upload.
- Photo credit: update the footer and the credit badge on the MPC card if the image changes.

## Publish on GitHub Pages

1. Upload `index.html`, `assets/` and `.nojekyll` to the repository root.
2. Settings → Pages → Deploy from a branch → `main` → `/ (root)` → Save.
3. The site is served at `https://<username>.github.io/<repository>/`, or at the root if the repository is named `<username>.github.io`.
