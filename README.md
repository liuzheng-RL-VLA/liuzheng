# Personal site — Zheng Liu

A static single-page personal website for job applications in autonomous driving, reinforcement learning and VLA. No build step and no JavaScript: open `index.html` in a browser, or upload the folder to any static host.

## Files

```
index.html          # the whole site (HTML + CSS inline)
assets/
  track.png         # Barcelona track map
  speed_profiles.png
  lap_decomposition.png
  trajectory.png
  robustness.png
```

## Edit

- Text: edit `index.html` directly.
- Colours and fonts: the `:root` block at the top of the `<style>` section.
- Images: replace files in `assets/` keeping the same names.

## Publish on GitHub Pages

1. Upload `index.html` and the `assets` folder to the repository root.
2. Add an empty `.nojekyll` file at the root (Add file → Create new file → `.nojekyll`).
3. Settings → Pages → Deploy from a branch → `main` → `/ (root)` → Save.

For a repository named `ryan24ever8228.github.io` the site is served at
`https://ryan24ever8228.github.io/`. For any other repository name it is served at
`https://ryan24ever8228.github.io/<repository>/`.
