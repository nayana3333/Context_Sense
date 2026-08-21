# Deploying a live demo

A working link matters more than the code itself when a recruiter is skimming
your resume for 5 seconds. This guide gets ContextSense live, for free, using
Hugging Face Spaces — chosen over Render/Railway because:

- It supports the existing `Dockerfile` as-is (Docker SDK Spaces run your
  container directly).
- Its free CPU tier gives 16 GB RAM, comfortably above the ~2 GB this app
  needs to hold BERT + PyTorch in memory (Render/Railway free tiers cap at
  512 MB, which is not enough).
- It has native Git LFS support, so the 418 MB `model.safetensors` file
  transfers cleanly — no separate artifact storage needed.

## 1. Create the Space

1. Go to huggingface.co → New Space.
2. Pick a name (e.g. `contextsense`), select **Docker** as the SDK, and
   choose **CPU basic · Free**.
3. Set visibility to Public (a private demo is invisible to recruiters).
4. Hugging Face creates an empty repo with a starter `README.md` containing
   a YAML metadata block — you need that block, so don't delete it.

## 2. Merge the metadata block into this project's README

Open the Space's `README.md` and copy the top frontmatter block it generated
(it looks like the block below). Prepend it to this repository's `README.md`
before pushing — GitHub ignores the extra YAML block visually only if it's
literally the very first thing in the file with no blank line before it;
it will show as a small metadata table there, which is expected and normal
for Spaces-linked repos.

```yaml
---
title: ContextSense
emoji: 🧠
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 5000
pinned: false
---
```

`app_port: 5000` matches the Dockerfile's default (`PORT` env var now
defaults to 5000 and is respected by both `CMD` and `HEALTHCHECK`).

## 3. Push this repo to the Space

Hugging Face Spaces are git remotes. From your local clone:

```bash
git remote add space https://huggingface.co/spaces/<your-username>/contextsense
git lfs install
git push space main
```

You'll be prompted for Hugging Face credentials — use a Hugging Face access
token (Settings → Access Tokens) as the password, not your account password.

## 4. Wait for the build

The Space UI shows build logs. First build takes several minutes (installing
CPU-only PyTorch + transformers, same as the existing Dockerfile). Once it
says "Running", your demo is live at:

```
https://huggingface.co/spaces/<your-username>/contextsense
```

## 5. Put the link everywhere

- Pin it at the top of the GitHub README (`**Live demo:** <url>`).
- Put it directly in your resume next to the project title — not just a
  GitHub link. A clickable, working product is what gets a tier-3-college
  resume a second look.
- Mention it in your LinkedIn post announcing the project.

## Notes and limits

- Free Spaces sleep after a period of inactivity and cold-start on the next
  visit (~30–60s to reload BERT). Mention this if you demo it live in an
  interview — say it upfront rather than let it look broken.
- `OPENROUTER_API_KEY` is optional; leave it unset on the public Space unless
  you're comfortable with visitors triggering (rate-limited, opt-in) calls
  against your own key/spend limit.
- If you also want a Render/Railway deployment for redundancy, set a spending
  limit and pick a tier with at least 2 GB RAM, or disable BERT via
  `PRELOAD_MODELS=svm` and let BERT lazy-load only on `/api/v1/predict`
  requests that ask for it (still needs enough RAM once loaded).
