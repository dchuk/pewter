# Agent Guidelines

## Scratch & Temporary Files
- **Never write files to `/tmp` or `/private/tmp`** (writing outside the workspace triggers macOS approval prompts).
- Put all temporary scripts, eval fixtures, scratch outputs, and test artifacts inside a gitignored directory within this project (e.g. `target/scratch/`) and delete them when finished.
- Always pass this rule explicitly to any spawned subagents.

## Privacy & Hygiene
- Never commit personal file paths, usernames, emails, tokens, or secrets into source files, tests, docs, or screenshots.
- Always clean up background servers or helper processes before finishing (`trap 'kill ...' EXIT`).
