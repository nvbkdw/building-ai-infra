---
title: "System Design Interview Mock"
description: "A free practice site for system design interviews. Work through a question in six timed phases, from requirements and estimation to deep dives and failure modes, draw the architecture, and export your answer as Markdown for AI feedback."
summary: "Timed system design interview practice with diagrams and Markdown export"
tags: ["system-design", "interview-prep", "react", "typescript"]
externalUrl: "https://system-design-interview.xyz/"
weight: 7
hidemeta: true
---

A practice site for system design interviews. Pick a question from the bank, work through the six phases of a 60-minute interview, write your answer for each phase, and export everything as a Markdown file you can hand to an AI assistant for feedback. It runs entirely in the browser and saves answers in `localStorage`; nothing is sent to a server.

| # | Phase | Budget |
|---|---|---|
| 1 | Requirements & scope | 7 min |
| 2 | Estimation | 3 min |
| 3 | API & data model | 5 min |
| 4 | High-level architecture | 10 min |
| 5 | Deep dives | 20 min |
| 6 | Failures, ops & evolution | 5 min |

## Key Features

- **Question bank** — filter by topic, difficulty and progress, or paste your own prompt and practice it the same way
- **Phase-by-phase answers** — each phase has a checklist, a starter outline and a rich-text editor with Markdown shortcuts
- **Diagram panel** — a box-and-arrow canvas (services, databases, queues, caches) plus Mermaid sequence diagrams with live preview, all exported as Mermaid
- **Timed mode** — per-phase countdowns, a total clock, a one-minute warning and a budget-vs-actual table at the end
- **Interviewer view** — reference answers and probe areas for each question, hidden until you open them, plus a self-review checklist based on what interviewers score
- **Tutorial** — a short book covering the interview format, design patterns, low-level primitives, infrastructure building blocks and architectural patterns

## Architecture

A static, client-side React app deployed to GitHub Pages. Questions and tutorial chapters are Markdown files compiled into the bundle by Vite plugins that validate them at build time, and every route is pre-rendered as its own HTML page with metadata and structured data so each question is indexable.

**Tech stack**: TypeScript, React, Vite, TipTap, React Flow, Mermaid

[Open the site](https://system-design-interview.xyz/) · [View on GitHub](https://github.com/nvbkdw/system-design-mock)
