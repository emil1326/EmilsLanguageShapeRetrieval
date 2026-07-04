# Human query leads — pilot (12 facts)

**How to use:** for each fact, edit the `recall:` / `prompt:` lines into how *you'd* really fire them off. Franglais, terse, messy — your shape, not mine.

- **recall** = keyword / search-box style.
- **prompt** = a **short** natural line you'd actually type — a symptom or a quick question, **not** a restatement of the fact. Usually just a few words (like your #1: `whats up with inference? kinda slow rn`).
- **recaller** = who would naturally pull this note. `human` = you'd ask it (usually off a symptom/need). `agent` = the *assistant* surfaces it mid-task — your habits/identity, which you'd never query yourself. `both` = either. **For `agent`-only facts, don't write a human query** — leave it, they just won't get a human row.

Leads below are starting points — overwrite freely. I fixed 6–12 to your register; tweak what's off.

---

### 1. `rocm-gfx1201-cpu-fallback`  · rocm-gpu · recaller: human
> Fact: ROCm 6.4.2 doesn't recognize the RDNA4 gfx1201 chip → Ollama silently falls back to CPU, very slow.

recall: `ollama slow new gpu cpu fallback rocm`
prompt: `whats up with inference ? kinda slow rn`

### 2. `pimax-amd-driver-conflict`  · rocm-gpu · recaller: human
> Fact: AMD driver updates conflict with the Pimax headset driver; after 20-40h I froze the working setup and stopped.

recall: `pimax amd driver conflict what i did`
prompt: `did we fix the amd / pimax driver issue ?`

### 3. `stop-debugging-when-it-works`  · work-habits · recaller: agent
> Fact: abandon a setup/env bug once it works; opportunity cost of continuing beats the gain.

recall: `when to stop debugging setup rule`
prompt: `dont just keep on fighting bugs mindlessly like that, remeber in the vault how we usually do` -> this one tbh more often then not its the agent that would do the recall, not me

### 4. `code-is-a-means`  · work-habits · recaller: agent
> Fact: write code only when a task isn't feasible or is too slow by hand; code is a means not the goal.

recall: `when do i write code vs do it by hand`
prompt: `you write that, not me`-> idem as #3

### 5. `emilswork-tool-suite`  · unity-tooling · recaller: human
> Fact: EmilsWork is a modular VRChat tool suite (textmesh, 3D GUI, mesh diffs, applicators, theme managers), partly on Gumroad.

recall: `emilswork what modules in it`
prompt: `what modules did we ship for emilswork ?`

### 6. `tools-from-real-need`  · identity-values · recaller: agent
> Fact: tools come from real project needs, organic, no roadmap.

recall: `how my tools come together organic`
prompt: — (agent-recalled — you wouldn't query your own philosophy; the assistant surfaces this mid-task)

### 7. `feature-checker-gates-toggle`  · feature-checker · recaller: both
> Fact: the feature checker gates the lewd toggle on public builds via an API (public world / underage → blocked).

recall: `feature checker when blocks lewd toggle`
prompt: `how do we decide when to block the toggle ?`

### 8. `public-builds-all-or-nothing`  · feature-checker · recaller: both
> Fact: without the checker, public avatar builds are all-or-nothing for lewd content; it adds the missing conditional layer.

recall: `why feature checker needed at all`
prompt: `why'd we even build the feature checker`

### 9. `feature-checker-architecture`  · feature-checker · recaller: both
> Fact: the feature checker spans an API, an OSC app, and a website, with a clean Unity wrapper planned.

recall: `feature checker what parts api osc`
prompt: `whats the architecture of the api ? `

### 10. `vrchat-rankings-miscalibrated`  · performance · recaller: both
> Fact: VRChat perf rankings are miscalibrated (6ms CPU animator = excellent, sub-0.5ms GPU renderers = medium).

recall: `vrchat perf rankings wrong cpu vs gpu`
prompt: `idk if we can trust the vrchat perf rankings`

### 11. `frametime-over-rank`  · performance · recaller: both
> Fact: use frametime in the Unity debugger (>~4-6ms = optimize), not the perf rank.

recall: `frametime number optimize avatar`
prompt: `whats my frame time budget ?`

### 12. `bird-app-autoclicker`  · side-projects · recaller: human
> Fact: a bird app was secretly an unbalanced autoclicker, made for fun.

recall: `bird app that was actually`
prompt: `what was the concept behind the bird clicker i made ?`
