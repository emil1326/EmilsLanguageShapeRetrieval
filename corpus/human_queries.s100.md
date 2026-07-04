# Human query leads — staged run (36 facts)

**This is the live experiment now.** The model-query arm is dead (models write near-identical queries — 0.95 cosine — and they saturate). The only place a real effect can show is *your* queries: do they retrieve the `custom-lang` note (written in your style) better than the plain `default` note, beyond BM25? So these need to be **genuinely yours**.

**How to edit:** overwrite the `recall:` / `prompt:` lines into how *you'd* really fire them. Franglais, terse, messy — your shape.
- **recall** = keyword / search-box style.
- **prompt** = a **short** natural line you'd actually type — the *symptom or need*, **not** a restatement of the fact (e.g. `whats up with inference? kinda slow rn`). A few words is normal.
- Leads below are starting points — overwrite freely, or blank a `prompt` if it wouldn't happen. Skip any fact that doesn't feel real to you.

---

### f004 · git-workflow
> branch prefixes: feature/ hotfix/ chore/
recall: `branch naming convention prefixes`
prompt: `what do i name this branch again ?`

### f022 · caching
> cache hit rate < 70% = invalidation too aggressive
recall: `cache hit rate too low threshold`
prompt: `my cache feels useless rn, worth keeping ?`

### f027 · canvas-rendering
> putImageData per-pixel is slow but teaches rendering
recall: `putimagedata slow pixel loop`
prompt: `why is my canvas pixel thing so laggy`

### f028 · pkm
> capture-everything = vault becomes noise
recall: `vault too noisy capture everything`
prompt: `my notes are a mess, too much junk in there`

### f030 · llm-prompting
> "think step by step" triggers CoT on non-reasoning models
recall: `force reasoning non thinking model`
prompt: `how do i get better reasoning without the paid thinking mode`

### f034 · java-library
> Arrow wraps checked exceptions in unchecked ArrowException
recall: `arrow checked exception wrapping`
prompt: `should i wrap all these java exceptions ?`

### f035 · local-llm
> Ollama model choice depends on VRAM; too big = CPU fallback
recall: `ollama model too big vram`
prompt: `which model actually fits my gpu`

### f051 · arrow-config
> Arrow: base YAML + env var overrides
recall: `arrow config yaml env override`
prompt: `how does arrow load its config again`

### f052 · arrow-distributed
> Arrow: consistent hashing on a virtual ring
recall: `arrow key distribution consistent hashing`
prompt: `how does arrow spread keys across nodes`

### f058 · emilswork-api
> API routes: /emilswork/<tool>/<action>
recall: `emilswork api route pattern`
prompt: `whats the url pattern for the api routes`

### f061 · canvas-graphics
> Canvas (0,0) top-left, Y down → flip bugs
recall: `canvas y axis flipped coordinate`
prompt: `why is my drawing coming out upside down`

### f068 · llm-local-inference
> CPU LLM slow but works, fallback during GPU debug
recall: `cpu llm slow but works fallback`
prompt: `can i still run the model while the gpu is broken`

### f070 · package-distribution
> README.txt (credits/license/terms) in .unitypackage
recall: `unitypackage readme license credits`
prompt: `what do i put in the package before selling it`

### f072 · ml-evaluation
> cross-val (variance, little data) vs single held-out (honest)
recall: `cross validation vs holdout small data`
prompt: `cross-validate or just hold out a set ?`

### f075 · parsing-config
> custom parser = rabbit hole; JSON/YAML cover 95%
recall: `custom parser vs json yaml`
prompt: `should i write my own parser for this`

### f085 · data-dedup
> exact dedup: hash normalized text, keep uniques before split
recall: `dataset exact dedup hash`
prompt: `how do i dedupe the dataset before splitting`

### f097 · dependency-management
> wrap (keep updates) vs fork (control, maintenance debt)
recall: `wrap vs fork library tradeoff`
prompt: `wrap it or fork it ?`

### f098 · osc-protocol
> OSC = address path + typed args (float/bool/int)
recall: `osc message address format args`
prompt: `whats the osc message format again`

### f099 · perf-profiling
> frametime (ms) more honest than FPS, esp. spikes
recall: `frametime vs fps honest metric`
prompt: `fps or frametime for this ?`

### f101 · gpu-inference
> tokens/sec = proxy for GPU actually active
recall: `tokens per second gpu active check`
prompt: `how do i tell if its actually running on gpu`

### f108 · note-taking
> YAML frontmatter = queryable structured metadata
recall: `yaml frontmatter note metadata`
prompt: `how do i add queryable metadata to my notes`

### f111 · debugging-practice
> note tested hypotheses to avoid re-testing loops
recall: `track tested hypotheses debugging`
prompt: `how do i stop re-testing the same stuff`

### f129 · gradle-build
> Gradle build cache halved rebuilds
recall: `gradle build cache rebuild time`
prompt: `how do i speed up these rebuilds`

### f132 · interpreter-design
> define grammar before coding the parser
recall: `define grammar before parser`
prompt: `where do i even start with my language`

### f139 · config-design
> hardcode first; same value twice = go data-driven
recall: `when to move to config from hardcode`
prompt: `should i make this configurable yet`

### f145 · incremental-analysis
> prioritize hot-path (recent/frequent) files
recall: `analyze hot path recent files first`
prompt: `how do i make the tool feel useful faster`

### f146 · hot-reload
> hot reload (Vite / Node watch) for instant changes
recall: `hot reload dev server vite node`
prompt: `how do i see changes without refreshing`

### f147 · arrow-datastore
> Arrow: no schema hot reload (Java ClassLoader)
recall: `arrow schema hot reload classloader`
prompt: `can i hot swap schemas in arrow`

### f151 · hybrid-retrieval
> hybrid = BM25 + dense (no single approach wins)
recall: `hybrid retrieval bm25 dense`
prompt: `combine keyword and semantic search ?`

### f155 · osc
> OSC overhead negligible (local UDP loopback)
recall: `osc vrchat framerate overhead`
prompt: `is osc gonna tank my fps`

### f157 · pkm-workflow
> inbox = triage; process weekly
recall: `inbox process notes weekly`
prompt: `what do i do with all these fleeting notes`

### f164 · cache-invalidation
> invalidate only affected entries, not everything
recall: `partial cache invalidation dependency graph`
prompt: `how do i avoid rebuilding everything on one change`

### f165 · debugging
> validate OS/driver/lib before debugging your code
recall: `check driver os before debugging code`
prompt: `is it my code or the driver again`

### f175 · data-formats
> JSONL = one line/example, streamable, ML standard
recall: `jsonl one line per example ml`
prompt: `what format for the dataset`

### f178 · naming-conventions
> URL slugs = kebab-case
recall: `url slug kebab case convention`
prompt: `how should i format the url slug`

### f180 · accessibility
> AAC (non-verbal) tools = special design constraints
recall: `aac non verbal accessibility design`
prompt: `what do i keep in mind building for AAC users`
