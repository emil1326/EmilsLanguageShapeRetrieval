# The concept, in plain language

The whole study rests on one small idea and one careful move. This page explains both without any statistics, then defines the terms the rest of the repo uses precisely.

## The idea

Ask two people to write down the same fact. They'll write different sentences even though the fact is identical — one is terse, one rambles, one loves commas, one starts with the conclusion. That personal fingerprint of *how* you phrase things, separate from *what* you're saying, is what we're calling **shape**.

Models have shapes too. And here's the thing we noticed: a search system that stores notes written by one model seems to answer that same model's questions better than it answers a different model's questions — even when the two are asking for the exact same stored fact. It's as if the note and the question "recognize" each other because they're written in the same voice, and the search lands closer than the meaning alone would explain.

That's the whole idea. A note and a query that share a shape may retrieve better than their meaning alone would justify. If true, it has real consequences for any memory that has to survive a model upgrade.

## The one careful move

Here's the trap. If you let each model make up its own facts and then check whose questions retrieve whose notes, you can't tell *shape* apart from *content*. Maybe model X just picked easier facts. Maybe model Y wrote about more distinctive things. Any pattern you find could be about the facts, not the phrasing.

So we don't let them pick the facts. We write the facts ourselves, in a flat neutral form with no personality — just *this entity, this relation, this detail*. Then every model rewrites the *same* flat fact into its own natural note and its own natural question. Now the content is identical across all of them, and the only thing that differs is the shape. Anything we measure after that is about shape, because we held everything else still.

That move is the reason any number in this project means anything. If we get it wrong, nothing else matters.

## Why a fixed, non-LLM retriever matters

The thing doing the matching (`e5-small`) is a small embedding model trained specifically to *ignore* phrasing — to treat "the app crashes on startup" and "it dies the moment you launch it" as the same thing. It's the opposite of a system where one big model both writes and searches (which would align note and query *on purpose*). So if a shape effect still sneaks through a retriever that was built to erase phrasing, it's a stubborn residual, not just word overlap. That's what makes it interesting, and easy to miss.

## The four things we want to learn

1. **Is it real?** Controlled content, more than one model family, honest statistics — does the same-author advantage survive.
2. **What's it made of?** If it's real, we strip away surface features one at a time (punctuation, sentence length, then full paraphrase) and see which removal makes the advantage shrink. Whatever kills it *is* the shape.
3. **Shape, or same-mind-same-angle?** A sneaky alternative: maybe a model retrieves its own notes well not because of surface style, but because it naturally asks about the same *angle* of a fact it chose to emphasize when writing it. We test that directly by having another model re-ask the question in its own style while keeping the angle.
4. **What does migration cost?** If old notes stay shaped like a retired model and new questions come in a new shape, how much recall do you lose. This is the practical stake for a long-lived memory.

## Glossary

| Term | Meaning |
|------|---------|
| **note-author** | the model that wrote a stored note |
| **query-author** | the model or human that phrased a recall query |
| **retriever / embedder** | the fixed third-party model (`e5-small`) that matches queries to notes by vector similarity; never an LLM here |
| **shape** | a model's characteristic *how* of phrasing — word choice, ordering, rhythm, punctuation, length, hedging — as opposed to *what* it says |
| **skeleton / fact** | a neutral, style-free statement of a fact (entities + relation + detail) that all models rewrite; the content held fixed |
| **note** | a model's natural-voice rewrite of a skeleton, as it would be stored in memory (title + summary + body) |
| **query** | a model's (or human's) natural-voice recall request for a skeleton's fact |
| **diagonal** | cells where note-author and query-author are the *same* model; the primary object of study |
| **off-diagonal** | cells where they differ |
| **distractor pool** | a fixed set of unrelated notes mixed into every corpus so retrieval is a real search, not a lookup |
| **shape-distance** | how far apart two models' shapes are, measured on an axis *independent* of the retriever (primarily stylometry) |
| **HIT@k** | 1 if the correct note is in the top *k* retrieved, else 0 |
| **MRR** | mean reciprocal rank of the correct note; rewards ranking it higher |
| **migration** | replacing the note-author model with a different one while keeping the query side fixed; the continuity test |

See also [`decisions/0001-architecture-and-recentering.md`](decisions/0001-architecture-and-recentering.md) for *why* the design is shaped this way.
