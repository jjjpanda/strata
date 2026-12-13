## Rewriter results: Qwen3.5-2B + LoRA, GRPO, 300 steps

### Setup
- Base: Qwen3.5-2B, text-only head. LoRA r=16, alpha=32, all linear layers. LR 1e-4, 4 generations per prompt, batch 4, grad accum 2, greedy decoding at eval.
- Data: 4,024 harvested agent replies that fail at least one strata limit and are at most 400 words. 487 more are held out by session hash (10%).
- Reward: `-strata_loss - 20 * max(0, 0.8 - meaning)`. Meaning is the mean, over the original's paragraphs, of the best cosine match among the rewrite's paragraphs (all-MiniLM-L6-v2).
- Loss: weighted excess over each limit, plus `0.1 * weight * min(value/limit, 1)` per rule, so passing text still has a nonzero loss.
- Run: 300 steps, about 0.15 epoch, 1h54m on an RTX 5070 (12 GB).

### Training curve
Each value is a mean over 50 steps.

| | steps 1-50 | steps 251-300 |
|---|---|---|
| mean reward | -1.87 | -1.13 |
| mean completion tokens | 212 | 285 |
| clipped at 768 tokens | n/a | 3% |

### Held-out agent replies (n=40, random, seed 0)
All 40 originals fail by construction. Original loss: median 1.37, mean 2.29.

| metric | base model | trained |
|---|---|---|
| loss, median (mean) | 1.85 (2.08) | **0.43 (0.64)** |
| pass all limits | 5/40 | **26/40** |
| meaning score, median | 0.84 | 0.84 |
| meaning < 0.8 | 15/40 | 13/40 |
| words out / words in, median | 0.69 | 0.96 |
| original words retained, median | 0.60 | 0.94 |
| new words in output, median | 0.09 | 0.03 |
| non-empty lines, out / in, median | 1.9x | 3.9x |

- Trained beats base on loss in 37/40 replies. It never scores worse than the original.
- Mean loss gain over base is 1.43 (bootstrap 95% CI 0.97 to 1.92).

### Public-domain passages (out of distribution)

| passage | original loss | base | step 20 | step 300 | step 300 words kept | step 300 meaning |
|---|---|---|---|---|---|---|
| Declaration, opening | 5.03 | 2.11 | 0.75 | 1.85 | 127/127 | 0.87 |
| Bill of Rights, 1st and 4th | 2.42 | 2.10 | 1.77 | 0.89 | 98/99 | 0.95 |
| A Tale of Two Cities, opening | 5.64 | 3.94 | 0.84 | 0.44 | 85/85 | 0.80 |
| Moby-Dick, opening | 5.82 | 3.70 | 4.24 | 1.19 | 111/111 | 0.74 |

### What the numbers show
1. **The trained model re-lays out text. It does not compress it.** It keeps 94% of words on held-out replies and 100% on the passages, while doubling line count relative to the base model.
2. **Part of the gain is real.** Moby-Dick's last sentence splits at its semicolons, and A Tale of Two Cities puts one pair of phrases per line.
3. **Part of it games the score.** The Declaration breaks lines mid-phrase ("the opinions / of mankind requires"). Strata counts a newline as a pause and scores each line on its own, so these breaks lower loss without helping a reader.
4. **The base model compresses, but makes errors.** For the Fourth Amendment it wrote "No search warrant.", which drops the condition "but upon probable cause". On the Declaration, it reduced the first sentence to "Human events require separation."
5. **The meaning score is unreliable.** A verbatim re-layout of Moby-Dick scores 0.74, while the base model's lossy rewrite scores 0.93. The score drops when paragraphs regroup, even if no word is lost. It also cannot see a dropped clause or flipped logic inside a paragraph.
6. **The 20-step trial compressed more than the final model.** On the Declaration it reached 0.75, but it dropped "declare the causes" and flipped the logic of the first sentence. Longer training moved the model toward lossless re-layout, the cheapest route under this reward.

### Caveats
- Strata is both the reward and the main metric (Goodhart). There is no human readability judgment of outputs yet.
- n=40 held-out and 4 passages. Each output comes from one greedy decode.
- Held-out replies come from the same agents and user as the training data.
- The rule weights were fit on 74 picks scored under the old block counting, before lists counted as one block.
- `0.1 * min(value/limit, 1)` gives no gain for cutting words below a limit beyond that small linear term, so compression is barely rewarded on short text.

### Adversarial review
- Under the pre-`e3cf5f5` scorer, strata was gameable: code fences hid all words (Declaration scored 0 words, loss 0), and chopping text into 4-word lines passed 19/40 held-out replies (vs 26/40 for the model).
- Other pre-`e3cf5f5` loopholes: line breaks invented clauses (each line's root counted as one), backticks and links hid words, Title Case hid hard words, and tables and headings reset block counts.
- `kept()` checked recall only (added text was never penalized) and penalized paragraph regrouping.
- Refitting the 74 picks under list-as-one-block flipped `block_lines` negative.
- Other bugs fixed in `e3cf5f5`: `failing()` read stale cached `values`, `QUOTED.sub("quote")` added phantom words, and `hard_words` was rounded before limit comparison.
- Decision: drop GRPO and move to LoRA SFT on human edits (`strata` used as a live guide, Gemma checking drafted rewrites and ideas lost).

<details><summary>Step 300 outputs, public-domain passages</summary>

**Declaration**
```
When in the course of human events,
it becomes necessary for one people
to dissolve the political bands
which have connected them with another,
and to assume among the powers of the earth,
the separate and equal station
to which the Laws of Nature
and of Nature's God entitle them.

a decent respect to the opinions
of mankind requires that they should declare
the causes which impel them to the separation.

---

We hold these truths to be self-evident:

that all men are created equal;
that they are endowed by their Creator
with certain unalienable Rights.

that among these are **Life**, **Liberty**,
and the pursuit of Happiness.

That to secure these rights,
Governments are instituted among Men,
deriving their just powers
from the consent of the governed.
```
**Moby-Dick**
```
Call me Ishmael.

Some years ago,
never mind how long precisely,
having little or no money in my purse,
and nothing particular to interest me on shore,
I thought I would sail about a little
and see the watery part of the world.

It is a way I have of
driving off the spleen
and regulating the circulation.

Whenever I find myself growing grim
about the mouth;
whenever it is a damp, drizzly November
in my soul;

whenever I find myself involuntarily
pausing before coffin warehouses,
and bringing up the rear
of every funeral I meet;

then, I account it high time
to get to sea as soon as I can.
```
**A Tale of Two Cities**
```
It was the best of times,
it was the worst of times.
It was the age of wisdom,
it was the age of foolishness.

It was the epoch of belief,
it was the epoch of incredulity.

It was the season of Light,
it was the season of Darkness.

It was the spring of hope,
it was the winter of despair.

We had everything before us.
We had nothing before us.

We were all going direct to Heaven.
We were all going direct the other way.
```
**Bill of Rights**
```
Congress shall make no law respecting an establishment
of religion, or prohibiting the free exercise thereof;
or abridging the freedom of speech, or of the press;
or the right of the people peaceably to assemble,
and to petition the Government for a redress of grievances.

The right of the people to be secure
in their persons, houses, papers, and effects,
against unreasonable searches and seizures,
shall not be violated.

No Warrants shall issue,
but upon probable cause,
supported by Oath or affirmation.

and particularly describing
the place to be searched,
and the persons or things to be seized.
```
</details>

<details><summary>Step 20 and base outputs, Declaration and Bill of Rights</summary>

**Declaration, step 20**
```
When the time comes for a people to break free from political chains, they must assume equal status under the laws of nature.

This requires a decent respect for human opinions.

We hold these truths to be self-evident:
1. All men are created equal.
2. They are endowed by their Creator with certain unalienable Rights.
3. Among these Rights are Life, Liberty, and the pursuit of Happiness.

To secure these rights, Governments are instituted among Men.

They derive their just powers from the consent of the governed.
```
**Bill of Rights, base**
```
1. First, Congress cannot:
   - Establish a religion.
   - Stop people from practicing their religion.
   - Stop people from speaking freely.
   - Stop people from writing freely.
   - Stop people from gathering peacefully.
   - Stop people from asking the government for help.

2. Second, people must be safe from:
   - Unreasonable searches.
   - Unreasonable seizures.

3. Third, police must follow these rules:
   - No search warrant.
   - Only if there is probable cause.
   - Supported by an oath or affirmation.
   - Must describe the place to be searched.
   - Must describe the persons or things to be seized.
```
</details>
