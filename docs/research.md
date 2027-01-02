# What published work says about this idea

*Searched on January 1, 2027, after the [second training](../experiments/2-own-answers/README.md) gave no clear gain. It was done to choose the third from evidence instead of guessing.*

**Switching between specialists usually beats one shared adapter of the same total size, but mostly by only 1 to 3 points, and not always.** The gap is bigger when the skills pull the model in different directions. Training a small model on its own right answers, which is what the second training did, gains little or nothing in published tests too. What works better on models this small is learning from a bigger one.

Most of these papers are recent preprints that nobody has formally reviewed yet.

## The evidence

### Does switching beat one shared adapter?

| Study | Tested on | Shared adapter | Specialists + switching | Same total size? |
|---|---|---|---|---|
| [Shi 2026](https://doi.org/10.48550/arXiv.2610.26847) | 8 agent benchmarks, 32B model | 38.7 | **43.2 to 45.5** | Yes |
| [Yi 2026](https://doi.org/10.48550/arXiv.2612.00077) | 3 sets of image tasks, 7B model, short training | 72.6, 47.1, 53.4 | **75.1, 49.1, 54.6** | Yes |
| The same | Trained three times as long | 78.7, 52.5, **58.4** | **80.9, 53.7**, 57.9 | Yes |
| [Chen 2024](https://doi.org/10.48550/arXiv.2311.02684) | Finding objects in images, 13B model | 7.6 | **25.4** | Yes |
| The same | Questions about images | **40.3** | 37.7 | Yes |
| [Laskar 2026](https://doi.org/10.48550/arXiv.2609.27262) | Customer support, our exact 2B model, two sets of tasks | 56.9, **67.1** | **57.8**, 65.7 | Not confirmed |
| [Feng 2024](https://doi.org/10.48550/arXiv.2403.03432) | School exam questions, 7B model | 38.7 | 39.1, or **44.6** after more training together | No, 8 times bigger |

**Why it helps.** Training on one task can undo part of another. When [Yi 2026](https://doi.org/10.48550/arXiv.2612.00077) mixed other tasks into the training for one, its score rose less than with that task alone. [Chowdhury 2026](https://doi.org/10.48550/arXiv.2609.03150) saw coding get worse when medical text shared the same adapter, and making the adapter bigger barely helped.

**Why it may not.** [Liu 2025](https://doi.org/10.48550/arXiv.2508.05078) found that one adapter of the same size matches designs with several experts inside, though it didn't test experts trained separately. In [Laskar 2026](https://doi.org/10.48550/arXiv.2609.27262), over seven models, specialists were 1.7 points ahead on one set of tasks and 0.3 behind on the other.

**The switch itself looks easy.** In [Molavi 2026](https://doi.org/10.48550/arXiv.2606.31413), a small classifier that read the question picked the right one of five subjects 99.7% of the time, and did as well as switching word by word. [Feng 2024](https://doi.org/10.48550/arXiv.2403.03432) got 99.7% with eight subjects. But a wrong pick is expensive: specialists do badly outside their own task ([Laskar 2026](https://doi.org/10.48550/arXiv.2609.27262)).

**What this means for us.** Our second training put switching 1.2 points ahead of the shared adapter. That fits the published gaps. But our 689 practice questions can only confirm a gap of about 4 points, and all 2,756 test questions only about 2. So even if the idea is right, we could miss it unless the specialists get clearly better.

### Why the second training gained nothing

Learning from your own right answers mostly repeats what you can already do.

- [Chaudhry 2026](https://doi.org/10.48550/arXiv.2610.25812): a 4B model went from 67.3% to between 65.9% and 69.6%. Learning by trial and reward reached 74.3% to 78.8%.
- [Sikora 2026](https://doi.org/10.48550/arXiv.2612.00364): on school math it gained a fifth as much as trial and reward, or less. Three rounds of it gained 0.6 points, against 10.9.
- [Zhang 2025](https://doi.org/10.48550/arXiv.2511.05933): one round on recalling facts gave 2.4%, against 10.1%. Adding the saved wrong answers gave only 3.4%. Collecting fresh answers again and again mattered most.

That last result also counts against the plan we had before this search, which was to learn from pairs of saved right and wrong answers. [Li 2026a](https://doi.org/10.48550/arXiv.2604.23809) did get gains on legal questions from pairs, but a much bigger model wrote them to target the small model's mistakes.

### What works on a model this small

**A bigger model marks the small model's own answers, word by word.** At every word, the small model is nudged toward what the bigger one would have written there.

- [Wang 2026](https://doi.org/10.48550/arXiv.2607.23125) used our exact model and one of our benchmarks, MathVision, but let it think for much longer. The original got 44.3%. Copying a bigger model's answers gave 42.8%, a bigger model's marking 46.6%, and trial and reward 48.1%.
- [Yang C. 2026](https://doi.org/10.48550/arXiv.2612.21623) did it with one saved answer per question. A similar 2B model went from 46.6% to 52.7% over five math-with-pictures benchmarks, or 55.1% with extra steps for images. Copying the bigger model's answers reached 48.5%. The whole thing took about 10 GPU hours.
- [Zhao 2026](https://doi.org/10.48550/arXiv.2610.11291) compared saved answers with fresh ones for 17 pairs of models. Saved ones were better for 14. But when the bigger model was simply a larger version of the same one, the gains in its charts were much smaller.

**It fails when the bigger model doesn't finish its answers.** [Yang F. 2026](https://doi.org/10.48550/arXiv.2610.20989) is the closest to our setup: a 2B model, adapters, and a limit of 1,536 tokens. The bigger model left 22% of the geometry problems unfinished, and the small one picked up the habit. Marking took it from 36.6% to between 40.2% and 41.9%. Copying only the bigger model's right, finished answers took it to 47.8% to 48.1%. Where the bigger model finished 99% of its answers, the two methods were about equal.

**The bigger model also has to know something new.** A higher score isn't enough by itself ([Li 2026b](https://doi.org/10.48550/arXiv.2604.13016)).

### Law may need looking things up

Our law questions are mostly about Swiss law, and no amount of practice teaches a rule the model never saw. [Asaria 2026](https://doi.org/10.48550/arXiv.2606.20359) asked a 7B model which section of a law applies. Training alone got 15%, looking the law up got 44%, and both got 48%, on only 27 questions. A model for Japanese law also gained most from looking up statutes ([Shin 2026](https://doi.org/10.48550/arXiv.2610.39227) (not read in full)).

## Our plan

### Is a bigger model worth learning from?

On January 1, 2027, we asked two bigger models of the same family our practice questions, with the same prompts and the same 2,048-token limit ([script](../training/teachers.py), [exact numbers](../experiments/3-bigger-teacher/teacher_check.json)). Nothing was trained. It cost $1.40, including a failed first start.

| | Model | Right | Finished | Right and finished | Against our 2B model |
|---|---|---|---|---|---|
| Law (317) | 2B | 34.7% | 67.5% | 24.9% | |
| | 4B | 51.7% | 75.4% | 41.0% | **+17.0 points** |
| | 9B | 50.8% | 69.7% | 40.7% | **+16.1 points** |
| Visual (262) | 2B | 34.0% | 33.2% | 21.8% | |
| | 4B | 55.7% | 43.9% | 35.9% | **+21.8 points** |
| | 9B | 56.1% | 48.5% | 40.8% | **+22.1 points** |
| Coding (110) | 2B | 35.5% | 98.2% | 35.5% | |
| | 4B | 62.7% | 98.2% | 62.7% | **+27.3 points** |
| | 9B | 63.6% | 99.1% | 63.6% | **+28.2 points** |

Every gap is far too big to be luck (chance below 0.01%). Unfinished law and visual answers still count as right if the model picks the right option when asked to decide, as in our benchmarks. A faster engine wrote these answers, so don't compare them with the scores in the [baseline](../baselines/README.md).

Two things follow:

- **4B is enough.** It's about as good as 9B and cheaper to run.
- **It leaves over half of the picture questions unfinished, and a quarter of the law ones.** That is exactly the case where word-by-word marking failed in [Yang F. 2026](https://doi.org/10.48550/arXiv.2610.20989), and where copying right, finished answers worked.

### The third try

**Learn from the 4B model's right, finished answers.**

1. The 4B model answers the training questions we already have, twice each, or four times for law. They've been checked against all of our benchmarks.
2. Only answers that are right, finished and in the benchmark's format are kept, at most one per question, or two for law. Multiple choice counts only if both answers were right, or three of four for law, so that lucky guesses stay out. (Law got more tries after a trial showed that only a third of its questions gave a usable answer.)
3. The three specialists and the shared adapter train on the same examples, with the same settings as before. Only the data changes.
4. They're scored on practice questions. This is the last of three tries.

**What would count as success:** each specialist clearly beats the original at its own skill, and switching beats the shared adapter. If only the first happens, learning from a bigger model works but switching adds nothing we can measure.

**Why it could still fail:**

- The evidence is split. [Wang 2026](https://doi.org/10.48550/arXiv.2607.23125) saw no gain from copying with our exact model, though with much longer answers allowed.
- The best result came from training and testing on the same kind of geometry question. Our training questions come from other sources than our tests.
- The law training questions aren't about Swiss law, so a specialist can learn to reason better but not the rules.
- Everything learned from one teacher may look alike. That would help the shared adapter as much as the specialists.

If this isn't enough, the next things to try are word-by-word marking for coding, where the 4B model finishes 98% of its answers, and looking up the law.

## Coverage

Coverage: apart from the one marked, each paper was read as its own extracted text, but only the pages that answer our questions, and tables can lose their layout that way. Check an exact number in the paper before reusing it. Preprints from the last few weeks may be missing.
