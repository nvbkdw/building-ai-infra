---
title: "Writing Technical Posts Engineers Can Use"
date: 2026-11-27
tags: ["technical-writing", "engineering-blogs", "documentation"]
author: "Ryan H."
description: "A step-by-step guide to writing in-depth blog posts that make complex technical ideas accessible to a wider audience"
summary: "Start from a real question, write a one-sentence brief, pick a shape, build the skeleton first, back every claim with evidence, edit in three passes, and give your reviewer a task."
ShowToc: true
TocOpen: true
---

You just spent a week solving a complex technical problem, for example, why your training job's GPUs sit idle between steps. You found the cause, fixed it, and measured the result. Now you want to write it up, and the draft that comes out is titled *Optimizing Data Loading*, with sections called *Background*, *Implementation*, and *Results*.

Every fact in that draft is correct, and almost nobody will finish reading it. The title could sit on a thousand posts. The background repeats what readers already know. The results section says "throughput improved significantly" without showing anything the reader can check.

This post is a method for writing the other version: one where a specific engineer, after reading, can **do**, **explain**, or **choose** something they couldn't before. That outcome is the promise a technical post makes. The method has seven steps, and one hypothetical example runs through all of them, so you can see each step change the same post.

Three rules sit underneath every step:

1. **Teach the gap, and only the gap.** What you need to teach is what the reader needs for the outcome *minus* what they already know. Anything outside that gap is padding. Anything missing from it is a hole.
2. **Back every claim with something the reader can inspect**: a command and its output, a trace, a diff, a number with units. Then interpret it.
3. **Make every section earn its place.** The reader should always know why the next section comes next.

> **The running example.** A hypothetical post about a training job where the GPU idles before every forward pass because the dataloader can't decode images fast enough. It's illustrative, not a real incident, and any numbers in it are placeholders.

## 1. Start from a question someone asked during real work

The best topics come from work you've already done. Look through:

- a debugging session or an incident note
- a benchmark result that surprised you
- a code review thread that turned into a discussion
- a question a teammate asked twice
- something you just built
- something you learned last week

**Prefer recent experience.** Something you learned last week usually makes a better post than something you mastered five years ago. Once you know a topic deeply, you forget which steps were confusing, so write while you still remember.

**Apply two filters.** PostHog's engineering handbook asks: would you write this up and send it to an engineering friend? Would you have found it useful two years ago? If either answer is yes, it's worth writing. You know more about your own experience than anyone else does.

**Don't wait for a topic nobody has covered.** That bar keeps people from writing at all. Simon Willison points out two forms that are always available:

- **A TIL ("Today I Learned").** Write up anything you just figured out. The label promises no revelation and no full tutorial, just "here's what I learned, in case it helps." Most take under ten minutes.
- **Something you built.** Make "write about it" part of your definition of done. It doesn't matter if similar projects exist, because building it was your experience. A few paragraphs and a screenshot are enough. A GIF or a short video is better, because running software stops working and the recording doesn't.

**Size it honestly.** A small discovery may need only a question, a command, and its output. Expand it only when the reasoning, setup, or trade-off is itself worth learning.

*Running example:* the question a teammate kept asking was "our GPU utilization is low. Is it the model or the data?" That question is the topic.

## 2. Write a one-sentence brief: reader, starting point, outcome

Before drafting, write a brief. It decides what goes into the post and what stays out.

### Answer four questions

Google's technical writing course asks four questions before any draft:

1. **Who is the reader?** Name a role, then go one level deeper. How recently have they worked with this? An engineer who tuned a dataloader last month and one who has never opened the profiler need different posts.
2. **Why are they reading?** What are they in the middle of?
3. **What do they already know?** Be specific.
4. **What should they be able to do, explain, or choose afterward?** Make it testable, something you could check.

Then do what Julia Evans recommends and **write for one specific person**: a coworker, a friend, or yourself two years ago. This keeps your assumptions about the reader *consistent*. A post that explains what a batch is and then assumes the reader can read an Nsight Systems timeline has lost track of who it's for.

### Compress it into one sentence

> **For** [reader + what they already know], **show** [what happens or how to do it] **so they can** [testable outcome].

*Running example:*

> For an ML engineer who already trains with PyTorch's `DataLoader`, show how to tell whether the GPU is waiting on data, and how to verify that a fix removed the wait rather than moving it somewhere else. so they can identify then fix dataloading bottleneck next time when training is slow.

That one sentence does a lot of work. It tells you to skip explaining what a `DataLoader` is. It tells you the central evidence has to be a measurement of GPU wait time, not a general throughput number. And it already hints at the trap the post must address: a fix that only moves the bottleneck.

### Write down scope and assumptions

These usually appear near the top of the finished post:

- **Scope:** what the post covers.
- **Non-scope:** things a reasonable reader might expect that the post *doesn't* cover. For the running example, that's choosing a storage system and distributed data sharding.
- **Prerequisites, stated specifically.** Not "basic PyTorch knowledge" but "you've written a training loop with `DataLoader`".
- **Versions** that affect the result, such as the PyTorch version.
- **Access** the reader needs, such as a GPU machine and permission to run a profiler.
- **Time and cost**, if the post asks the reader to run something.

## 3. Pick the shape your reader's question demands

A tutorial reader has a task in progress. Someone reading a debugging story wants to know how you found the cause. Pick the row closest to your reader's question:

| Post type | Reader's question | Useful order | A satisfying ending means the reader… |
| --- | --- | --- | --- |
| **TIL** | What's the trick? | Question → command → output → one-line why | can apply it right away |
| **Hands-on tutorial** | How do I get this working? | Finished behavior → prerequisites → actions with checkpoints → end-to-end test | can show that their own setup works |
| **Concept explainer** | Why does it behave this way? | Familiar case → surprising behavior → mechanism → second case | can predict the outcome of the second case |
| **Debugging investigation** | What caused this symptom? | Symptom and impact → plausible causes → test that tells them apart → fix → verification | knows which observation would narrow a similar investigation |
| **Design decision** | When should I choose A over B? | Goal and constraints → credible alternatives → deciding trade-off → choice | knows which changed constraint would favor the other option |
| **Performance study** | What improved, by how much, and why? | Workload and baseline → suspected bottleneck → intervention → measurement → limits, repeated per bottleneck | can judge whether the result applies to their workload |
| **Build or rewrite retrospective** | How did you build it, and was it worth it? | Original pain → constraints → approach and wrong turns → result with numbers → what you'd do differently | knows whether the approach fits their situation |

The running example is a **debugging investigation**: a symptom (an idle GPU), plausible causes, a test that tells them apart, a fix, and a verification.

### Tell it as a story

Every type except a TIL is stronger told as a story. A story needs three things:

1. **A person with a problem, a constraint, and something at stake.** Usually that person is you. Idle GPUs on a large reservation cost real money every hour.
2. **A wrong turn.** Failed approaches are often worth more to the reader than the one that worked, and they show you actually did the work. In the running example, maybe you first blamed the model and tried a larger batch. Keep a wrong turn when it rules out an explanation the reader would plausibly try themselves. Cut it otherwise.
3. **An arc.** Something broke or was unclear, you went after it, and here is where it ended and what it cost.

PostHog compresses that arc into four parts that fit most experience posts:

1. **Hook:** the surprising result or the pain.
2. **Context:** just enough of how things stood before for the reader to follow.
3. **Journey:** what you tried, what failed, and what worked. Put the lessons *inside* the journey, not saved for the end.
4. **Resolution:** what actually changed, with numbers or visuals.

Decide too how examples run through the post. **One scenario throughout** works best for tutorials and deep dives, because the reader builds one mental model. **One main story with small side examples** suits explainers. **A different scenario per section** suits "N ways to…" posts.

## 4. Write the title, opening, and headings before the body

Write these three together, before any body text. Together they are the post's skeleton, and they're much cheaper to fix now than after you've written 3,000 words underneath them.

*Running example, generic draft compared with a useful one:*

| Part | Generic draft | Useful draft |
| --- | --- | --- |
| Title | Optimizing data loading | Why the GPU sat idle before every forward pass |
| Opening | "Data loading is an important part of deep learning training." | "The profiler trace showed the same gap before every forward pass. The GPU had finished step *k* and was waiting for batch *k+1*, which was still being decoded on the CPU. You can reproduce the gap by halving the number of loader workers and watching it grow." |
| Headings | Background / Implementation / Results | Where the gap before each step comes from / Measuring data-wait time per step / Moving image decoding off the CPU / Checking that the bottleneck didn't move to storage |

### The title

The title should name the question, the outcome, or the surprising finding. If it could sit on a thousand posts, it isn't doing its job.

### The opening paragraph

Assume many readers will read only the first paragraph, and answer the essential question there. Expect to rewrite this paragraph more than any other.

- **Start concrete, never with a definition.** Put the reader in a situation they'll recognize. A trace with an unexplained gap pulls readers in. "Data loading is an important part of training" doesn't.
- **For a tutorial,** show the finished result and name what the reader needs to start.
- **For an investigation,** name the surprise and why anyone cared.
- **Give away the finding early.** The useful opening above states the cause in its third sentence. What keeps people reading is usually the observation that convinced you, not suspense about the conclusion.
- **Compare it to something the reader knows** when that helps: "This works like X, except…"

### The headings

Headings should let a skimming reader follow the whole story. Each one should name the action, observation, or decision in its section. *Background / Implementation / Results* fail that test: they label a section's place in the post, not what happens in it.

**The skeleton test:** read only the title and headings in order. If they don't tell the story, or a heading could sit above almost any engineering post, rewrite it.

### Open each section with a reason to care

The same rule applies inside each section. Give the reason to care first, then the fact.

- Fact first: "`num_workers` sets how many subprocesses load data."
- Reason first: "If the trace shows a gap before every step, `num_workers` is the first setting to check."

## 5. Back every claim with something the reader can inspect

This step turns opinion into engineering. For each major claim, give the reader something they can check, then tell them what it shows. A trace does more work when its caption points at the idle gap. A diff does more work when the next sentence explains why those lines change the behavior.

### Match each claim to its evidence

| If you claim… | Show the reader… |
| --- | --- |
| A procedure works | The command, the relevant output, and a final check that works from the reader's stated starting point. Explain every placeholder, and every permission or version that affects the result. |
| A mechanism explains the behavior | One input traced through the mechanism, then a changed input whose outcome the reader can predict. |
| A change fixed a bug | A case that triggers the failure before the fix, the relevant change, and the outcome when you replay the same case. |
| A change improved performance | Baseline and new **absolute** values with units, the workload and hardware, and exactly what changed between runs. Include run-to-run variance when it could affect the decision. |
| A design is a good fit | The competing option, the constraint that decided the choice, and a condition under which you'd revisit it. |
| Something is important | What breaks without it. |

### Make sure the evidence answers the right question

In the running example, it's tempting to show a GPU-utilization chart that went up after the fix. But that answers the wrong question. Utilization can rise for unrelated reasons, such as a larger batch or a different model.

The claim is that the GPU no longer waits on data, so measure that directly. Time how long each step blocks on fetching the next batch, before and after, with the same model, batch size, and hardware. Report it next to samples per second.

Then say what the evidence leaves open. Near-zero data wait shows the *GPU* no longer waits. It doesn't show the pipeline has headroom. If the loader now reads from storage at full bandwidth, the bottleneck has moved, and the next larger model will hit it. Pointing out what your evidence doesn't prove is what makes a post trustworthy.

### Show, don't tell

- **Replace adjectives with numbers.** Not "much faster" but "step time fell from X ms to Y ms on the same workload."
- **Paste real output,** including messy stack traces and exact error strings. Readers search for them.
- **Show the diff,** the four lines you changed, not a paragraph describing it.
- If something is hard, show the hard part. If it's simple, show how short it is.
- **Explain why, not just what.** A list of features persuades nobody. Julia Evans observes that a weak "why" is much better than none.

### Build examples from real code

Julia Evans's method: **start from real code you wrote, then strip out irrelevant details** until a self-contained example remains. Don't invent examples from nothing.

- **Make them realistic and idiomatic.** An example nobody would write in a real program makes the reader ask why the task exists. A realistic one shows a task the reader has done, or can picture doing.
- **To find realistic cases, grep your own codebase** for real uses of the thing you're explaining.
- **Budget time for it.** Evans once spent two hours reducing hundreds of lines to five. That time is paid back once per reader.
- **Know which kind of example you're writing.** A copy-paste starting point is meant to be used. A surprising example is meant to change the reader's mental model.

### Write procedures the reader can run exactly as written

When any part of the post asks the reader to do something:

- **Use a numbered list, one action per step.** Combine two tiny actions only when they happen in the same place.
- **Say where the reader is before saying what to do:** "In `train.py`, set `num_workers` to `8`." Put conditions first too: "If you train on a single GPU, skip this step."
- **Explain each command,** what it does and why, not just the command itself.
- **Everything must run exactly as written.** Don't abbreviate code with `# ... rest of loop`. Mark every placeholder clearly (`<your-dataset-path>`) and say what to replace it with.
- **Show the expected output after each meaningful step** as a checkpoint.
- **Name the failures readers will hit and what they mean.** For example, if the job dies with a shared-memory error after you raise the worker count, the container's `/dev/shm` is too small.
- **Include the step that finishes the procedure,** such as restarting the job or saving the config.
- **Avoid "simply", "just", and "easy".** If the reader is stuck, those words tell them they're the problem.
- **Use this structure for full tutorials:** a title naming the goal → what you'll build and why → specific prerequisites → `Step N — <verb phrase>` sections, each ending in a checkpoint → an end-to-end check → next steps.

### Choose visuals deliberately

- **Choose the format by the content:** a diagram for relationships (anything with more than two moving parts), a trace or timeline for timing, a table for exact comparisons, and selectable text for code, commands, and errors.
- **Never screenshot code or error messages.** Readers need to copy and search them.
- **Write the caption first, then make the figure.** The caption is the one sentence you want remembered. In the running example, that's "the GPU idles before each forward pass while the next batch decodes." Once you know that sentence, you know which part of the trace to crop and annotate.
- **Limit each figure to about one paragraph's worth of information.** If explaining it takes more than about five bullet points, split it. For a complex system, show the big picture first, then one figure per subsystem.
- **Direct attention.** Box the gap, add an arrow, highlight the one row that matters.
- **Write alt text that conveys the point.** "Trace" tells a screen-reader user nothing. "The GPU is idle for the first third of every step, waiting on the dataloader" tells them what you'd tell a sighted reader.
- **Use color sparingly and with enough contrast** for color-blind and low-vision readers. Avoid two-way arrows when direction matters.
- **If you make only one visual,** make it a diagram of your scenario.

## 6. Edit three times: reasoning, language, mechanics

Let the draft sit for at least an hour. Then make three separate passes. Each pass looks for a different kind of problem, and you'll miss things if you try to catch them all at once.

### Pass 1: reasoning

- Mark every point where you move from **observation** to **interpretation**. Is the observation actually shown?
- Put prerequisites **before** the step that needs them.
- Keep a failed attempt only if it rules out an explanation the reader might plausibly try.
- Check each section against your scope from step 2. Delete what doesn't serve it.
- Check that you say what the evidence **leaves open**, not just what it proves.

Then check the draft against Julia Evans's **patterns in confusing explanations**. Each one comes with a fix:

| Pattern | Fix |
| --- | --- |
| **Outdated assumptions** about what readers already know | Test the post on someone who doesn't know the topic. Experts share the same blind spots. |
| **Inconsistent assumptions**, simple in one paragraph and expert in the next | Write for one specific person. |
| **Strained analogies** stretched across many details | Keep each analogy to one idea, or use a light metaphor ("data flows from producer to consumer"). |
| **Playful illustrations on dry content** | Match the design to the tone of the explanation. |
| **Unrealistic examples** | Use a realistic task drawn from real code. |
| **Jargon that means nothing to the reader** | Cut it, or say concretely what it means in this case. |
| **Missing key information**, the one idea the rest depends on | Ask an expert reviewer what core idea is missing. |
| **Too many new concepts at once** | Introduce one at a time, each with something concrete to look at. |
| **Starting abstract** with a textbook definition | Start concrete: "Ever pressed Ctrl-C? You've sent a signal." |
| **Unsupported statements** | Prove them by showing what breaks without the thing. |
| **No examples** | Add a simple example the reader already recognizes. |
| **Explaining the wrong way without saying it's wrong** | Say up front that it's a mistake. Frame it as an experiment, a common misconception, or a mistake you made. |
| **"What" without "why"** | Give your reasons. A weak why beats no why. |

### Pass 2: language

- **Name who does what.** "The loader decodes the batch before the GPU finishes the step" makes the order visible. "The batch is decoded prior to step completion" hides it.
- **One idea per sentence.** When a clause starting with *which*, *because*, or *unless* introduces a new idea, give it its own sentence.
- **Turn lists hidden in sentences into real lists.** Use numbers when order matters and bullets when it doesn't.
- **Cut wordy phrases:**

  | Instead of | Write |
  | --- | --- |
  | causes the triggering of | triggers |
  | provides a detailed description of | describes |
  | at this point in time | now |
  | determine the location of | find |
  | is able to | can |
  | in order to | to |

- **Define each unfamiliar term where it first matters, then use one name per component.** Don't alternate between "loader", "input pipeline", and "data workers" for the same thing.
- **Prefer plain words to rare ones, and avoid idioms.** International readers and translation tools stumble on them.
- **Spell out your team's internal abbreviations.** The wider the audience, the more you have to explain.
- **Keep pronouns consistent.** Use "you" for anything the reader does ("Run the profiler"). Use "I" or "we" only to describe what you did ("We first suspected the model"). Never use "we" to mean "you", as in "Now we click Save".
- **Put code in `code font`:** commands, file names, flags, identifiers.

### Pass 3: mechanics

- **Read it aloud,** or run it through a screen reader. This catches missing subjects, sentences that run too long, and stacked qualifications.
- **Change how the draft looks.** Print it, or switch the font. A new view shows you errors you've learned to skip over.
- **Run the skeleton test again,** and re-check every code block, link, and number.
- **Check that every number matches everywhere it appears.** The conclusion has to agree with the body. The case study below shows how easily they drift.

## 7. Give a reviewer a task, then answer your opening question

### Ask for a task, not "any thoughts?"

"Any thoughts?" gets you "looks good." A concrete task gets you the first point where the post failed:

| Post type | Reviewer task |
| --- | --- |
| Tutorial | Run the instructions in a **fresh environment** using only the stated prerequisites, and note every point where you had to guess. |
| Explainer | Predict the second case before reading it, and point to the **first sentence where you had to guess**. |
| Design or performance post | Name **the detail you'd need** before applying this to your own system. |
| Investigation | Say which observation **convinced you** of the cause, and whether it convinced you for the right reason. |

Your reviewer doesn't need to be an expert to catch unclear writing. You need an expert only for the "missing key information" pattern. Expect one or two rounds.

If no reviewer is available, review the post as a persona. Write down a role, a goal, and what that person knows, then read the draft as them. For example: "Research engineer, wants to fix slow training this week, knows PyTorch, has never used a profiler." Do it for more than one persona.

### Land the ending

Return to the opening question and answer it with something the reader can act on, plus the conditions under which it holds:

- **Tutorial:** an end-to-end check that proves it works, plus where to go next.
- **Explainer:** the second case, which the reader can now predict.
- **Debugging post:** the first thing to check next time.
- **Design post:** the change in workload or constraints that would make you switch approaches.
- **Performance study:** where the result holds and where it stops holding.

*Running example ending:*

> If your trace shows a gap before every forward pass, time how long each step waits for its batch before touching the model. If that time is large, check worker count and decode cost first. Then confirm the fix by measuring the same wait time on the same workload, and check whether storage reads are now at their limit. This applies to any input pipeline that preprocesses on the host. It won't help if the gap comes from synchronization between GPUs instead.

Don't end with "In conclusion, data loading matters."

The final test for the whole post: **is this worth a busy engineer's time?**

## Case study: how *GPT, Fast* puts every experiment where it belongs

PyTorch's *GPT, Fast* post asks how fast a transformer can generate text using only native PyTorch. It's a model performance investigation, and it shows most of the steps above working together.

**It states its conditions up front.** Right after the introduction, the authors say they measure latency at batch size 1, on an A100-80GB power-limited to 330 W unless stated otherwise. Readers can immediately judge whether the results apply to their own setup.

**Its headings carry the results.** The skeleton alone tells the story:

1. Starting Point (25.5 tok/s)
2. Reducing CPU overhead through torch.compile and a static kv-cache (107.0 tok/s)
3. Alleviating memory bandwidth bottleneck through int8 weight-only quantization (157.4 tok/s)
4. Reframing the problem using speculative decoding
5. Reducing the size of the weights even more with int4 quantization and GPTQ (202.1 tok/s)
6. Combining everything together (244.7 tok/s)
7. Using Tensor Parallelism

**Each experiment has a reason to come next.** This is the move most worth borrowing. Every transition names the bottleneck the previous measurement revealed:

| From → to | What motivates the next experiment |
| --- | --- |
| Baseline → compile and static KV cache | A profiler trace shows the GPU waiting on the CPU to submit work. The fix is to hand the GPU more work at once. |
| Compile → int8 quantization | The authors measure how close the decoder gets to peak memory bandwidth. It's bandwidth-bound, so they shrink the bytes per parameter. |
| int8 → speculative decoding | To generate 100 tokens, the model loads its weights 100 times. They reframe the problem instead of tuning further. |
| int8 → int4 and GPTQ | If going from 16 to 8 bits helped, 4 bits should help more. Accuracy becomes the new concern, so they add GPTQ. |
| Single GPU → tensor parallelism | Every result so far used one GPU. |

**It credits results to exactly what changed.** The 107.0 tok/s comes from compilation *together with* the static KV cache, and the post claims nothing about either change alone.

**It includes a counterexample.** The uncompiled int8 path was *slower* than FP16. That one result tells the reader the execution path matters as much as the number format.

**It states its caveats precisely.** int8 shows no noticeable accuracy loss, while int4 does lose some accuracy, according to preliminary evaluations. Speculative decoding gains vary with the text being generated: about 2× on code and about 1.3× on general text. The post reports that range instead of only the best case.

**It's also useful for what it does differently from the advice above.** Code appears as screenshots, so readers can't copy it. Figures have no captions and only one-word alt text, so a skimmer looking at a chart doesn't learn what it shows. Speculative decoding is reported only as relative speedups, with no absolute tokens per second. And the conclusion's headline figure for the combined techniques (241 tok/s) doesn't match the 244.7 in the body, with nothing in the post explaining the difference. None of this makes the post less worth reading. These are just the gaps the editing passes above are designed to catch.

## Template and checklist

### A skeleton to copy

```markdown
# [The question, outcome, or surprising finding]

[The concrete situation and why it matters. State the payoff.
 For an investigation, give away the finding.]
[The reader's starting knowledge or setup, if it affects the answer.]

## [The example that makes the question concrete]
[The input, symptom, baseline, or desired behavior.]

## [The mechanism, action, or decision that matters]
[The decisive detail: code, trace, or comparison.]
[What the evidence shows, and what it leaves open.]

## [How the reader can check or apply the result]
[Expected output, a second case, or a decision rule.]
[The condition that would change your conclusion.]
```

For a tutorial, repeat the action and checkpoint for each meaningful step. For an investigation, repeat the hypothesis and observation only when new evidence changes the diagnosis.

### Before you publish

**Brief**
- [ ] One sentence: the reader and what they already know → a testable outcome
- [ ] Scope and non-scope written down
- [ ] Prerequisites specific, with versions, access, and time or cost

**Skeleton**
- [ ] Post type chosen, with an outline that follows the reader's question
- [ ] Stakes, an instructive wrong turn, and an arc
- [ ] Title and headings alone tell the story
- [ ] Opening is concrete and answers the essential question

**Evidence**
- [ ] Every major claim has evidence the reader can inspect, and the text interprets it
- [ ] The evidence answers the right question, and the post says what it leaves open
- [ ] Numbers are absolute, with units, workload, and hardware
- [ ] Examples come from real code
- [ ] Procedures run exactly as written, with expected output
- [ ] No code screenshots. Every figure has a takeaway caption and meaningful alt text.

**Editing and review**
- [ ] Reasoning, language, and mechanics passes done
- [ ] Numbers consistent across body and conclusion
- [ ] A reviewer completed a concrete task
- [ ] The ending answers the opening question, with the conditions where the answer holds

## Further reading

| When you need help with… | Read |
| --- | --- |
| Turning an experience into a story with stakes, assumptions, and evidence | Ifeanyi Otuonye, [How to Write Compelling Technical Blogs](https://builder.aws.com/content/3LKQ6wBD6IxjcnWmr4NZEL0MZFx/how-to-write-compelling-technical-blogs) (AWS Builder Center) |
| A compact structure for engineering stories | PostHog, [Writing blogs as an engineer](https://posthog.com/handbook/engineering/writing-blogs) |
| Learning technical writing systematically, with exercises | Google Technical Writing: [Audience](https://developers.google.com/tech-writing/one/audience) · [Documents](https://developers.google.com/tech-writing/one/documents) · [Short sentences](https://developers.google.com/tech-writing/one/short-sentences) · [Self-editing](https://developers.google.com/tech-writing/two/editing) · [Illustrations](https://developers.google.com/tech-writing/two/illustrations) |
| Fixing an explanation that loses people | Julia Evans, [Patterns in confusing explanations](https://jvns.ca/blog/confusing-explanations/) and [Write good examples by starting with real code](https://jvns.ca/blog/2021/07/08/writing-great-examples/) |
| Finding a topic you'll actually finish | Simon Willison, [What to blog about](https://simonwillison.net/2022/Nov/6/what-to-blog-about/) |
| Writing a tutorial someone can follow | DigitalOcean, [Technical Writing Guidelines](https://www.digitalocean.com/community/tutorials/digitalocean-s-technical-writing-guidelines) · Microsoft, [Writing step-by-step instructions](https://learn.microsoft.com/en-us/style-guide/procedures-instructions/writing-step-by-step-instructions) |
| Engineering-blog formats in depth: bug hunts, rewrites, "how we built it" | Piotr Sarna & Cynthia Dunlop, [Writing for Developers](https://www.manning.com/books/writing-for-developers) ([sample chapter](https://livebook.manning.com/book/writing-for-developers/chapter-1/)) |
| A performance write-up to study | PyTorch, [Accelerating Generative AI with PyTorch II: GPT, Fast](https://pytorch.org/blog/accelerating-generative-ai-2/) |
