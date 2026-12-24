<p align="center">
  <img src="assets/hero.svg" alt="AI film crew. Six round views along one line, zooming from a mountain forest at 900 metres down to a living moss cell at 20 micrometres." width="100%">
</p>

<p align="center">
  <a href="#how-the-crew-works">How it works</a> ·
  <a href="#experiment-1-from-a-forest-to-a-living-cell">The first film</a> ·
  <a href="#what-we-have-learned-so-far">Findings</a> ·
  <a href="#results">Results</a> ·
  <a href="#whats-in-this-repository">What's here</a>
</p>

# AI film crew

Can several AI models work together like a small film crew, with one directing and the others building?

**This is an experiment, done just for fun by an enthusiast.** It isn't a product or a research paper, only a curious person seeing what happens.

Here is the setup. **Claude Opus is the coordinator.** It turns an idea into precise jobs, hands them out, looks at every picture that comes back and sends notes. The **workers** write the code. One kind of worker is Claude itself. The other is **Google Antigravity**, used as a whole, so a job can go to whichever of its models suits it. **Google Colab** does the rendering on a rented GPU.

Nothing on screen comes from a video or image generator. The workers write Blender code, and that code builds and films everything.

> **Status, 24 December 2026:** day one. Both versions of the first film are being built and neither is finished. There are no results yet, and we are not guessing at a winner.

## How the crew works

<p align="center">
  <img src="assets/juggler.svg" alt="Animation: a small fir tree in football boots and a captain's armband juggles five footballs labelled Claude, Gemini, Colab, Blender and Antigravity." width="560">
</p>
<p align="center"><sub>The coordinator's job, more or less.</sub></p>

```mermaid
flowchart TB
    P["<b>A person</b><br/>has the idea, approves renders, judges the film"]
    C["<b>Claude Opus, coordinator</b><br/>writes the jobs, reviews every picture"]
    W1["<b>Claude, worker</b><br/>writes Blender code"]
    W2["<b>Antigravity, worker</b><br/>writes Blender code<br/>Gemini Neon now, other models as needed"]
    G["<b>Google Colab GPU</b><br/>runs Blender, returns stills and logs"]
    D["<b>Local dashboard</b><br/>watch the Antigravity workers, message them"]

    P --> C
    C -- "one job at a time" --> W1
    C -- "one job at a time" --> W2
    W1 -- code --> G
    W2 -- code --> G
    G -- "pictures to review" --> C
    P -.-> D
    D -.-> W2
```

Three habits hold it together:

- **Workers don't mark their own homework.** The coordinator opens the full-size stills and compares them with the brief before the next job goes out.
- **Workers write, Colab renders.** A worker finishes a job by leaving a script. The script runs on the GPU, and the pictures and logs come back.
- **The person can step in at any time.** The dashboard shows what each Antigravity worker is doing, and a message typed there reaches the worker directly.

## Experiment 1: from a forest to a living cell

The film is one unbroken camera move of about 40 seconds. It starts 900 metres above a mountain forest at dawn, falls between the trees to a mossy log, goes on into the moss, and comes to rest inside a single living cell 20 micrometres away. There are no cuts. The full [brief](BRIEF.md) covers the look, the biology and the rules.

The idea comes from [a zoom that Anthropic posted](https://x.com/claudeai/status/2135097194029949001), from a redwood forest down to atoms. Ours has a different route and a different ending, and it uses none of that footage.

We are making the film twice from the same brief:

| | Version A | Version B |
|---|---|---|
| **Who writes the code** | Gemini Neon, through the Antigravity CLI | Claude |
| **Who directs** | Claude Opus, with asset specs and review notes | Claude directs itself |
| **Can see the other version** | No | No |
| **Rendering** | Colab G4 | Colab G4, taking turns with A |
| **Where it stands** | Forest, light and moss in progress | Code being written, no pictures yet |

**This is not a clean benchmark.** Version A gets a coordinator's notes and Version B doesn't. The brief also changed during the first hour, and one person will judge the outcome. Read it as a story about ways of working, not a ranking of models.

## What we have learned so far

### Ask for a branch, not a forest

The first message to Gemini Neon asked for a lot at once: the camera path, three sets, six stills and a preview. The valley was promising, but the trees looked like folded paper.

The next message opened with something much smaller: build **one branch**, alone, on a plain background, and get that right before touching a tree. About three minutes later it had this.

<p align="center">
  <img src="assets/folded-paper-to-bough.jpg" alt="Left, a forest whose leaves look like folded cards. Right, a single conifer branch with thin separate needles on a grey background." width="100%">
</p>
<p align="center"><sub>Left: trees after the first, broad request. Right: the single branch, after the smaller one. Same model.</sub></p>

The second message also said what was wrong and gave measurements, so the smaller job doesn't get all the credit. It did change how we work, though: every asset now gets its own message, with real measurements, a close-up test and a pass check. You can read [the exact messages](prompts/) and [the asset specs](prompts/asset-specs.md).

### The same two shots, three rounds

<p align="center">
  <img src="assets/three-rounds.jpg" alt="Three rows of two pictures. Top: paper-like trees and a smooth dark log. Middle: realistic conifers and moss, but very dark. Bottom: the same trees and moss in bright morning light." width="100%">
</p>
<p align="center"><sub>Version A, work in progress. Top: first round. Middle: after the branch job and review notes. Bottom: after a job about light and nothing else. The top two rows are quick 32-sample tests made on a laptop, and the bottom row is 256 samples on the Colab G4.</sub></p>

The last row is still too bright and the ground is too bare. Those were the next notes.

### Watching the workers matters

<p align="center">
  <img src="assets/dashboard.jpg" alt="The dashboard. A list of threads on the left, and on the right a grid of test renders from the forest film." width="100%">
</p>

An agent that works for twenty minutes in silence is hard to trust and harder to steer. So there is a small [local dashboard](dashboard/) that lists every Antigravity thread and subagent, shows what each one is doing and the pictures it has made, and lets you write to it. The coordinator checks for those messages before it sends the next job.

## Results

*Both films and the comparison will go here when they are finished.*

| | Version A: Gemini Neon, directed by Claude | Version B: Claude |
|---|---|---|
| Finished film | *not yet* | *not yet* |
| Smoothness of the camera move | *not yet* | *not yet* |
| Realism: forest, moss, cell | *not yet* | *not yet* |
| Rounds of review | *not yet* | *not yet* |
| Working time | *not yet* | *not yet* |
| GPU time | *not yet* | *not yet* |

## What's in this repository

| Path | What it is |
|---|---|
| [`BRIEF.md`](BRIEF.md) | The film brief |
| [`prompts/`](prompts/) | The messages the coordinator sent to Gemini Neon, and what came back |
| [`render/`](render/) | Blender on Colab: setup, job runner, and a small GPU benchmark |
| [`dashboard/`](dashboard/) | The local page for watching and messaging Antigravity workers (macOS, Python standard library only) |

The code for the films isn't here yet, because both versions are still changing.

## Try the pattern yourself

You need a coordinator that can run commands and look at images (we use Claude Code), the Antigravity CLI, and somewhere to run Blender.

1. **Write a brief** with measurements in it. "Moss leaf, 3 to 5 mm long" gets further than "realistic moss".
2. **Give the worker one asset**, a close test picture to produce, and a check it has to pass:

   ```bash
   agy --mode accept-edits --model gemini-4-neon-high --add-dir "$PWD" -p "$(cat job.md)"
   ```

3. **Render its script** on a GPU. [`render/`](render/) has what we use on Colab.
4. **Look at the full-size picture**, write down what looks fake with the worst thing first, and send that back to the same conversation.

Give workers a permission list that covers the job folder and nothing else. They run commands on your machine.

## Credits and small print

Made with [Claude](https://claude.com), [Google Antigravity](https://antigravity.google), [Blender](https://www.blender.org) and [Google Colab](https://colab.research.google.com).

This is a personal project, made for fun. It is not affiliated with, sponsored by or endorsed by Anthropic, Google or the Blender Foundation. Product names belong to their owners.

Everything in this repository, including the code, pictures, brief and prompts, is under the [MIT licence](LICENSE): use it however you like, and keep the copyright notice. That doesn't cover things we only link to, such as Anthropic's video, or other companies' names.
