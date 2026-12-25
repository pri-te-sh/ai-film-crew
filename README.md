<p align="center">
  <img src="assets/hero.svg" alt="AI film crew. Six round views along one line, zooming from a mountain forest at 900 metres down to a living moss cell at 20 micrometres." width="100%">
</p>

<p align="center">
  <a href="#how-the-crew-works">How it works</a> ·
  <a href="#experiment-1-from-a-forest-to-a-living-cell">The first film</a> ·
  <a href="#what-i-have-learned-so-far">Findings</a> ·
  <a href="#results">Results</a> ·
  <a href="#my-conclusion">Conclusion</a> ·
  <a href="#whats-in-this-repository">What's here</a>
</p>

# AI film crew

**What happens when a frontier model only directs, and a smaller or less advanced model does the building? How close does the result get to what the frontier model builds by itself?**

I already know that a coordinator and its workers can work together. The question here is what the best model is worth as a director. So I had the same film made three ways and compared them:

- **Claude Opus 5.6 builds it all itself.** This is the film to compare against.
- **Claude Opus 5.6 directs, Gemini Neon builds.**
- **Claude Opus 5.6 directs, DeepSeek V4.1 Flash builds.** This is a smaller and much cheaper model.

**This is an experiment. I'm an enthusiast and I did it just for fun.** It isn't a product or a research paper, I was only curious to see what happens.

Here is the setup. As the director, **Claude Opus 5.6** leaves the scene code to the worker. It turns the idea into precise jobs, looks at every picture that comes back and sends notes. It also did some [finishing work](#what-it-was-like), such as tuning the light and joining the frames. The **workers** write the code. Gemini Neon works through **Google Antigravity**. DeepSeek V4.1 Flash works inside the **DeepSeek Harness** and runs on **Ollama's cloud**. **Google Colab** does the rendering on a rented GPU.

Nothing on screen comes from a video or image generator. The workers write Blender code, and that code builds and films everything.

**The original idea is Claude's.** My film follows [a zoom from a redwood forest down to the atoms](https://x.com/claudeai/status/2135097194029949001) that Claude Opus 5.6 built with code and Anthropic posted on 21 December 2026. All credit for the concept goes to them.

> **Status, 24 December 2026:** three versions of the first film are finished. You can [download them](#results) and compare. My favourite is [Version A](#the-verdict), by Gemini Neon. Version C, by DeepSeek, is the weakest of the three, and still an amazing result for a smaller, cheaper model. So with Claude directing, one film came out ahead of the one Claude built itself, and one came out behind. Without a coordinator, both models had only given me hideous results. More in [my conclusion](#my-conclusion).

<p align="center">
  <a href="https://github.com/pri-te-sh/ai-film-crew/releases/tag/forest-to-cell"><img src="assets/three-films.webp" alt="All three films playing side by side, sped up. Each falls from a misty mountain forest to a mossy log, into one moss leaf and on into a living cell." width="100%"></a>
</p>
<p align="center"><sub>All three films side by side, each squeezed into ten seconds. Every tree, leaf and cell is made by code. <a href="#results">Play them at normal speed</a>.</sub></p>

## How the crew works

<p align="center">
  <img src="assets/crew-juggler.svg" alt="Animation: a small fir tree in football boots and a captain's armband juggles eight footballs labelled Claude, DeepSeek V4.1 Flash, Colab, Antigravity, Ollama Cloud, Blender, DeepSeek Harness and Gemini." width="560">
</p>
<p align="center"><sub>The coordinator's job, more or less.</sub></p>

```mermaid
flowchart TB
    P["<b>Me</b><br/>I set the goal, approve renders, judge the film"]
    C["<b>Claude Opus 5.6, coordinator</b><br/>writes the jobs, reviews every picture"]
    W1["<b>Claude Opus 5.6, on its own</b><br/>builds the film to compare against"]
    W2["<b>Antigravity, worker</b><br/>writes Blender code<br/>Gemini Neon now, other models as needed"]
    W3["<b>DeepSeek Harness, worker</b><br/>writes Blender code<br/>with DeepSeek V4.1 Flash"]
    O["<b>Ollama Cloud</b><br/>runs the DeepSeek V4.1 Flash model"]
    G["<b>Google Colab GPU</b><br/>runs Blender, returns stills and logs"]
    D["<b>Local dashboard</b><br/>watch the Antigravity and DeepSeek workers, message them"]

    P --> C
    C -- "the same brief" --> W1
    C -- "one job at a time" --> W2
    C -- "one job at a time" --> W3
    W1 -- code --> G
    W2 -- code --> G
    W3 -- code --> G
    O <-- "model calls" --> W3
    G -- "pictures to review" --> C
    P -.-> D
    D -.-> W2
    D -.-> W3
```

Three habits hold it together:

- **Workers don't mark their own homework.** The coordinator opens the full-size stills and compares them with the brief before the next job goes out.
- **Workers write, Colab renders.** A worker finishes a job by leaving a script. The script runs on the GPU, and the pictures and logs come back.
- **I can step in at any time.** The dashboard shows what each Antigravity and DeepSeek worker is doing, and a message I type there reaches the worker directly.

## Experiment 1: from a forest to a living cell

The film is one unbroken camera move of 40 to 46 seconds. It starts high over a mountain forest at dawn, falls between the trees to a mossy log, goes on into the moss, and comes to rest inside a single living cell 20 micrometres away. There are no cuts. The full [brief](BRIEF.md) covers the look, the biology and the rules.

**Credit where it's due:** the idea comes from [Anthropic's example film](https://x.com/claudeai/status/2135097194029949001), in which Claude Opus 5.6 used code to build one continuous zoom from a redwood forest down to the atoms. Claude measured that film's pacing, brightness and golden light and used the numbers as targets, for Versions A and B partway through and for Version C from the start. My three versions take their own route and stop at the cell. All their code was written for this project, and they use none of the original footage.

Version B is the one to compare against: Claude Opus 5.6 building the film itself. A and C show what the same model gets out of another model by directing it. A and B were made side by side from the same brief. C came after them, with a brief of its own:

| | Version A | Version B | Version C |
|---|---|---|---|
| **Who writes the code** | Gemini Neon, through the Antigravity CLI | Claude Opus 5.6 | DeepSeek V4.1 Flash, through the DeepSeek Harness and Ollama's cloud |
| **Who directs** | Claude Opus 5.6, with asset specs and review notes | Nobody else. Claude Opus 5.6 reviews its own work | Claude Opus 5.6, with measured targets and review notes |
| **Can see the other versions** | No | No | No |
| **Rendering** | Colab G4, shared with B | The same Colab G4 | A Colab G4, shared with other work |
| **The code** | [`gemini/`](films/forest-to-cell/gemini/) | [`claude/`](films/forest-to-cell/claude/) | [`deepseek/`](films/forest-to-cell/deepseek/) |

**This is not a clean benchmark.** Versions A and C get a coordinator's notes and Version B doesn't. The brief changed along the way, the films shared a GPU, and I'm the only judge. **Version C also had a head start:** [its brief](films/forest-to-cell/deepseek/BRIEF.md) already held the pacing, the light targets and the lessons that the first two films had to find for themselves. Read it as one try at the question, not a ranking of models.

## What I have learned so far

### Ask for a branch, not a forest

The first message to Gemini Neon asked for a lot at once: the camera path, three sets, six stills and a preview. The valley was promising, but the trees looked like folded paper.

The next message opened with something much smaller: build **one branch**, alone, on a plain background, and get that right before touching a tree. About three minutes later it had this.

<p align="center">
  <img src="assets/folded-paper-to-bough.jpg" alt="Left, a forest whose leaves look like folded cards. Right, a single conifer branch with thin separate needles on a grey background." width="100%">
</p>
<p align="center"><sub>Left: trees after the first, broad request. Right: the single branch, after the smaller one. Same model.</sub></p>

The second message also said what was wrong and gave measurements, so the smaller job doesn't get all the credit. It did change how the crew works, though: every asset now gets its own message, with real measurements, a close-up test and a pass check. You can read [the exact messages](prompts/) and [the asset specs](prompts/asset-specs.md).

### Be specific and deliberate

I saw the same thing with both models: the first try at something was very basic. It only became what I wanted when Claude's messages got more specific and more deliberate.

- **Gemini Neon** got a broad request first and made trees out of folded cards. The next message said how a real branch grows, how long the needles are and how wide a leaf may be. The branch that came back looked real.
- **DeepSeek** was asked for a single branch from the start, with sizes, and [the first one](films/forest-to-cell/deepseek/log/stills/round1-branch.jpg) still looked like a thorn bush. Claude's [next message](films/forest-to-cell/deepseek/coordinator/messages/f2.txt) asked for about eight times more needles, and gave the gap between them, three levels of twigs and how much of the branch the green should cover. [The second one](films/forest-to-cell/deepseek/log/stills/round2-branch.jpg) looked like real fir.

So asking for a small thing isn't enough. You also have to say exactly what makes it look real.

<p align="center">
  <img src="assets/first-tries.jpg" alt="Four pairs of pictures, first try on the left and finished film on the right. Gemini Neon: a thin orange-brown forest with white trees becomes a dense green one, and a nearly black forest floor with a smooth log becomes a sunlit one with ferns. DeepSeek: a dark pit of moss becomes bright, leafy moss, and a leaf that looks like gravel becomes clear cells with walls." width="100%">
</p>
<p align="center"><sub>Left: the first pictures each model made of that part. Right: the finished film from the same distance. Even the first tries had Claude's brief to work from, and Claude also did some finishing work on the light in the final films.</sub></p>

### The same two shots, three rounds

<p align="center">
  <img src="assets/three-rounds.jpg" alt="Three rows of two pictures. Top: paper-like trees and a smooth dark log. Middle: realistic conifers and moss, but very dark. Bottom: the same trees and moss in bright morning light." width="100%">
</p>
<p align="center"><sub>Version A, work in progress. Top: first round. Middle: after the branch job and review notes. Bottom: after a job about light and nothing else. The top two rows are quick 32-sample tests made on a laptop, and the bottom row is 256 samples on the Colab G4.</sub></p>

The last row is still too bright and the ground is too bare. Those were the next notes.

### Send numbers, not adjectives

Gemini Neon couldn't watch the film it had to match, so Claude measured it: how far away the camera is at each second, and how bright the shadows, middle tones and highlights are. Later jobs carried those numbers as targets, along with a small script the worker could run to check itself. That worked better than notes like "brighter and airier".

### Check the frames in order

Stills can all look good while the film still jumps. Comparing each frame with the one before it turned up three faults in Version B that no single picture had shown: sunlit air that switched on in one step, a tiny hole in every cell that showed up as a black dot, and a colour step as the camera passed through the film over the cell. About 90 frames were rendered again.

### Two films can share one GPU

Colab doesn't always have the GPU you ask for, so once I had a G4 I kept it and let both films use it. A [small queue](render/queue/) hands out six render slots. Each film can always have three, and can borrow the rest when the other one isn't waiting.

### Watching the workers matters

<p align="center">
  <img src="assets/dashboard.jpg" alt="The dashboard. A list of threads on the left, and on the right a grid of test renders from the forest film." width="100%">
</p>

An agent that works for twenty minutes in silence is hard to trust and harder to steer. So there is a small [local dashboard](dashboard/) that lists every Antigravity and DeepSeek thread, subagents included, shows what each one is doing and the pictures it has made, and lets you write to it. The coordinator checks for those messages before it sends the next job.

## Results

All three films at normal speed. Version B is six seconds shorter, so it waits on its last frame.

https://github.com/user-attachments/assets/a9a65887-b6c1-47ab-9cd8-9a16b9248642

| | Version A: Gemini Neon, directed by Claude | Version B: Claude | Version C: DeepSeek, directed by Claude |
|---|---|---|---|
| **Finished film** | [1080p, 84 MB](https://github.com/pri-te-sh/ai-film-crew/releases/download/forest-to-cell/forest_to_cell_gemini_1080p.mp4) · [smaller, 18 MB](https://github.com/pri-te-sh/ai-film-crew/releases/download/forest-to-cell/forest_to_cell_gemini_small.mp4) | [1080p, 98 MB](https://github.com/pri-te-sh/ai-film-crew/releases/download/forest-to-cell/forest_to_cell_claude_1080p.mp4) · [smaller, 19 MB](https://github.com/pri-te-sh/ai-film-crew/releases/download/forest-to-cell/forest_to_cell_claude_small.mp4) | [1080p, 118 MB](https://github.com/pri-te-sh/ai-film-crew/releases/download/forest-to-cell/forest_to_cell_deepseek_1080p.mp4) · [smaller, 17 MB](https://github.com/pri-te-sh/ai-film-crew/releases/download/forest-to-cell/forest_to_cell_deepseek_small.mp4) |
| **Length** | 46 s, 1,104 frames, no sound | 40 s, 960 frames, no sound | 46 s, 1,104 frames, no sound |
| **Camera distance** | 900 m to 20 µm | 620 m to 20 µm | 900 m to 20 µm |
| **How it holds together** | Three sets, joined by two short crossfades | One world, no crossfades | Three sets. One join is hidden in morning mist, the other is a short crossfade on the leaf |
| **Jumps or repeated frames** | None found | None found | None found |
| **Rounds of work** | 22 jobs from Claude, across two Gemini conversations | 4 rounds of stills, reviewed by Claude itself | 47 turns, across three DeepSeek conversations |
| **Start to finished film** | About 10 h 40 min, of which Gemini was working for about 3 h 45 min | Just under 10 h, about 7 of them the final render | About 7 h 40 min, of which DeepSeek was working for about 5 h 25 min, partly side by side. Includes a 30 min wait at a usage limit |
| **Final render, logged worker time** | About 46 hours | About 22 hours, repeats included | About 3 hours on the clock. I have no worker total |
| **Scene code** | About 750 KB of Python, checking scripts included | About 90 KB of Python | About 1.15 MB of Python, checking scripts included |
| **My verdict** | The favourite: punchier colours, and a cell that doesn't look mechanical | The better forest: very consistent lighting and objects | The weakest of the three, and still a really good job for a smaller, cheaper model. Its trees in the dive look a little better than Version A's |

Up to six workers rendered at once on one card, so worker hours are much longer than hours on the clock. The films also slowed each other down, which makes the render times a rough guide only. Together A and B used about 103 Colab units. I didn't measure the split, and I have no figure for C.

<p align="center">
  <img src="assets/side-by-side.jpg" alt="Seven rows of three frames, Version A on the left, Version B in the middle and Version C on the right: the valley, the treetops, the forest floor, the mossy log, the moss leaf, the cells and the inside of one cell." width="100%">
</p>
<p align="center"><sub>Matching moments from the three finished films. Left: Version A. Middle: Version B. Right: Version C.</sub></p>

### The verdict

I prefer **Version A, Gemini Neon directed by Claude**. The colours are punchier all the way through, and the cell structure doesn't look very mechanical.

Version B, Claude's own, did the forest really well. Its lighting and its objects stay consistent, especially among the trees.

Version C, by DeepSeek V4.1 Flash, is the weakest of the three. It lacks definition and looks a little artificial, though not too much, and the other two are clearly more refined. It does have a win: in the dive into the forest, its trees look a little better than Version A's.

It is still an impressive result. Claude and Gemini are huge models, while DeepSeek V4.1 Flash is a relatively smaller one and a lot cheaper. For the tokens spent, Claude got a really good film out of it, and I think more passes could make it better still.

### What still looks off

These are Claude's notes, not part of my verdict. In Version A, the treetops in the dive look stiff, like a model set, and the strip of sun on the forest floor has a hard, straight edge. Version A's forest frames also had a clean-up pass after rendering to calm some shimmer. In Version B, the opening is hazy and low in contrast, a pale speckled patch crosses the leaf near the 30-second mark, and the green chloroplasts look smooth and flat at the end. In Version C, the trees look clipped and solid, the forest floor is bare, and the light splits into a warm half and a cold blue half. The picture goes nearly blank in the mist for about half a second, the leaf we land on looks like a cut-out, and the cells are neat enough to be a diagram.

## What it was like

**Claude on its own.** Claude wrote the code, looked at its own test pictures and decided what to fix. It built the whole journey as one connected world early on, then spent four rounds of stills on things like shiny ferns, dark moss and cell walls that looked like plastic. It needed little steering. My requests were mostly about where to render, matching the film that inspired it, and skipping the preview to go straight to the final film. The late surprises were small faults between frames, which only showed up once the full render was running.

**Gemini Neon, through Antigravity.** Gemini Neon wrote the scene code, and Claude looked at the renders and wrote the next job. The first big request produced folded-paper trees and a nearly black forest floor. Smaller jobs changed that: one branch, then the light, then the ground, then the moss, the leaf and the cell. Each came with real measurements and a check to pass. It took 22 jobs, and Claude also tuned the final light, calmed some shimmer and joined the frames. The forest, the moss and the cell are still built by Gemini Neon's own code.

**DeepSeek V4.1 Flash, through the DeepSeek Harness.** Three long conversations ran in the harness, with the model on Ollama's cloud and web access switched off. One had the camera and forest, one the moss, one the leaf and cell. DeepSeek takes correction well. Its first fir branch looked like a thorn bush, and one round of notes turned it into a believable fir. It fixed its own crashes quickly, often within a few minutes. Its weak spot was judging a picture. It built what the words said, and its own checks could all pass while a tree floated in the air. So it needed exact numbers, and someone to look. The hardest part was the light in the dive between the trees, which took about a dozen rounds. Four of those treated symptoms, until Claude asked for three variants side by side and the cause showed at a glance: 522 trees had been told not to cast shadows.

DeepSeek wrote all the scene code. Claude made small fixes in the job scripts, smoothed the last part of the brightness curve and put the film together. About 98% of what DeepSeek read came from the cache, because each conversation was kept going from start to finish.

<p align="center">
  <img src="assets/deepseek-rounds.jpg" alt="Four pairs of pictures. A bare thorny branch becomes a full fir branch. A nearly black view between treetops becomes a sunlit one. A floating block of moss becomes a log on a forest floor. A cell with jagged strands becomes a softer, glowing one." width="100%">
</p>
<p align="center"><sub>Version C, early rounds on the left and later ones on the right. The <a href="films/forest-to-cell/deepseek/log/">running log</a> has every round, failures included.</sub></p>

## My conclusion

**A frontier model can be worth as much directing as it is building. With Claude Opus 5.6 directing, Gemini Neon made the film I like best, ahead of the one Claude Opus 5.6 built itself.**

The game changer is Claude Opus 5.6. It is really amazing at 3D work, and not only when it builds things itself. It also gets amazing results out of weaker models.

I have let Gemini Neon and DeepSeek work alone in the past, without a coordinator. The results were hideous, and nothing like the films here.

That doesn't mean Gemini Neon isn't capable. It is a capable model, and the finished film shows it. What it needed was a bit more guidance: someone to break the work into small pieces, look hard at every picture, and say exactly what to fix next. Claude Opus 5.6 did that job, and the result went from paper trees to a finished 46-second film in under eleven hours.

So before deciding that a model can't do something, it may be worth trying a better director.

Direction didn't close the whole gap for the smallest model. DeepSeek V4.1 Flash is smaller and much cheaper, and its film is the weakest of the three, clearly less refined than the one Claude built itself. With Claude directing, it still got all the way from the valley to the inside of a cell, and for a model that size I find the result amazing. I think more passes would improve it further, but I haven't tried.

This is one film idea, one team and only my taste, so treat it as my experience and not as proof. I deleted my earlier tries without a coordinator, so I can't show them. The closest I have is [each model's first try in this project](#be-specific-and-deliberate), and even those had Claude's brief to work from.

## What's in this repository

| Path | What it is |
|---|---|
| [`BRIEF.md`](BRIEF.md) | The film brief |
| [`films/forest-to-cell/`](films/forest-to-cell/) | The final code of all three versions, how to render them, plus DeepSeek's log, its harness setup and every message Claude sent it |
| [`prompts/`](prompts/) | The first four messages the coordinator sent to Gemini Neon, and what came back |
| [`render/`](render/) | Blender on Colab: setup, job runner, the shared render queue, and a small GPU benchmark |
| [`dashboard/`](dashboard/) | The local page for watching and messaging Antigravity and DeepSeek workers (macOS, Python standard library only) |

The films themselves are on the [release page](https://github.com/pri-te-sh/ai-film-crew/releases/tag/forest-to-cell), because they are too big to keep with the code.

## Try the pattern yourself

You need a coordinator that can run commands and look at images (I use Claude Code), a worker, and somewhere to run Blender. For the worker I use the Antigravity CLI, or the DeepSeek Harness with the Ollama app signed in to its cloud.

1. **Write a brief** with measurements in it. "Moss leaf, 3 to 5 mm long" gets further than "realistic moss".
2. **Give the worker one asset**, a close test picture to produce, and a check it has to pass:

   ```bash
   agy --mode accept-edits --model gemini-4-neon-high --add-dir "$PWD" -p "$(cat job.md)"
   ```

   The same step with DeepSeek V4.1 Flash, using my [settings file and script](films/forest-to-cell/deepseek/coordinator/) copied into your job folder:

   ```bash
   coordinator/run.sh first-job job.md
   ```

3. **Render its script** on a GPU. [`render/`](render/) has what I use on Colab.
4. **Look at the full-size picture**, write down what looks fake with the worst thing first, and send that back to the same conversation.

Give workers a permission list that covers the job folder and nothing else. They run commands on your machine.

## Credits and small print

**Original film and concept:** [Claude's forest-to-atoms zoom](https://x.com/claudeai/status/2135097194029949001), built by Claude Opus 5.6 and posted by Anthropic. It belongs to them, and I only link to it.

Made with [Claude](https://claude.com), [Google Antigravity](https://antigravity.google), [DeepSeek](https://www.deepseek.com), [Ollama](https://ollama.com), [Blender](https://www.blender.org) and [Google Colab](https://colab.research.google.com).

This is a personal project, made for fun. It is not affiliated with, sponsored by or endorsed by Anthropic, Google, DeepSeek, Ollama or the Blender Foundation. Product names belong to their owners.

Everything in this repository, including the code, pictures, brief and prompts, is under the [MIT licence](LICENSE), and so are the films on the [release page](https://github.com/pri-te-sh/ai-film-crew/releases/tag/forest-to-cell): use it however you like, and keep the copyright notice. That doesn't cover things I only link to, such as Anthropic's video, or other companies' names.
