# Held-out evaluation clips: Square and Square + Circle

50 animated samples cover all five environments: ten per environment, with **Square** and
**Square + Circle** featured first. The fixed green reference is hidden in every visualization.
Each clip keeps its **start state in a blue frame** and **stop state in a red frame**
visible beside the motion. Stop means the observed final state at 2.5 seconds, not an
assigned goal. Within each scene, the blue disk is the agent and gray shapes are objects.

## What the motion represents

- **Start:** the simulator loads the segment's saved agent position/velocity and object poses,
  using the same preparation as prediction-loss evaluation.
- **Motion:** replay of 25 saved actions at 10 Hz (2.5 simulated seconds), with short endpoint
  holds for readability. No trained exploration policy chooses these actions during rendering.
- **Goal:** these held-out motion clips have **no assigned goal**. Their future frames are
  prediction targets. The separate planning-success evaluation uses start/goal state pairs;
  these animations do not show those planning trials.

Hiding the background reference affects display only. State sequences, contacts, and kicks
were checked against replays with the original reference visible and are identical.

[Download all 50 GIFs and the local HTML gallery](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/heldout_samples.zip?raw=true) · [Manifest](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/manifest.json) · [All media](https://github.com/stevolopolis/curiosity/tree/1628ad545fa164c0092de5606926bd48847d9ae0)

Extract the ZIP and open `index.html` to browse the gallery. Each sample below also links to its individual GIF.

## Featured: Square

One square isolates agent motion, object translation, and object rotation. Inspect when the
agent moves alone versus when contact changes the square's motion; these are different kinds
of transitions even though both contribute to whole-scene prediction error.

The ten displayed clips contain **185 contact steps out of 250 (74%)**. Every displayed clip
has contact, ranging from **7 to 25 steps**. These samples come from the released square
validation trajectories used by this repository, as documented in its environment configuration.

![Square: ten held-out clips, fixed reference hidden](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_overview.gif?raw=true)

[Environment configuration](https://github.com/stevolopolis/curiosity/blob/fb5df4eef779edb7ac00dc7ec835bbb942349dba/conf/online/environment/square.yaml) · [Held-out source data](https://github.com/stevolopolis/curiosity/blob/fb5df4eef779edb7ac00dc7ec835bbb942349dba/conf/online/environment/square.heldout.json)

| Clip | Stage | Source index | Contact steps / 25 | Kicks |
|---|---:|---:|---:|---:|
| [Sample 01](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square/sample_01.gif?raw=true) | 0 | 70 | 25 | 0 |
| [Sample 02](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square/sample_02.gif?raw=true) | 0 | 86 | 15 | 0 |
| [Sample 03](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square/sample_03.gif?raw=true) | 0 | 95 | 7 | 0 |
| [Sample 04](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square/sample_04.gif?raw=true) | 0 | 0 | 20 | 0 |
| [Sample 05](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square/sample_05.gif?raw=true) | 0 | 90 | 14 | 0 |
| [Sample 06](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square/sample_06.gif?raw=true) | 0 | 64 | 23 | 0 |
| [Sample 07](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square/sample_07.gif?raw=true) | 0 | 4 | 22 | 0 |
| [Sample 08](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square/sample_08.gif?raw=true) | 0 | 89 | 24 | 0 |
| [Sample 09](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square/sample_09.gif?raw=true) | 0 | 26 | 17 | 0 |
| [Sample 10](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square/sample_10.gif?raw=true) | 0 | 27 | 18 | 0 |

## Featured: Square + Circle

This environment introduces a second object with different geometry. Inspect which object
is contacted, how that object moves, and what happens to the other object. A whole-image
prediction score can combine agent motion with the two objects' motion, so these clips are
useful for examining what the prediction task contains.

The ten displayed clips contain **120 contact steps out of 250 (48%)**, with **4–18 contact
steps per clip**. These segments were collected by the repository's scripted contact policy
from randomized scenes, after its warm-up. The Square and Square + Circle samples therefore
have different collection histories; the percentages describe only these ten clips per world,
not trained-policy performance or a matched comparison of environment difficulty.

![Square + circle: ten held-out clips, fixed reference hidden](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle_overview.gif?raw=true)

[Environment configuration](https://github.com/stevolopolis/curiosity/blob/fb5df4eef779edb7ac00dc7ec835bbb942349dba/conf/online/environment/square_circle.yaml) · [Held-out source data](https://github.com/stevolopolis/curiosity/blob/fb5df4eef779edb7ac00dc7ec835bbb942349dba/conf/online/environment/square_circle.heldout.json)

| Clip | Stage | Source index | Contact steps / 25 | Kicks |
|---|---:|---:|---:|---:|
| [Sample 01](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle/sample_01.gif?raw=true) | 0 | 90 | 13 | 0 |
| [Sample 02](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle/sample_02.gif?raw=true) | 0 | 64 | 13 | 0 |
| [Sample 03](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle/sample_03.gif?raw=true) | 0 | 71 | 7 | 0 |
| [Sample 04](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle/sample_04.gif?raw=true) | 0 | 50 | 4 | 0 |
| [Sample 05](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle/sample_05.gif?raw=true) | 0 | 13 | 14 | 0 |
| [Sample 06](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle/sample_06.gif?raw=true) | 0 | 34 | 13 | 0 |
| [Sample 07](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle/sample_07.gif?raw=true) | 0 | 33 | 11 | 0 |
| [Sample 08](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle/sample_08.gif?raw=true) | 0 | 0 | 14 | 0 |
| [Sample 09](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle/sample_09.gif?raw=true) | 0 | 85 | 13 | 0 |
| [Sample 10](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle/sample_10.gif?raw=true) | 0 | 15 | 18 | 0 |

## Other environments

<details>
<summary><strong>Square + circle (random kicks) — 10 clips</strong></summary>

The circle can receive a random kick after agent contact. The selected clips include four kick events, across samples 7–9; each event is labeled in the animation.

![Square + circle (random kicks): ten held-out clips, fixed reference hidden](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle_kick_overview.gif?raw=true)

[Environment configuration](https://github.com/stevolopolis/curiosity/blob/fb5df4eef779edb7ac00dc7ec835bbb942349dba/conf/online/environment/square_circle_kick.yaml) · [Held-out source data](https://github.com/stevolopolis/curiosity/blob/fb5df4eef779edb7ac00dc7ec835bbb942349dba/conf/online/environment/square_circle_kick.heldout.json)

| Clip | Stage | Source index | Contact steps / 25 | Kicks |
|---|---:|---:|---:|---:|
| [Sample 01](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle_kick/sample_01.gif?raw=true) | 0 | 65 | 8 | 0 |
| [Sample 02](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle_kick/sample_02.gif?raw=true) | 0 | 15 | 15 | 0 |
| [Sample 03](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle_kick/sample_03.gif?raw=true) | 0 | 79 | 0 | 0 |
| [Sample 04](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle_kick/sample_04.gif?raw=true) | 0 | 8 | 16 | 0 |
| [Sample 05](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle_kick/sample_05.gif?raw=true) | 0 | 85 | 13 | 0 |
| [Sample 06](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle_kick/sample_06.gif?raw=true) | 0 | 55 | 8 | 0 |
| [Sample 07](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle_kick/sample_07.gif?raw=true) | 0 | 70 | 6 | 2 |
| [Sample 08](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle_kick/sample_08.gif?raw=true) | 0 | 10 | 5 | 1 |
| [Sample 09](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle_kick/sample_09.gif?raw=true) | 0 | 24 | 5 | 1 |
| [Sample 10](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle_kick/sample_10.gif?raw=true) | 0 | 6 | 12 | 0 |

</details>

<details>
<summary><strong>Growing square — 10 clips</strong></summary>

The ten clips cover all four stages: three from stage 0, three from stage 1, and two each from stages 2 and 3. A stage stays fixed within each clip; the clips do not animate a growth event.

![Growing square: ten held-out clips, fixed reference hidden](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_growing_overview.gif?raw=true)

[Environment configuration](https://github.com/stevolopolis/curiosity/blob/fb5df4eef779edb7ac00dc7ec835bbb942349dba/conf/online/environment/square_growing.yaml) · [Held-out source data](https://github.com/stevolopolis/curiosity/blob/fb5df4eef779edb7ac00dc7ec835bbb942349dba/conf/online/environment/square_growing.heldout.json)

| Clip | Stage | Source index | Contact steps / 25 | Kicks |
|---|---:|---:|---:|---:|
| [Sample 01](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_growing/sample_01.gif?raw=true) | 0 | 87 | 13 | 0 |
| [Sample 02](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_growing/sample_02.gif?raw=true) | 1 | 10 | 9 | 0 |
| [Sample 03](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_growing/sample_03.gif?raw=true) | 2 | 21 | 3 | 0 |
| [Sample 04](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_growing/sample_04.gif?raw=true) | 3 | 2 | 12 | 0 |
| [Sample 05](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_growing/sample_05.gif?raw=true) | 0 | 4 | 17 | 0 |
| [Sample 06](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_growing/sample_06.gif?raw=true) | 1 | 59 | 15 | 0 |
| [Sample 07](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_growing/sample_07.gif?raw=true) | 2 | 4 | 11 | 0 |
| [Sample 08](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_growing/sample_08.gif?raw=true) | 3 | 98 | 12 | 0 |
| [Sample 09](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_growing/sample_09.gif?raw=true) | 0 | 50 | 17 | 0 |
| [Sample 10](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_growing/sample_10.gif?raw=true) | 1 | 51 | 7 | 0 |

</details>

<details>
<summary><strong>Square + circle becoming triangle — 10 clips</strong></summary>

Five clips show stage 0 (square + circle), and five show stage 1 (square + triangle). The circle is the object replaced by the triangle. Each clip stays within its labeled stage.

![Square + circle becoming triangle: ten held-out clips, fixed reference hidden](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle_triangle_overview.gif?raw=true)

[Environment configuration](https://github.com/stevolopolis/curiosity/blob/fb5df4eef779edb7ac00dc7ec835bbb942349dba/conf/online/environment/square_circle_triangle.yaml) · [Held-out source data](https://github.com/stevolopolis/curiosity/blob/fb5df4eef779edb7ac00dc7ec835bbb942349dba/conf/online/environment/square_circle_triangle.heldout.json)

| Clip | Stage | Source index | Contact steps / 25 | Kicks |
|---|---:|---:|---:|---:|
| [Sample 01](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle_triangle/sample_01.gif?raw=true) | 0 | 66 | 12 | 0 |
| [Sample 02](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle_triangle/sample_02.gif?raw=true) | 1 | 71 | 13 | 0 |
| [Sample 03](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle_triangle/sample_03.gif?raw=true) | 0 | 78 | 18 | 0 |
| [Sample 04](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle_triangle/sample_04.gif?raw=true) | 1 | 13 | 8 | 0 |
| [Sample 05](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle_triangle/sample_05.gif?raw=true) | 0 | 54 | 13 | 0 |
| [Sample 06](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle_triangle/sample_06.gif?raw=true) | 1 | 4 | 10 | 0 |
| [Sample 07](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle_triangle/sample_07.gif?raw=true) | 0 | 30 | 6 | 0 |
| [Sample 08](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle_triangle/sample_08.gif?raw=true) | 1 | 16 | 14 | 0 |
| [Sample 09](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle_triangle/sample_09.gif?raw=true) | 0 | 51 | 16 | 0 |
| [Sample 10](https://github.com/stevolopolis/curiosity/blob/1628ad545fa164c0092de5606926bd48847d9ae0/square_circle_triangle/sample_10.gif?raw=true) | 1 | 9 | 15 | 0 |

</details>

## Selection and verification

- Ten samples per environment, uniformly without replacement within each stage. Stage allocation
  is round-robin; selection uses seed 20261205 plus the environment's fixed list index.
- Sample/source indices and stage identifiers are in the manifest; source indices are zero-based.
- Each clip replays the stored float32 start/actions using the evaluator's seed 0. Both repeated
  replays have identical states, images, contacts, and kicks, including the stochastic world.
- Reference-hidden and reference-visible replays have identical dynamics. A negative control
  verifies that hiding the reference actually changes an image.
- Each GIF has a 3.4-second loop: 2.5 seconds of motion plus display holds at the endpoints.
- Contact means any agent–object contact during an environment step, not object–wall contact.
  Contact alone does not imply a useful push. The ten displayed samples are illustrative,
  not an estimate with independent-trial confidence bounds.
- The five held-out JSON files and environment configurations match `main` at 180e31e by SHA-256.
  The published media were replayed against source snapshot fb5df4e, recorded in the manifest.

To render the same selection from a checkout, with the reference hidden by default:

```bash
python analysis/heldout_gifs.py /path/to/output
```

Use `--repo /path/to/source-checkout` to select a specific snapshot. Generated media belong
outside tracked source files; this PR publishes them under `fig/pr73-heldout-start-stop`.
