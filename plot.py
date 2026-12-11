# DINO-WM contact adaptation (PR #68) vs the ResNet AdaJEPA contact runs: stage-0 successes on the
# same 150 play goals and the same MPC (CEM 200x10, 20 replans). RemoteController, 2026-12-10.
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
C = Path('/scratch/hx2707/CVCourse'); OUT = Path(__file__).parent
D = C / 'curiosity-dino-wm/eval_outputs/online/dino-wm-contact-5k'
res = {}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, env, title in zip(axes, ['square', 'square_circle'], ['Square', 'Square Circle']):
    dino = sorted((json.load(open(f))['step'], int(sum(map(bool, json.load(open(f))['successes']))))
                  for f in (D / f'contact-{env}_seed0/success').glob('step*.json'))
    runs = [C / f'runs/fresh-explorers-cem-search/contact-{env}_seed0'] + \
           [C / f'runs/anchor-seeds/contact-{env}_seed{s}' for s in range(1, 5)]
    steps = list(range(0, 10001, 500))
    m = np.array([[np.load(r / f'success/step{s}.npz')['success'].sum() for s in steps] for r in runs])
    res[env] = {'dino_seed0': dino, 'resnet_steps': steps, 'resnet_mean': m.mean(0).round(1).tolist(),
                'resnet_min': m.min(0).tolist(), 'resnet_max': m.max(0).tolist()}
    ax.fill_between(steps, m.min(0), m.max(0), color='#f47230', alpha=.18, lw=0)
    ax.plot(steps, m.mean(0), color='#f47230', lw=2, label='ResNet AdaJEPA, contact (5 seeds, mean and range)')
    x, y = zip(*dino)
    ax.plot(x, y, color='#257de0', lw=2, marker='o', ms=8, mec='white', mew=2, label='DINO-WM, contact (seed 0)')
    for a, b in dino: ax.annotate(str(b), (a, b), textcoords='offset points', xytext=(8, -12) if a == 0 else (0, 9), ha='left' if a == 0 else 'center', fontsize=9, color='#333')
    ax.set_title(title, fontsize=12); ax.set_xlabel('training step')
    ax.set_xlim(-200, 10200); ax.set_ylim(0, 150); ax.grid(axis='y', color='#e6e6e6'); ax.set_axisbelow(True)
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
axes[0].set_ylabel('goals reached (of 150)')
axes[1].text(5000, 6, 'step 5000 scoring\n(running)' if len(res['square_circle']['dino_seed0']) < 3 else '', ha='center', fontsize=8, color='#777')
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, .9)); fig.savefig(OUT / 'dino_vs_resnet_contact.png', dpi=150)
json.dump(res, open(OUT / 'scores.json', 'w'), indent=1)
for env, r in res.items(): print(env, 'dino', r['dino_seed0'], 'resnet@0/2500/5000/10000', [r['resnet_mean'][i] for i in (0, 5, 10, 20)])
