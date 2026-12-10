# Play-goal vs random-goal scores per arm (means of checkpoints 5k-10k, out of 150). RemoteController, 2026-12-10.
import json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, numpy as np
arms = ['novelty_contact75 (5)', 'novelty_contact50 (3)', 'DNS50 (3)', 'novelty (3)', 'contact (5)', 'prederror_dns (3)']
d = {'Square': {'play': [85.9, 83.7, 77.2, 74.9, 80.8, 44.6], 'random': [68.4, 68.5, 63.8, 62.1, 56.2, 39.8]},
     'Square Circle': {'play': [34.1, 27.8, 23.3, 23.1, 37.2, 17.0], 'random': [24.3, 20.4, 19.3, 14.1, 23.3, 13.1]}}
json.dump({'arms': arms, **d}, open('scores.json', 'w'), indent=1)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
y = np.arange(len(arms))
for ax, (task, v) in zip(axes, d.items()):
    ax.barh(y - .2, v['play'], .38, color='#9dc8f7', label='play goals (old)', edgecolor='white', linewidth=2)
    ax.barh(y + .2, v['random'], .38, color='#257de0', label='random goals, oracle-reached (new)', edgecolor='white', linewidth=2)
    for i in range(len(arms)):
        ax.text(v['play'][i] + 1, i - .2, f"{v['play'][i]:.1f}", va='center', fontsize=8, color='#555')
        ax.text(v['random'][i] + 1, i + .2, f"{v['random'][i]:.1f}", va='center', fontsize=8, color='#222')
    ax.set_title(task); ax.set_xlim(0, 100); ax.set_xlabel('goals reached (of 150), mean of steps 5k-10k')
    ax.grid(axis='x', color='#e6e6e6'); ax.set_axisbelow(True)
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
axes[0].set_yticks(y); axes[0].set_yticklabels(arms); axes[0].invert_yaxis()
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(.55, 1.0))
fig.tight_layout(rect=(0, 0, 1, .92)); fig.savefig('play_vs_random.png', dpi=150)
