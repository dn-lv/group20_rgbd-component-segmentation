"""Regenerate the public figures from the packaged metrics and selection curves."""
from pathlib import Path
import json
import os

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'outputs/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    metrics=json.loads((ROOT/'results/metrics_comparison.json').read_text())
    curves=json.loads((ROOT/'results/training_curves.json').read_text())
    out=ROOT/'reports';out.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained')
    keys=['mAP_s','mAP','mAP_50','mAP_75','mAP_m','mAP_l']
    x=np.arange(len(keys));width=.36
    for offset,kind,color,label in [(-width/2,'baseline','#547b9d','Mask2Former RGB-D baseline'),(width/2,'improved','#e39a37','Final improved RGB-D')]:
        bars=ax.bar(x+offset,[metrics[kind][k] for k in keys],width,color=color,label=label)
        ax.bar_label(bars,fmt='%.3f',fontsize=8,padding=3)
    ax.set(xticks=x,xticklabels=['AP small','AP','AP50','AP75','AP medium','AP large'],ylim=(0,1.08),ylabel='Mask AP',title='Complete validation set (2,584 images)')
    ax.legend(loc='upper left',fontsize=8);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.savefig(out/'metric_comparison.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    rows=curves['improved_selection_curve']
    axes[0].plot([2,4,6],[.310,.313,.324],marker='o',label='Baseline selection')
    axes[1].plot([r['epoch'] for r in rows],[r['metrics']['mAP_s'] for r in rows],marker='o',color='#e39a37',label='Improved-stage selection')
    for ax in axes:
        ax.set(xlabel='Stage epoch',ylabel='Validation AP small',xticks=range(1,7));ax.legend(fontsize=8);ax.grid(alpha=.2)
    axes[0].set_title('Baseline best: epoch 6');axes[1].set_title('Improved-stage best: epoch 1')
    fig.savefig(out/'training_curves.png',dpi=180);plt.close(fig)
    print('Wrote public metric and training-selection figures. Selection curves use their training validation settings.')


if __name__=='__main__':main()
