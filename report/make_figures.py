"""Build report figures and TeX data from saved evaluation evidence."""
from pathlib import Path
import json
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
FIGS = ROOT/'figs'
FIGS.mkdir(exist_ok=True)
results = json.loads((PROJECT/'evaluation/results.json').read_text(encoding='utf-8'))
validation = json.loads((PROJECT/'evaluation/numerical_validation.json').read_text(encoding='utf-8'))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.titlesize': 10, 'axes.labelsize': 9,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'legend.fontsize': 8, 'figure.titlesize': 10,
                     'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
ACCENT = '#23675b'
GRAY = '#87969a'
WIDTH = (210 - 2 * 19.812) / 25.4  # A4 with the report's 0.78-inch horizontal margins.


def save(fig, name):
    fig.savefig(FIGS/(name+'.pdf'))
    fig.savefig(FIGS/(name+'.png'), dpi=180)
    plt.close(fig)


fig, ax = plt.subplots(figsize=(WIDTH, 2.75))
ax.set_position([.01, .04, .98, .9])
ax.set(xlim=(0, 12), ylim=(0, 4.2))
ax.axis('off')
rows = [
    ['RGB image\n224 x 224', '49 patches\n3 x 32 x 32', 'CLS + positions\n50 x 768', '12 visual blocks\n12 heads', 'CLS + LN + proj\n512 features'],
    ['caption + headline\nUTF-8 / BPE', '77 token IDs\nvocabulary 49408', 'token + positions\n77 x 512', '12 causal blocks\n8 heads', 'first EOT + proj\n512 features'],
]
for row, y in zip(rows, [2.6, .9]):
    for col, label in enumerate(row):
        x = .12+col*2.4
        ax.add_patch(FancyBboxPatch((x,y),2.1,.85,boxstyle='round,pad=0.03',
                                  facecolor='#edf3f1', edgecolor=ACCENT, linewidth=.9))
        ax.text(x+1.05,y+.425,label,ha='center',va='center',fontsize=8)
        if col<4:
            ax.annotate('',xy=(x+2.35,y+.425),xytext=(x+2.13,y+.425),
                        arrowprops={'arrowstyle':'->','color':GRAY})
ax.text(6,3.9,'NumPy OpenCLIP ViT-B-32: dual-encoder inference',ha='center',fontsize=10)
ax.text(6,.15,'L2-normalize both branches; cosine matrix S = image_features @ text_features.T',ha='center',fontsize=8,color=ACCENT)
save(fig,'architecture')

fig, axes = plt.subplots(1,3,figsize=(WIDTH,2.55),constrained_layout=True)
for ax, experiment, title in zip(axes,results['experiments'],['Caption + headline','Caption only','Headline only']):
    scores=np.array(experiment['image_by_text_cosine_matrix'])
    im=ax.imshow(scores,vmin=.3,vmax=.9,cmap='YlGnBu')
    for i in range(10):
        ax.add_patch(Rectangle((i-.5,i-.5),1,1,fill=False,edgecolor='black',lw=.8))
    ax.set(xticks=range(10),yticks=range(10),xticklabels=range(1,11),yticklabels=range(1,11),
           xlabel='Text ID',ylabel='Image ID')
    ax.set_title(title,fontsize=9)
    ax.tick_params(labelsize=6.5)
colorbar=fig.colorbar(im,ax=axes,label='Cosine similarity',shrink=.75)
colorbar.ax.tick_params(labelsize=7)
colorbar.ax.yaxis.label.set_size(9)
fig.suptitle('Image-text cosine matrices; paired positives on diagonal',fontsize=10)
save(fig,'similarity_matrices')

fig, ax = plt.subplots(figsize=(WIDTH,2.85),constrained_layout=True)
positions=np.arange(3)
for offset,direction,label,color in [(-.18,'text_to_image','Text to image',ACCENT),(.18,'image_to_text','Image to text',GRAY)]:
    values=[e[direction]['metrics']['recall_at_1']*100 for e in results['experiments']]
    bars=ax.bar(positions+offset,values,width=.34,label=label,color=color)
    ax.bar_label(bars,fmt='%.0f%%',padding=3,fontsize=9)
ax.axhline(10,color='black',ls='--',lw=.8,label='Random ranking expectation (10%)')
ax.set(xticks=positions,xticklabels=['Caption + headline','Caption only','Headline only'],
       ylabel='Recall@1 (%)',xlabel='Text input variant',ylim=(0,118),
       title='Top-1 retrieval on the same 10 curated pairs')
ax.legend(loc='lower left',fontsize=8)
save(fig,'retrieval_ablation')

fig, axes=plt.subplots(2,5,figsize=(WIDTH,2.6))
for index,(ax,row) in enumerate(zip(axes.flat,results['gallery'])):
    with Image.open(PROJECT/'demo_data'/row['image']) as image:
        ax.imshow(image)
    ax.set_title(f'G{index+1:02d}',fontsize=9)
    ax.axis('off')
fig.suptitle('Local evaluation gallery (10 source-paired images)',fontsize=10)
fig.tight_layout()
save(fig,'gallery')

fig, axes=plt.subplots(2,2,figsize=(WIDTH,3.85))
for row_index,query_index in enumerate([4,5]):
    experiment=results['experiments'][2]['text_to_image']['details'][query_index]
    top_id=experiment['top3'][0]['article_id']
    top_index=next(i for i,g in enumerate(results['gallery']) if g['article_id']==top_id)
    for col,index in enumerate([query_index,top_index]):
        ax=axes[row_index,col]
        with Image.open(PROJECT/'demo_data'/results['gallery'][index]['image']) as image:
            ax.imshow(image)
        label=f'Paired G{index+1:02d} (rank {experiment["positive_rank"]})' if col==0 else f'Retrieved G{index+1:02d} (rank 1)'
        ax.set_title(label,fontsize=9)
        ax.axis('off')
fig.suptitle('Headline-only failures: environment (top), Athletic layoffs (bottom)',fontsize=10)
fig.tight_layout()
save(fig,'failure_examples')

def sci(value):
    base,exponent=f'{value:.3e}'.split('e')
    return base+r'\times 10^{'+str(int(exponent))+'}'

commands=[]
for key,name in [('image_embeddings','Image'),('text_embeddings','Text')]:
    stats=validation['reference'][key]
    commands.append('\\newcommand{\\'+name+'MaxError}{$'+sci(stats['max_absolute_error'])+'$}')
    commands.append('\\newcommand{\\'+name+'MeanError}{$'+sci(stats['mean_absolute_error'])+'$}')
commands.append(r'\newcommand{\MeasuredLoss}{$'+sci(validation['symmetric_clip_loss'])+'$}')
(ROOT/'measured_values.tex').write_text('\n'.join(commands)+'\n',encoding='utf-8')

history=subprocess.check_output(['git','log','--reverse','--format=%h|%s'],cwd=PROJECT,text=True)
fills=[]
for line in history.splitlines():
    commit,subject=line.split('|',1)
    if subject.startswith('feat: TODO-'):
        step=subject.split(' - ')[0].removeprefix('feat: ')
        fills.append((step,commit))
assert len(fills)==45
rows_per_col=15
table=[
    r'\begin{tabular}{@{}lll|lll|lll@{}}',
    r'\toprule',
    r'填空 & 步 & 提交 & 填空 & 步 & 提交 & 填空 & 步 & 提交 \\',
    r'\midrule',
]
def _cells(item):
    if item is None:
        return ' & & '
    todo,step=item[0].split(' Step ')
    return todo+' & '+step+r' & \texttt{'+item[1]+'}'
for i in range(rows_per_col):
    c1=fills[i]
    c2=fills[i+rows_per_col]
    c3=fills[i+2*rows_per_col]
    table.append(_cells(c1)+' & '+_cells(c2)+' & '+_cells(c3)+r' \\')
table.extend([r'\bottomrule',r'\end{tabular}'])
(ROOT/'commit_table.tex').write_text('\n'.join(table)+'\n',encoding='utf-8')
print('Generated 5 figure pairs, measured_values.tex and 45-entry commit_table.tex')
