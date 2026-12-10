# Draws figures/mobilenet_accuracy.png and mobilenet_loss.png from history/*.csv
# Run from the project folder: python figures/plot_mobilenet_history.py
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
a=pd.read_csv('history/history_fire_mobilenet_stageA.csv'); b=pd.read_csv('history/history_fire_mobilenet_stageB.csv')
h=pd.concat([a,b],ignore_index=True); ep=range(len(h)); cut=len(a)-0.5
for key,title,ylab,fn in [('accuracy','model accuracy (MobileNetV2)','accuracy','mobilenet_accuracy.png'),('loss','model loss (MobileNetV2)','loss','mobilenet_loss.png')]:
    fig,ax=plt.subplots(figsize=(6.4,4.8),dpi=200)
    ax.plot(ep,h[key],label='train'); ax.plot(ep,h['val_'+key],label='val')
    ax.axvline(cut,color='grey',ls='--',lw=1)
    ymin,ymax=ax.get_ylim(); ax.text(cut+0.2,ymin+(ymax-ymin)*0.05,'fine-tuning starts',color='grey',fontsize=9)
    ax.set_title(title); ax.set_xlabel('epoch'); ax.set_ylabel(ylab); ax.legend(loc='upper left' if key=='accuracy' else 'upper right')
    fig.tight_layout(); fig.savefig('figures/'+fn); plt.close(fig)
print(h.iloc[-1])
