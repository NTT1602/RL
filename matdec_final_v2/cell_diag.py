# Learning diagnostics; these are TRAINING metrics, not official evaluation metrics.
# Entropy < 1 = đã qua "bước nhảy pha" (Bước 7). Nếu Hard chưa xuống dưới 1 khi hết giờ: cần nhiều vòng hơn.
fig,axes=plt.subplots(1,3,figsize=(16,4))
for setting,h in [('easy',easy_history),('hard',hard_history)]:
    if not h: continue
    for ax,key in zip(axes,['win','entropy','explained_var']):
        ax.plot([a['iteration'] for a in h],[a.get(key,float('nan')) for a in h],label=setting)
axes[1].axhline(1.0,color='gray',ls='--',lw=1)
for setting,h in [('easy',easy_history),('hard',hard_history)]:      # vòng bắt đầu gặp heuristic
    g=next((a['iteration'] for a in (h or []) if a.get('mixed')),None)
    if g: axes[0].axvline(g,ls=':',lw=1,color='C0' if setting=='easy' else 'C1')
for ax,label in zip(axes,['Train win, last 40 eps (dotted: heuristics added)','Policy entropy (phase transition < 1)','Critic explained variance']):
    ax.set_xlabel('PPO iteration');ax.set_title(label);ax.legend();ax.grid(alpha=.2)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR,f'{ALG_NAME}_training_curves.png'),dpi=130)
plt.show()
