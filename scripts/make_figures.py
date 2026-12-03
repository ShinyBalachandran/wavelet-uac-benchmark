# =============================================================================
# Figs. 3-6 of the manuscript, rebuilt from the benchmark output
#   input : results/stage2b_final/T5_fixed_method_gains.csv  (written by run_benchmark.py)
#   output: figures/Fig3..Fig6 (PNG >= 300 dpi at 16 cm width, and vector PDF)
# Usage  : python scripts/make_figures.py [path/to/T5_fixed_method_gains.csv]
# Runtime: CPU, seconds.
# =============================================================================
import sys, os
T5 = sys.argv[1] if len(sys.argv) > 1 else os.path.join("results", "stage2b_final", "T5_fixed_method_gains.csv")
os.makedirs("figures", exist_ok=True)
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Liberation Serif"],
                     "font.size":10,"savefig.dpi":300,"mathtext.fontset":"stix"})
CB=["#0072B2","#D55E00","#009E73","#CC79A7","#E69F00","#56B4E9","#000000"]
def save(fig,name):
    fig.savefig(os.path.join("figures",name+".png"),dpi=330,bbox_inches="tight"); fig.savefig(os.path.join("figures",name+".pdf"),bbox_inches="tight"); plt.close(fig)
raw=pd.read_csv(T5)
sig=lambda pos,neg: np.where(raw[pos],"P",np.where(raw[neg],"N","0"))
d=pd.DataFrame({"noise":raw.noise,"mod":raw["mod"],"snr":raw.snr_in,
    "rg":raw.real_gain_dB,"rci":raw.real_CI95,"rs":sig("real_sig_pos","real_sig_neg"),"rSNR":raw.real_SNR_gain_dB,"rBER":raw.real_BER_change,
    "cg":raw.complex_gain_dB,"cci":raw.complex_CI95,"cs":sig("complex_sig_pos","complex_sig_neg"),"cSNR":raw.complex_SNR_gain_dB,"cBER":raw.complex_BER_change})
NO=[n for n in ["Wind 1","Wind 2","Rain 1","Rain 2","Vessel","Ship/biological","Shackle"] if n in set(d.noise)]; MODS=["AM","BPSK","OFDM"]; SN=sorted(d.snr.unique().tolist())

# ---- Fig 3: analytic wavelet spectra (as implemented)
w=np.linspace(0,12,4000)
def morse(w,g=3,b=20):
    o=np.zeros_like(w); p=w>0; o[p]=2*(np.e*g/b)**(b/g)*w[p]**b*np.exp(-w[p]**g); return o
def morlet(w,w0=6):
    o=np.zeros_like(w); p=w>0; o[p]=2*np.exp(-(w[p]-w0)**2/2); return o
def bump(w,mu=5,s=0.6):
    o=np.zeros_like(w); u=(w-mu)/s; m=(w>0)&(np.abs(u)<1); o[m]=2*np.exp(1-1/(1-u[m]**2)); return o
fig,ax=plt.subplots(figsize=(6.3,3.0))
for f,lab,c,ls in [(morse,"Morse ($\\gamma$ = 3, $\\beta$ = 20)",CB[0],"-"),(morlet,"Analytic Morlet ($\\omega_0$ = 6)",CB[1],"--"),(bump,"Bump ($\\mu$ = 5, $\\sigma_b$ = 0.6)",CB[2],"-.")]:
    ax.plot(w,f(w),color=c,ls=ls,lw=1.6,label=lab)
ax.set(xlabel="Mother-wavelet frequency $\\omega$ (dimensionless)",ylabel="$\\Psi(\\omega)$ (dimensionless)",xlim=(0,12),ylim=(0,2.25))
ax.grid(alpha=0.3); ax.legend(frameon=False,fontsize=9)
save(fig,"Fig3_wavelet_spectra")

# ---- Figs 4-5: crossover heatmaps
def heat(col,scol,name,label):
    vmax=max(abs(d.rg).max(),abs(d.cg).max())
    fig,axs=plt.subplots(3,1,figsize=(6.3,8.4))
    for ax,m in zip(axs,MODS):
        V=np.array([[d[(d.noise==n)&(d["mod"]==m)&(d.snr==s)][col].iloc[0] for s in SN] for n in NO])
        S=np.array([[d[(d.noise==n)&(d["mod"]==m)&(d.snr==s)][scol].iloc[0] for s in SN] for n in NO])
        im=ax.imshow(V,cmap="PuOr_r",vmin=-vmax,vmax=vmax,aspect="auto")
        for i in range(len(NO)):
            for j in range(len(SN)):
                v=V[i,j]; tag={"P":"+","N":"−","0":""}[S[i,j]]
                lab=f"{v:.2f}"; lab="0.00" if lab in ("-0.00","0.00") else lab
                ax.text(j,i,lab.replace("-","−")+("*" if tag else ""),ha="center",va="center",fontsize=8.5,
                        color="white" if abs(v)>0.55*vmax else "black")
        ax.set_xticks(range(len(SN))); ax.set_xticklabels([str(s).replace("-","−") for s in SN])
        ax.set_yticks(range(len(NO))); ax.set_yticklabels(NO,fontsize=9)
        ax.set_xlabel("In-band input SNR (dB)"); ax.set_title(m,fontsize=10)
    fig.tight_layout(rect=(0,0.03,0.88,1))
    cax=fig.add_axes([0.90,0.12,0.025,0.76]); cb=fig.colorbar(im,cax=cax); cb.set_label(label,fontsize=9)
    fig.text(0.45,0.005,"* significant after Holm correction (p < 0.05)",ha="center",fontsize=9)
    save(fig,name)
heat("cg","cs","Fig4_heatmap_CWT_Bump","SI-SNR gain of BP + CWT-Bump over BP only (dB)")
heat("rg","rs","Fig5_heatmap_SWT_db8","SI-SNR gain of BP + SWT-db8 over BP only (dB)")

# ---- Fig 6: plain SNR vs SI-SNR gain at -10 dB (CWT-Bump)
s=d[d.snr==-10]
fig,axs=plt.subplots(3,1,figsize=(6.3,8.6),sharex=True)
x=np.arange(len(NO)); wd=0.38
for ax,m in zip(axs,MODS):
    g=s[s["mod"]==m].set_index("noise").loc[NO]
    ax.bar(x-wd/2,g.cSNR,wd,color=CB[4],label="Plain SNR gain")
    ax.bar(x+wd/2,g.cg,wd,yerr=g.cci,color=CB[0],capsize=2,label="SI-SNR gain (95% CI)")
    ax.axhline(0,color="k",lw=0.8); ax.set_title(m,fontsize=10); ax.grid(axis="y",alpha=0.3)
    ax.set_xticks(x); ax.set_xticklabels(NO,rotation=30,ha="right",fontsize=9)
    ax.set_ylabel("Gain (dB)")
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,loc="lower center",ncol=2,frameon=False,fontsize=9,bbox_to_anchor=(0.5,0.0))
fig.tight_layout(rect=(0,0.04,1,1)); save(fig,"Fig6_SNR_vs_SISNR_gain_-10dB")
print("ok")
