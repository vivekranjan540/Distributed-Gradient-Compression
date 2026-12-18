import csv, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = sys.argv[1] if len(sys.argv) > 1 else "."  # run from the repository root
rows = [r for r in csv.DictReader(open(f"{R}/results/results.csv")) if r["configuration"]=="distributed" and r["workers"]=="10" and int(r["epochs"])<=25]
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for lr, c in [("0.01","#9aa5b1"),("0.05","#4f7cac"),("0.1","#1f3b73")]:
    rs = sorted([r for r in rows if r["lr"]==lr], key=lambda r:int(r["epochs"]))
    ax[0].plot([int(r["epochs"]) for r in rs],[float(r["test_accuracy_pct"]) for r in rs],"o-",color=c,label=f"lr {lr}")
    ax[1].plot([float(r["training_time_s"]) for r in rs],[float(r["test_accuracy_pct"]) for r in rs],"o-",color=c,label=f"lr {lr}")
for a in ax:
    a.axhline(96.77,ls="--",color="#c0392b",lw=1); a.grid(alpha=.3); a.set_ylabel("Test accuracy (%)")
ax[0].text(16,95.4,"single node 96.77%",color="#c0392b",fontsize=8); ax[0].set_xticks([5,10,15,20,25])
ax[1].axvline(142.23,ls=":",color="#c0392b",lw=1)
ax[0].set_xlabel("Epochs"); ax[1].set_xlabel("Training time (s)")
ax[0].set_title("10 workers: accuracy vs epochs"); ax[1].set_title("10 workers: accuracy vs time")
ax[0].legend(); plt.tight_layout(); plt.savefig(f"{R}/results/figures/accuracy_vs_epochs.png",dpi=120)

# compression trade-off: synthetic vs real
syn = {"alpha":[(0.25,-1.75,11.45),(0.5,27.48,32.29),(0.75,56.57,59.15)],"bin":[(8,17.57,29.86),(16,27.48,32.29),(32,32.69,33.85),(64,35.30,34.67)]}
real= {"alpha":[(0.25,38.04,13.78),(0.5,60.05,35.43),(0.75,76.63,61.88)],"bin":[(8,44.52,28.90),(16,60.05,35.43),(32,70.47,40.85),(64,79.76,47.88)]}
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for i,k in enumerate(["alpha","bin"]):
    for d,name,c in [(syn,"synthetic uniform[-1,1]","#9aa5b1"),(real,"real CNN gradients","#1f3b73")]:
        xs=[t[1] for t in d[k]]; ys=[t[2] for t in d[k]]
        ax[i].plot(ys,xs,"o-",color=c,label=name)
        for t in d[k]: ax[i].annotate(f"{t[0]}",(t[2],t[1]),textcoords="offset points",xytext=(5,-10),fontsize=8,color=c)
    ax[i].set_xlabel("Relative L2 error (%)"); ax[i].set_ylabel("Data-size reduction (%)"); ax[i].grid(alpha=.3)
    ax[i].axhline(75,ls="--",color="#c0392b",lw=1); ax[i].text(ax[i].get_xlim()[0]+1,76.5,"plain INT8 (75%)",color="#c0392b",fontsize=8)
ax[0].set_title("Varying alpha (bin 16)"); ax[1].set_title("Varying bin size (alpha 0.5)")
ax[0].legend(loc="lower right"); plt.tight_layout(); plt.savefig(f"{R}/results/figures/compression_tradeoff.png",dpi=120)
