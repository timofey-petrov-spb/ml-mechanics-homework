"""Научные графики по контрольным предсказаниям. Единицы безразмерные."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from experiment import OUT, ROOT, T, SPEEDS, GROUPS, KEYS
from metrics import transport


FIG = ROOT / "figures"
COLORS = dict(fno8="#164e80",fno4="#b65b20",noc="#715086",cnn="#17816f")
LABELS = dict(fno8="FNO, 8 мод", fno4="FNO, 4 моды", noc="FNO без скорости", cnn="CNN")
TITLES = ["Знакомые скорости","Интерполяция","Экстраполяция"]
MARKS = dict(fno8="o",fno4="s",noc="^",cnn="D")
DARK = "#23272e"


def save(fig, name, columns=0, bottom=.22):
    if columns:
        lines = {}
        for ax in fig.axes:
            for artist, txt in zip(*ax.get_legend_handles_labels()):
                if txt not in lines:
                    lines[txt] = artist
        fig.legend(lines.values(),lines,loc="lower center",ncol=columns,
                   frameon=False, handlelength=2.1, columnspacing=1.6)
    for ax in fig.axes:
        ax.tick_params(length=3)
        if name != "ablation":
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}".replace(".",",")))
        if ax.get_yscale()=="linear":
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y,pos:f"{y:g}".replace(".",",")))
    fig.tight_layout(rect=(0,bottom if columns else 0,1,1),pad=.3,w_pad=1,h_pad=1)
    fig.savefig(FIG/(name+".png"),dpi=220,bbox_inches="tight",pad_inches=.05)
    plt.close(fig)


def learning(s):
    fig,axes=plt.subplots(2,2,figsize=(7.1,4.35))
    for k,ax in zip(KEYS,axes.flat):
        r=s["models"][k]
        e=np.arange(1,r["epochs"]+1)
        tr=[h["train_mse"] for h in r["history"]]
        va=[h["val_mse"] for h in r["history"]]
        ax.plot(e,tr,color=COLORS["fno8"],label="Обучение")
        ax.plot(e,va,color=COLORS["fno4"],ls="--",label="Проверка")
        best=r["best_epoch"]
        ax.plot(best,va[best-1],marker="o",ms=7,ls="none",mfc="none",mec=DARK,
                label="Минимум на проверке")
        ax.plot(e[-1],va[-1],marker="x",ms=5,ls="none",color=DARK,label="Остановка")
        ax.set(title=LABELS[k],yscale="log",xlim=(0,36),ylim=(3e-4,2),
               xticks=[1,7,14,21,28,35])
    for ax in axes[1,:]:
        ax.set_xlabel("Эпоха")
    for ax in axes[:,0]:
        ax.set_ylabel("MSE")
    save(fig,"learning",4,.085)


def speed(s):
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.05))
    for ax,fld in zip(axes,["rel_l2","estimate"]):
        ax.axvspan(.1,.6,color="#e6edf2",alpha=.85)
        if fld=="estimate":
            ax.plot(SPEEDS,np.array(SPEEDS)*T,color=DARK,ls="--",label=r"$cT$",lw=1.3)
        for k in KEYS:
            ys=[row["models"][k][fld] for row in s["speed"]]
            ax.plot(SPEEDS,ys,marker=MARKS[k],ms=3.5,color=COLORS[k],label=LABELS[k],
                    lw=1.15,mfc="white" if k in ["cnn","fno4"] else COLORS[k])
        ax.set(xlabel=r"Скорость $c$",xticks=[.1,.3,.5,.6,.8,1,1.2],xlim=(.045,1.25))
    axes[0].set(yscale="log",ylabel=r"Относительная ошибка $L^2$")
    axes[1].set(ylabel="Сдвиг профиля",ylim=(0,.315))
    save(fig,"speed",5,.145)


def profiles(s, x, y, pred, failure=False):
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.85))
    xx=np.r_[x,1.]
    closed=lambda a: np.r_[a,a[0]]
    for j,ax in enumerate(axes):
        if failure:
            case=s["failures"][j]
            i=case["index"]
        else:
            i=SPEEDS.index([.5,1.][j])
        title=f"Профиль {i//10+1},  c = {SPEEDS[i%10]:.1f}".replace(".",",")
        ax.plot(xx,closed(y[i]),color=DARK,lw=2,label="Точный перенос")
        ax.plot(xx,closed(pred["fno8"][i]),ls="--",color=COLORS["fno8"],lw=1.75,
                label=LABELS["fno8"])
        if failure:
            corrected=transport(pred["fno8"][i:i+1],np.array([-case["phase_bias"]]))[0]
            ax.plot(xx,closed(corrected),color=COLORS["fno4"],lw=1.3,ls=":",
                    label="После поправки сдвига")
        else:
            ax.plot(xx,closed(pred["cnn"][i]),color=COLORS["cnn"],ls=":",
                    label="CNN",lw=1.45)
        ax.set(title=title,xlabel=r"Координата $x$",xticks=[0,.25,.5,.75,1],xlim=(0,1))
    axes[0].set_ylabel(r"$u(x,T)$")
    save(fig,"failures" if failure else "profiles",3,.155)


def ablation(s):
    fig,axes=plt.subplots(1,2,figsize=(7.25,2.9))
    for ax,fld,ylab in zip(axes,["rel_l2","phase_mae"],
                          [r"Относительная ошибка $L^2$","Средняя ошибка сдвига"]):
        for j,k in enumerate(["fno8","fno4","noc"]):
            vals=[s["models"][k]["metrics"][g][fld] for g in GROUPS]
            positions=np.arange(3)+.18*(j-1)
            lower=.015 if fld=="rel_l2" else .0002
            ax.vlines(positions,lower,vals,colors=COLORS[k],lw=1.4)
            ax.plot(positions,vals,color=COLORS[k],ls="none",label=LABELS[k],
                    marker=MARKS[k],ms=5.5)
            ax.set(yscale="log",ylabel=ylab,xticks=np.arange(3),
                   xlim=(-.48,2.48),ylim=(lower,2 if fld=="rel_l2" else .23))
    for ax in axes:
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0,1,2]))
        ax.tick_params(axis="x",labelsize=8)
        ax.set_xticklabels(["Знакомые","Промежуточные","Внешние"])
    save(fig,"ablation",3,.15)


def spectrum(s,y,pred):
    fig,axes=plt.subplots(1,3,figsize=(7.25,2.7),sharey=True)
    truth=np.fft.rfft(y)[:,1:8]
    table={}
    for ax,g,name in zip(axes,GROUPS,TITLES):
        table[g]={}
        idx=np.tile([row["group"]==g for row in s["speed"]],16)
        for k in ["fno8","fno4","cnn"]:
            error=np.fft.rfft(pred[k])[idx,1:8]-truth[idx]
            ratio=np.linalg.norm(error,axis=0)/np.linalg.norm(truth[idx],axis=0)
            table[g][k]=ratio.tolist()
            ax.plot(range(1,8),ratio,color=COLORS[k],marker=MARKS[k],ms=3.5,
                    lw=1.1,label=LABELS[k])
        ax.set(title=name,xticks=np.arange(1,8),yscale="log",xlabel=r"Гармоника $k$")
    axes[0].set_ylabel("Относительная ошибка")
    save(fig,"spectrum",3,.17)
    s["spectrum"]=table


def draw(s):
    FIG.mkdir(exist_ok=True)
    with np.load(OUT/"data.npz") as data:
        x,y=data["x"],data["target"][data["test"]]
    pred={k:np.load(OUT/f"{k}.npy").astype(np.float64) for k in KEYS}
    with plt.rc_context({"font.family":"DejaVu Serif","mathtext.fontset":"dejavuserif",
                         "font.size":9,"axes.titlesize":9.5,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.grid":True,"grid.alpha":.18,
                         "axes.axisbelow":True,"axes.labelpad":3,"legend.fontsize":8.5}):
        learning(s)
        profiles(s,x,y,pred)
        profiles(s,x,y,pred,True)
        speed(s)
        ablation(s)
        spectrum(s,y,pred)
