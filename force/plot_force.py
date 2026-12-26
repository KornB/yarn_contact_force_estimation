"""Plot recorded load-cell feedback alongside explicitly labelled offline estimates."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
font = "Times New Roman" if any(f.name == "Times New Roman" for f in font_manager.fontManager.ttflist) else "DejaVu Serif"
plt.rcParams.update({"font.family":font,"font.size":10,"pdf.fonttype":42,"axes.unicode_minus":False,
                     "axes.spines.top":False,"axes.spines.right":False})
ESTIMATORS = {
    "onset": ("estimated_force_n","Position ratio + onset load (C = 4.88)"),
    "ratio": ("position_ratio_n","Position ratio (C = 2.89)"),
    "tip": ("tip_lever_n","Tip lever (5.5 mm minimum)"),
    "base": ("base_lever_n","Base lever")
}

def plot_run(r, mode, trial=None):
    df=pd.read_csv(ROOT/r.csv,low_memory=False)
    raw=pd.read_csv(ROOT/"data"/r.run_id/"load_cell.csv")
    starts=pd.read_csv(ROOT/"control_starts.csv")
    starts=starts[starts.run_id==r.run_id]
    if trial is not None:
        match=starts[starts.trial==trial]
        if match.empty: raise SystemExit("Trial missing. See control_starts.csv.")
        start=match.iloc[0]
        df=df[df.trial==trial]
        raw=raw[raw.time_s.between(start.start_s,start.end_s)]
        starts=match
    t=df.time_s
    fig,axes=plt.subplots(5,1,figsize=(12,8.4),sharex=True,gridspec_kw={"height_ratios":[1.75,1,1,1,1]})
    fig.subplots_adjust(left=.115,right=.965,bottom=.095,top=.856,hspace=.34)
    force,pressure,angle,position,integral=axes
    run=r.run_id
    headline=f"{run[6:8]} November 2026   /   {run[9:11]}:{run[11:13]}:{run[13:15]} UTC"
    if trial is not None: headline+=f"   /   Start {trial}"
    fig.text(.115,.95,headline,fontsize=17,weight="bold")
    note={"paired":"Measured force and offline estimate","no_onset_load":"No fresh onset load available for the baseline model",
          "monitor_only":"Load-cell monitoring only","control_without_pair":"Control active without a paired estimate"}[r.category]
    if r.status!="closed": note+="    |    Partial recording ended in a hardware fault"
    fig.text(.115,.913,note,fontsize=11,color="#923b20" if r.status!="closed" else "#354e5c")
    fig.text(.965,.949,r.run_id,ha="right",fontsize=9,color="#566770")
    force.scatter(raw.time_s,raw.measured_force_n,color="#186799",s=3.5,alpha=.72,edgecolors="none",label="Load cell",rasterized=True)
    if mode=="auto":mode="ratio" if r.category=="no_onset_load" else "onset"
    key,label=ESTIMATORS[mode]
    if df[key].notna().any():force.plot(t,df[key],lw=1.35,color="#c34b22",label=label)
    force.set_ylabel("Force (N)")
    force.legend(loc="lower right",bbox_to_anchor=(1,1.0),ncol=2,frameon=False,fontsize=9,markerscale=2)
    pressure.step(t,df.pressure_command_bar,where="post",color="#326782",lw=1.1)
    pressure.set_ylabel("Command (bar)")
    pressure.set_ylim(-.08,1.61)
    pressure.set_yticks([0,.5,1,1.5])
    angle.plot(t,df.angle_deg,color="#166d84",lw=1.1,label="Tip angle")
    angle.step(t,df.desired_angle_deg,where="post",color="#b44626",lw=1.2,linestyle="--",label="Target")
    angle.set_ylabel("Angle (deg)")
    angle.legend(loc="lower right",bbox_to_anchor=(1,.93),ncol=2,frameon=False,fontsize=9)
    position.plot(t,df.contact_position_mm.where(df.control_active),color="#08775e",lw=1.1)
    position.set_ylabel("Contact from\nbase (mm)")
    position.set_ylim(33,72)
    position.set_yticks([35,45,55,65,70])
    integral.plot(t,df.minus_i_pos_rad_s,color="#6c4695",lw=1.2)
    integral.set_ylabel("−I_pos (rad s)")
    integral.set_xlabel("Time from recording start (s)")
    for ax in axes:
        ax.grid(alpha=.18)
        for start in starts.itertuples():
            ax.axvspan(start.start_s,start.end_s,color="#688da5",alpha=.08,lw=0)
        ax.set_xlim(min(t.min(),raw.time_s.min()),max(t.max(),raw.time_s.max()))
    fig.text(.115,.024,"Shading marks active angle control. Load-cell points retain spikes. Blank intervals indicate unavailable or inactive signals.",fontsize=9,color="#425865")
    return fig

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",help="Full run ID or unique prefix, e.g. 20261122T101110")
    parser.add_argument("--trial",type=int,help="One controller start within --run")
    parser.add_argument("--model",choices=["auto",*ESTIMATORS],default="auto")
    parser.add_argument("--png",action="store_true",help="Also create individual PNG figures")
    args=parser.parse_args()
    runs=pd.read_csv(ROOT/"runs.csv")
    if args.run:
        runs=runs[runs.run_id.str.startswith(args.run)]
        if len(runs)!=1:parser.error("Specify a unique run prefix from runs.csv")
    elif args.trial is not None:parser.error("--trial requires --run")
    out=ROOT/"figures"
    out.mkdir(exist_ok=True)
    suffix=("_start_"+str(args.trial) if args.trial is not None else "")+"_"+args.model
    target=out/((args.run or "all_runs")+suffix+".pdf")
    with PdfPages(target) as pdf:
        for run in runs.itertuples():
            fig=plot_run(run,args.model,args.trial)
            pdf.savefig(fig,dpi=170)
            if args.png or args.run:
                fig.savefig(out/(run.run_id+suffix+".png"),dpi=180)
            plt.close(fig)
    print("Saved",target)

if __name__=="__main__":
    main()
