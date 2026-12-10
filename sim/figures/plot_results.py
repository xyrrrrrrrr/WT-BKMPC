"""Build six publication figures from the archived measurements and certified library."""
import csv
import json
from pathlib import Path

import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, ConnectionPatch, Rectangle
from matplotlib.ticker import MultipleLocator, ScalarFormatter
from matplotlib.transforms import ScaledTranslation
import numpy as np
from PIL import Image, ImageChops

from figures.style import COLORS, STYLES, WALL, FORBIDDEN, EXPORT, apply_style

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "results"
METHODS = ("proposed", "nominal", "robust", "linear")
COMPARISON = (*METHODS, "feedback")
LABELS = dict(proposed="WT-BKMPC",nominal="Nominal",robust="Robust tube",linear="Linear mixed",
              feedback="SafEDMD feedback",uniform="Uniform outer")
BLUE, ORANGE, GRAY = COLORS["proposed"], COLORS["robust"], "#454545"


def read(name):
    with (DATA/name).open(encoding="utf8",newline="") as file:
        return list(csv.DictReader(file))


def meta(name):
    return json.loads((DATA/name).read_text(encoding="utf8"))


def ar(rows, key):
    return np.array([float(r[key]) for r in rows])


def grouped(rows):
    groups={}
    for row in rows:
        groups.setdefault(row["trial"],[]).append(row)
    return groups


def canvas(count,height):
    fig,axes=plt.subplots(1,count,figsize=(7.1,height),constrained_layout=True,
                         gridspec_kw={"wspace":.17 if count==3 else .13})
    fig.get_layout_engine().set(rect=(0, 0, 1, .90))
    return fig,axes


def panel(ax,title,x,y):
    ax.set(title=title,xlabel=x,ylabel=y)


def shared(fig, handles, labels, *, top=1.03):
    return fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,top),
                      ncol=len(handles),columnspacing=.95,handlelength=1.85,handletextpad=.36)


def style_line(color,ls="-",marker=None):
    return Line2D([],[],color=color,ls=ls,lw=1.4,marker=marker,ms=3)


def method_legend(fig, reference=False):
    handles=[style_line(COLORS[m],STYLES[m]) for m in COMPARISON]
    labels=[LABELS[m] for m in COMPARISON]
    if reference:
        handles.append(style_line("#888888",":"))
        labels.append(r"Reference $y_k^r$")
    shared(fig,handles+[style_line(WALL,"--")],labels+["State wall"])


def trace(ax,x,y,method,**opts):
    ax.plot(x,y,linestyle=STYLES[method],color=COLORS[method],lw=1.48,**opts)


def shade_wall(ax,upper,lower=None,axis="y"):
    lim=ax.get_ylim() if axis=="y" else ax.get_xlim()
    band,line=(ax.axhspan,ax.axhline) if axis=="y" else (ax.axvspan,ax.axvline)
    for value,start,end in [(upper,upper,lim[1]),(lower,lim[0],lower)]:
        if value is not None and lim[0]<value<lim[1]:
            band(start,end,**FORBIDDEN)
            line(value,ls="--",color=WALL,lw=1.3,zorder=3)
    (ax.set_ylim if axis=="y" else ax.set_xlim)(lim)


def check_annotation_clearance(axis, items, renderer):
    """Check annotation and inset footprints against the visible data in their parent."""
    boxes = [item.get_window_extent(renderer) for item in items]
    panel_box = axis.get_window_extent(renderer)
    collision_count = 0
    for box in boxes:
        for line in axis.lines:
            path = line.get_transform().transform_path(line.get_path())
            stroke = renderer.points_to_pixels(line.get_linewidth()) / 2
            if line.get_linestyle() not in ("None", "", " "):
                collision_count += int(path.intersects_bbox(box.padded(stroke), filled=False))
            if line.get_marker() not in (None, "None", "", " "):
                pad = renderer.points_to_pixels(line.get_markersize() + line.get_markeredgewidth()) / 2
                collision_count += int(any(box.padded(pad).contains(x, y) for x, y in path.vertices))
    return {
        "annotation_data_overlaps": collision_count,
        "annotation_pair_overlaps": sum(bool(a.overlaps(b)) for i, a in enumerate(boxes) for b in boxes[i+1:]),
        "annotations_outside_panel": sum(not (panel_box.contains(*b.min) and panel_box.contains(*b.max))
                                         for b in boxes),
    }


def savefig(fig,name,qa, *, checked_panels=()):
    if checked_panels:
        # Keep the style's tight crop and padding while exporting the exact design size.
        pad = EXPORT["pad_inches"]
        width, height = fig.get_size_inches()
        fig.get_layout_engine().set(w_pad=pad+.012, h_pad=pad+.012)
        fig.add_artist(Rectangle((pad, pad), width-2*pad, height-2*pad,
                                 transform=fig.dpi_scale_trans, fill=False, edgecolor="none"))
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    clearance = {label: check_annotation_clearance(ax, items, renderer)
                 for label, ax, items in checked_panels}
    plots=[axis.get_window_extent(renderer) for axis in fig.axes]
    legends=[legend.get_window_extent(renderer) for legend in fig.legends]
    legends.extend(ax.get_legend().get_window_extent(renderer) for ax in fig.axes if ax.get_legend())
    titles=[ax.title.get_window_extent(renderer) for ax in fig.axes if ax.get_title()]
    # Every displayed curve, tube, and marker is clipped to its own axes.
    # Disjoint axes/legend rectangles therefore certify zero legend/data overlap.
    overlaps=sum(bool(legend.overlaps(plot)) for legend in legends for plot in plots)
    title_overlaps=sum(bool(legend.overlaps(title)) for legend in legends for title in titles)
    pdf=HERE/(name+".pdf")
    try:
        fig.savefig(pdf,metadata={"Creator":"Tube-Based Bilinear Koopman MPC"},**EXPORT)
    except PermissionError:
        if checked_panels:
            raise
        pdf=HERE/(name+"_updated.pdf")
        fig.savefig(pdf,metadata={"Creator":"Tube-Based Bilinear Koopman MPC"},**EXPORT)
    fig.savefig(HERE/(name+".png"),dpi=300,**EXPORT)
    with Image.open(HERE/(name+".png")) as png:
        px=png.size
        if checked_panels:
            rgb = png.convert("RGB")
            ink = ImageChops.difference(rgb, Image.new("RGB", px, "white")).getbbox()
            margins = [ink[0], ink[1], px[0]-ink[2], px[1]-ink[3]]
    with fitz.open(pdf) as doc:
        page=doc[0]
        outside=sum(not (page.rect+(-1,-1,1,1)).contains(fitz.Rect(b[:4]))
                    for b in page.get_text("blocks"))
        qa[name]=dict(design_inches=fig.get_size_inches().tolist(),dpi=300,png_px=px,
                      pdf_inches=[page.rect.width/72,page.rect.height/72],
                      text_bounds_errors=outside,legend_data_overlaps=overlaps,legends=len(legends),
                      legend_title_overlaps=title_overlaps,
                      pdf_file=pdf.name,
                      embedded_rasters=len(page.get_images()),vector_paths=len(page.get_drawings()),
                      unicode_replacement="\ufffd" in page.get_text())
        if checked_panels:
            fonts = {}
            for xref, _, _, font, *_ in page.get_fonts():
                _, ext, _, program = doc.extract_font(xref)
                fonts[font] = ext == "ttf" and program[:4] in (b"\x00\x01\x00\x00", b"true", b"ttcf")
            check = qa[name]
            check.update(annotation_checks=clearance, embedded_truetype=fonts,
                         png_ink_margins_px=margins)
            check["pass"] = bool(
                fonts and all(fonts.values()) and min(margins) > 1
                and np.allclose(check["pdf_inches"], [width, height], atol=1e-5, rtol=0)
                and tuple(px) == (round(width*300), round(height*300))
                and not any((overlaps, title_overlaps, outside, check["embedded_rasters"],
                             check["unicode_replacement"]))
                and all(not any(values.values()) for values in clearance.values()))
    plt.close(fig)


def input_curves(audit):
    from bench1_2d.system import Oscillator
    from refine import archived_library
    from common.experiments import table
    s=Oscillator()
    lib=archived_library(s)
    # Same state, initial support radius, and input grid as the archived scan.
    state=s.lift(np.array([.07,.32]))
    rows=[]
    for u in np.linspace(-1.,1.,121):
        result={"u":u,"wbar":lib.wbar}
        for method in ("proposed","uniform"):
            total,support=0.03,0.03
            first=lib.coefficients(state,np.array([u]),support,method)
            for _ in range(audit["N"]):
                c=lib.coefficients(state,np.array([u]),support,method)
                total=c["a"]*total+c["d"]+c["cap"]
                support=c["a"]*support+c["d"]+lib.wbar
            result.update({method+"_tauN":total,method+"_a":first["a"],method+"_risk":first["risk"]})
        rows.append(result)
    table("round3_input_curves.csv",rows)
    return rows


def input_figure(qa,audit,coverage):
    rows=input_curves(audit)
    u=ar(rows,"u")
    fig,(a,b)=canvas(2,2.65)
    right=a.twinx()
    right.grid(False)
    h1,=a.plot(u,ar(rows,"proposed_a"),color=GRAY,ls="-.",lw=1.4)
    h2,=right.plot(u,ar(rows,"proposed_tauN"),color=BLUE,lw=1.55)
    h3,=right.plot(u,ar(rows,"uniform_tauN"),color=ORANGE,ls="--",lw=1.4)
    panel(a,"(a) Input-dependent contraction and terminal tube",r"$\bar u$",r"$a_i(\bar u)$")
    right.set_ylabel(r"$\tau_N(\bar u)$")
    risk,cap=ar(rows,"proposed_risk"),ar(rows,"wbar")
    h4,=b.plot(u,risk,color=BLUE,lw=1.55)
    h5,=b.plot(u,cap,ls=":",color=GRAY)
    b.fill_between(u,risk,cap,color="#E8F3FC",edgecolor="none",zorder=0)
    b.set_ylim(0,1.14*max(cap))
    shrink=100*(1-np.mean([t["ratio"] for t in coverage["all_steps"]]))
    b.text(0,.5*(risk.mean()+cap.mean()),f"{shrink:.1f}% tighter than $\\bar w$",
           ha="center",va="center",fontsize=8)
    panel(b,"(b) One-step innovation radius vs. support cap",r"$\bar u$",r"$\tilde w_i,\ \bar w$")
    shared(fig,[h1,h2,h3,h4,h5],[r"$a_i$",r"$\tau_N$",r"$\tau_N^{\mathrm{unif}}$",
                                  r"$\tilde w_i$",r"$\bar w$"])
    savefig(fig,"fig1_input_dependence",qa)


def propagation_figure(qa, target_coverage):
    rows,raw=read("propagation.csv"),read("propagation_raw.csv")
    step=ar(rows,"step").astype(int)
    mixed,support=ar(rows,"tau"),ar(rows,"support")
    trials = sorted({int(r["trial"]) for r in raw})
    errors = {(int(r["step"]), int(r["trial"])): float(r["error"]) for r in raw}
    if len(errors) != len(raw) or len(errors) != len(step)*len(trials):
        raise ValueError("Expected one archived error per prediction step and trial")
    samples = np.array([[errors[i, trial] for trial in trials] for i in step])
    exceed = samples > mixed[:, None]
    covered = int((~exceed.any(axis=0)).sum())
    if not np.all(np.isfinite(samples)) or not np.allclose((~exceed).mean(axis=1), ar(rows,"coverage")):
        raise ValueError("Raw errors and archived per-step coverage disagree")
    fig,(a,b)=canvas(2,2.65)
    h1,=a.plot(step,mixed,"o-",ms=3,color=BLUE)
    h2,=a.plot(step,support,"s--",ms=3,color=ORANGE)
    h3,=a.plot(step,ar(rows,"tau_inf"),":",color=GRAY)
    a.fill_between(step,mixed,support,color="#E8F3FC",edgecolor="none")
    a.yaxis.set_major_locator(MultipleLocator(.025))
    b.boxplot(samples.T,
              positions=step,widths=.32,flierprops={"marker":".","markersize":1.8,"alpha":.36})
    b.plot(step,mixed,"o-",ms=3,color=BLUE)
    b.margins(y=.24)
    b.set_ylim(bottom=-.002)
    note = b.text(.975,.97,f"Joint coverage: {100*covered/len(trials):.1f}% "
                  f"({covered}/{len(trials)}, target $\\geq$ {100*target_coverage:.0f}%)",
                  transform=b.transAxes,ha="right",va="top",fontsize=7.5)
    annotations = [note]
    for row_index in np.flatnonzero(exceed.any(axis=1)):
        i = step[row_index]
        values = samples[row_index, exceed[row_index]]
        # Separate coincident crosses in display space; both data coordinates stay exact.
        for j, error in enumerate(values):
            dx = 5.7 * (j - (len(values)-1)/2)
            b.plot(i, error, marker="x", ls="none", color="#CC3311", ms=4.5, mew=1.1, zorder=6,
                   transform=b.transData + ScaledTranslation(dx/72, 0, fig.dpi_scale_trans))
        text_y = max(values) + .24*np.ptp(b.get_ylim())
        label = b.text(i-.40, text_y, f"{len(values)}/{len(trials)} exceed",
                       color="#A22D13", fontsize=7.5, va="bottom")
        annotations.append(label)
        b.annotate("", xy=(i,max(values)), xytext=(i,text_y),
                   arrowprops=dict(arrowstyle="-", color="#9A5545", lw=.5, shrinkA=2, shrinkB=4))
    for axis in (a,b):
        axis.set_xticks(step,labels=[str(i) for i in step])
    panel(a,"(a) Mixed and support tubes",r"Prediction step $i$",r"Tube radius ($P$-norm)")
    panel(b,"(b) Monte Carlo error",r"Prediction step $i$",r"$\|\delta_i\|_P$")
    shared(fig,[h1,h2,h3],[r"$\tau_i$ (Mixed)",r"$\bar\tau_i$ (Support)",
                           r"$\bar\tau_\infty$ (Invariant bound)"], top=.988)
    name = "fig2_tube_propagation"
    savefig(fig, name, qa, checked_panels=[("monte_carlo", b, annotations)])
    qa[name].update(trials=len(trials), joint_covered=covered, target=target_coverage,
                    exceed_per_step=exceed.sum(axis=1).tolist(),
                    exceed_samples=[dict(step=int(step[i]), trial=trials[j], error=samples[i,j])
                                    for i,j in zip(*np.nonzero(exceed))],
                    cross_spacing_display_pt=5.7, y_min=float(b.get_ylim()[0]))


def oscillator_figure(qa,audit):
    data={m:grouped(read("oscillator_"+m+".csv")) for m in COMPARISON}
    wall=audit["state_b"][0]

    def rank(trial):
        peak={m:max(ar(data[m][trial],"next0")[:5]) for m in COMPARISON}
        wt=data["proposed"][trial]
        extent=max(ar(wt,"center10")[:3]+ar(wt,"tau1")[:3])
        return (peak["nominal"]>wall>=peak["proposed"],data["robust"][trial][0]["flag"]=="full",
                extent>=wall-.04,peak["proposed"]-peak["robust"],extent)

    selected=max(data["proposed"],key=rank)
    fig,(a,b)=canvas(2,2.75)
    for m in COMPARISON:
        rows=data[m][selected]
        x=np.r_[float(rows[0]["x0"]),ar(rows,"next0")]
        y=np.r_[float(rows[0]["x1"]),ar(rows,"next1")]
        k=np.arange(len(x))
        trace(a,x[1:7],y[1:7],m,marker="o",ms=2.1)
        trace(b,k,x,m)
        if m in ("proposed","robust"):
            key="tau1" if m=="proposed" else "support1"
            for row in rows[:3]:
                if row["flag"]=="full":
                    xy=(float(row["center10"]),float(row["center11"]))
                    radius=float(row[key])
                    a.add_patch(Circle(xy,radius,fc=COLORS[m],ec="none",alpha=.06))
                    a.add_patch(Circle(xy,radius,fill=False,ec=COLORS[m],lw=.68,
                                       ls="-" if m=="proposed" else "--"))
        if m=="nominal":
            mask=x[1:7]>wall
            a.scatter(x[1:7][mask],y[1:7][mask],marker="x",color=WALL,s=24,zorder=7)
            mask=x>wall
            b.scatter(k[mask],x[mask],marker="x",color=WALL,s=24,zorder=7)
    a.set_xlim(wall-.43,wall+.028)
    a.set_ylim(-.02,max(ar(data["nominal"][selected],"next1"))+.11)
    b.set_ylim(min(b.get_ylim()[0],wall-.12),max(b.get_ylim()[1],wall+.028))
    shade_wall(a,wall,axis="x")
    shade_wall(b,wall)
    panel(a,"(a) Phase portrait and mixed tubes",r"$p$",r"$q$")
    panel(b,r"(b) Closed-loop position $p_k$",r"Control step $k$",r"$p_k$")
    method_legend(fig)
    savefig(fig,"fig3_closed_loop_phase",qa)
    return selected


def stress_figure(qa):
    rows=read("stress.csv")
    summary=meta("stress_summary.json")
    fig,(a,b,c)=canvas(3,2.60)
    fig.get_layout_engine().set(rect=(0, 0, 1, .86))
    k=ar(rows,"k")
    j=ar(rows,"J")
    a.semilogy(k,np.maximum(j,1e-10),color=BLUE)
    a.set_ylim(1e-10,max(j)*1.4)
    actual=ar(rows,"cost")
    t=k+1
    bound=summary["bound"]
    h1,=b.semilogy(k,np.maximum(actual,1e-6),color=BLUE)
    h2,=b.semilogy(k,np.cumsum(actual)/t,ls="-.",color=GRAY)
    h3,=b.semilogy(k,(np.sqrt(j[0]/t)+np.sqrt(bound))**2,ls="--",color=ORANGE)
    h4=b.axhline(bound,ls=":",color=GRAY)
    b.set_ylim(1e-6,b.get_ylim()[1])
    short=rows[:7]
    h5,=c.plot(ar(short,"k"),ar(short,"next_error"),"o-",ms=3,color="#242424")
    h6,=c.plot(ar(short,"k"),ar(short,"tau1"),"s--",ms=3,color=BLUE)
    h7,=c.plot(ar(short,"k"),ar(short,"support1"),":",color=ORANGE)
    annotations = []
    checked_panels = [("recovery", c, annotations)]
    if summary["trigger"] is not None and summary["recovery"] is not None:
        lo,hi=summary["trigger"]-.35,summary["recovery"]-.35
        c.axvspan(lo,hi,color="#FCEBD7",zorder=0)
        c.margins(y=.30)
        annotations.append(c.text(.04,.97,f"Backup ({summary['elapsed_steps']} steps $\\leq N-1$)",
                                  transform=c.transAxes,ha="left",va="top",fontsize=7.5))
    c.set_ylim(bottom=-.01)

    # The end-of-step error at k=0 triggers the backup at the next control step.
    first = short[0]
    k0, error, radius = (float(first[key]) for key in ("k", "next_error", "tau1"))
    if not np.allclose([error, radius], [summary["first_measured_error"], summary["first_mixed_radius"]]):
        raise ValueError("Stress summary and archived trigger sample disagree")
    gap = error-radius
    if gap > 0:
        zoom = c.inset_axes([.025, .60, .35, .255], zorder=5)
        zoom.set(xlim=(k0-.24, k0+.64), ylim=(radius-.65*gap, error+1.55*gap),
                 xticks=[], yticks=[])
        zoom.grid(False)
        for spine in zoom.spines.values():
            spine.set(color="#777777", linewidth=.55)
        zoom_labels = [zoom.text(.50, .95, rf"Trigger ($k={k0:g}$)", transform=zoom.transAxes,
                                 ha="center", va="top", fontsize=6.6)]
        for value, marker, color in ((error, "o", h5.get_color()), (radius, "s", BLUE)):
            zoom.plot(k0, value, marker=marker, color=color, ms=3, ls="none")
            zoom_labels.append(zoom.annotate(f"{value:.4f}", xy=(k0,value), xytext=(4.5,0),
                                             textcoords="offset points", va="center", color=color,
                                             fontsize=6.5))
        annotations.append(zoom)
        checked_panels.append(("trigger_inset", zoom, zoom_labels))
        c.add_artist(ConnectionPatch(xyA=(0,0), coordsA=zoom.transAxes,
                                     xyB=(k0,(error+radius)/2), coordsB=c.transData,
                                     color="#777777", lw=.55, shrinkB=2, zorder=1.6))
    panel(a,"(a) Nominal descent",r"Control step $k$",r"$J_k$")
    panel(b,"(b) Performance bounds",r"Control step $k$",r"$\ell_k$")
    panel(c,"(c) Backup recovery",r"Control step $k$",r"Error / radius ($P$-norm)")
    shared(fig,[h1,h2,h3,h4,h5,h6,h7],[r"$\ell_k$",r"$\frac{1}{T}\sum\ell_k$","Average bound",
            r"Asymptotic bound $(c_Q+c_R)\bar\tau_\infty^2$",r"$\|\delta_{1|k}\|_P$",
            r"$\tau_{1|k}$",r"$\bar\tau_{1|k}$"], top=.988)
    name = "fig4_lyapunov_backup"
    savefig(fig, name, qa, checked_panels=checked_panels)
    qa[name].update(y_min=float(c.get_ylim()[0]), disturbance_step=int(k0), error=error, mixed_radius=radius,
                    error_minus_radius=gap, backup_step=summary["trigger"], full_step=summary["recovery"])


def archived_propagation_and_backup():
    """Redraw these two figures and write their QA next to the figures."""
    apply_style(plt)
    qa = {}
    propagation_figure(qa, target_coverage=.80)
    stress_figure(qa)
    passed = all(entry["pass"] for entry in qa.values())
    report = dict(figures=qa, pass_all=passed,
                  sources=["propagation.csv", "propagation_raw.csv", "stress.csv", "stress_summary.json"])
    (HERE/"figure_qa.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    if not passed:
        raise RuntimeError("See sim/figures/figure_qa.json for figure QA failures")


def ablation_figure(qa,audit):
    perf={r["name"]:r for r in read("performance.csv")}
    sweeps=read("sensitivity.csv")
    wt,outer=perf["oscillator_proposed"],perf["oscillator_uniform"]
    fig,(a,b,c)=canvas(3,2.60)
    positions=np.arange(2)
    b_wt=a.bar(positions-.17,[100,100],.31,color=BLUE)
    factors=[100*float(outer[m])/float(wt[m]) for m in ("tauN","stage")]
    b_uniform=a.bar(positions+.17,factors,.31,color=ORANGE)
    for bars in (b_wt,b_uniform):
        a.bar_label(bars,fmt="%.1f",padding=2,fontsize=7)
    a.set_xticks(positions,[r"$\tau_N$",r"$\overline{\ell}$"])
    a.set_ylim(0,1.19*max(factors+[100]))
    panel(a,"(a) Input-scheduling ablation",r"Metric",r"Relative value (WT-BKMPC = 100%)")
    samples={int(r["M"]):r for r in sweeps if float(r["alpha"])==audit["alpha"]}
    rr=[samples[k] for k in sorted(samples)]
    h1,=b.semilogx(ar(rr,"M"),ar(rr,"raw_ratio"),":",color=GRAY)
    h2,=b.semilogx(ar(rr,"M"),ar(rr,"capped_ratio"),"o-",ms=3,color=BLUE)
    h3=b.axhline(1,color=ORANGE,ls="--",lw=1)
    panel(b,"(b) Calibration sample budget",r"$M_{\mathrm{cal}}$",r"$\tilde w_i/\bar w$")
    runs=[perf[f"oscillator_alpha{k:02d}"] for k in (5,10,15)]+[wt]
    alpha=100*ar(runs,"alpha")
    h4,=c.plot(alpha,ar(runs,"stage"),"o-",ms=3,color=BLUE)
    a2=c.twinx()
    a2.grid(False)
    h5,=a2.plot(alpha,ar(runs,"initial_full_pct"),"s--",ms=3,color=ORANGE)
    a2.set_ylabel("First-step feasibility (%)")
    a2.set_ylim(min(ar(runs,"initial_full_pct"))-2,102.5)
    c.set_xticks(alpha)
    panel(c,"(c) Risk-budget Pareto trade-off",r"$\alpha$ (%)",r"$\overline{\ell}$")
    shared(fig,[b_wt,b_uniform,h1,h2,h3,h4,h5],
           ["WT-BKMPC","Uniform",r"Raw $\tilde w_i$", "Capped","Cap",r"$\overline{\ell}$","First-step feasible"])
    savefig(fig,"fig5_ablation",qa)


def robot_figure(qa):
    audit=meta("unicycle_audit.json")
    groups={m:grouped(read("unicycle_"+m+".csv")) for m in COMPARISON}
    upper,lower=audit["state_b"][1],-audit["state_b"][4]

    def rank(trial):
        peaks={m:max(ar(groups[m][trial],"next1")) for m in COMPARISON}
        return (peaks["nominal"]>upper>=peaks["proposed"] and peaks["feedback"]>upper,
                peaks["nominal"]>upper>=peaks["proposed"],peaks["proposed"]<=upper,
                peaks["proposed"]-peaks["robust"],min(peaks["nominal"],peaks["feedback"])-upper)

    selected=max(groups["nominal"],key=rank)
    fig,(a,b)=canvas(2,2.75)
    k=np.arange(audit["steps"]+1)
    offset=k*audit["cruise"]*audit["dt"]
    yshow=[]
    for m in COMPARISON:
        rows=groups[m][selected]
        x=offset+np.r_[float(rows[0]["x0"]),ar(rows,"next0")]/audit["longitudinal_scale"]
        y=np.r_[float(rows[0]["x1"]),ar(rows,"next1")]
        yshow.extend(y)
        trace(a,x,y,m)
        trace(b,k,y,m)
        if m in ("nominal","feedback"):
            violation=(y>upper)|(y<lower)
            a.scatter(x[violation],y[violation],s=22,marker="x",color=WALL,zorder=8)
            b.scatter(k[violation],y[violation],s=22,marker="x",color=WALL,zorder=8)
    ref=np.asarray(audit["reference"])[:len(k)]
    a.plot(offset+ref[:,0]/audit["longitudinal_scale"],ref[:,1],color="#888888",ls=":",lw=1.15)
    b.plot(k,ref[:,1],color="#888888",ls=":",lw=1.15)
    a.set_ylim(min(yshow+[upper])-.007,max(yshow+[upper])+.009)
    b.set_xlim(0,min(8,k[-1]))
    bend=[float(y) for m in COMPARISON for y in ar(groups[m][selected][:8],"next1")]
    b.set_ylim(min(bend+[upper])-.008,max(bend+[upper])+.009)
    for axis in (a,b):
        shade_wall(axis,upper,lower)
    panel(a,"(a) Corridor trajectories",r"Longitudinal position $x$ (m)",r"Lateral position $y$ (m)")
    panel(b,"(b) Bend detail",r"Control step $k$",r"Lateral position $y$ (m)")
    method_legend(fig,reference=True)
    savefig(fig,"fig6_unicycle_corridor",qa)
    return selected


def make():
    apply_style(plt)
    qa={}
    audit=meta("oscillator_audit.json")
    cover=meta("coverage.json")
    input_figure(qa,audit,cover)
    propagation_figure(qa, target_coverage=1-audit["alpha"])
    oscillator=oscillator_figure(qa,audit)
    stress_figure(qa)
    ablation_figure(qa,audit)
    robot=robot_figure(qa)
    errors=sum(r["legend_data_overlaps"]+r["legend_title_overlaps"]+r["text_bounds_errors"]+r["embedded_rasters"]
               +int(r["unicode_replacement"]) for r in qa.values())
    (DATA/"figure_qa.json").write_text(json.dumps(dict(figures=qa,phase_trial=int(oscillator),
         corridor_trial=int(robot),pass_all=errors==0),indent=2),encoding="utf8")
    if errors:
        raise RuntimeError(f"{errors} figure QA failures")
    return qa


def three_phase_figures():
    """Draw envelopes of verified horizon slices projected at each arrival step."""
    from three_phase import METHODS, ThreePhaseOscillator, ThreePhaseUnicycle, replay_tubes
    from common.experiments import table

    apply_style(plt)
    qa=meta("figure_qa.json")
    checks=qa["figures"]
    budget_path=DATA/"solver_budget_comparison.csv"
    budgets={(r["benchmark"],r["method"]):r for r in read(budget_path.name)
             if int(r["Pmax"])>5} if budget_path.exists() else {}
    cases=meta("round4_execution.json")["cases"]
    names={"proposed":"WT-BKMPC","robust":"SafEDMD-Tube","linear":"Linear Mixed-Tube",
           "nominal":"Nominal BKMPC"}
    ref_color="#696969"
    band_colors={"proposed":"#004488","robust":"#D55E00"}
    all_slices=[]
    all_bands=[]
    qa["tube_envelopes"]={}
    for plant in (ThreePhaseOscillator(),ThreePhaseUnicycle()):
        case=plant.name
        info=cases[case]
        planar=plant.n==2
        coordinate=0 if planar else 1
        upper,lower=info["upper_wall"],info["lower_wall"]
        refs=np.array(info["ref"])
        k=np.arange(info["steps"]+1)
        audit=meta(case+"_audit.json")
        forward=k*audit["cruise"]*audit["dt"] if not planar else k
        sources={m:budgets.get((case,m),{}).get("name",f"round4_{case}_{m}") for m in METHODS}
        runs={m:grouped(read(sources[m]+".csv")) for m in METHODS}

        def rank(trial):
            wt=runs["proposed"][trial]
            robust=runs["robust"][trial]
            nominal=runs["nominal"][trial]
            return (all(r["flag"]=="full" and r["state_violation"]=="0" for r in wt),
                    any(r["state_violation"]=="1" for r in nominal),
                    sum(r["flag"]=="full" for r in robust),
                    sum(r["state_violation"]=="1" for r in nominal))

        trial_key="phase_trial" if planar else "corridor_trial"
        selected=str(qa[trial_key]) if trial_key in qa else max(runs["nominal"],key=rank)
        fig,ax=plt.subplots(figsize=(3.5,2.75),constrained_layout=True)
        fig.get_layout_engine().set(rect=(0,0,1,.83))
        diagnostic={}
        for method in METHODS:
            rows=runs[method][selected]
            actual=np.r_[float(rows[0][f"x{coordinate}"]),ar(rows,f"next{coordinate}")]
            if planar:
                abscissa=k
            else:
                longitudinal=np.r_[float(rows[0]["x0"]),ar(rows,"next0")]
                abscissa=forward+longitudinal/audit["longitudinal_scale"]
            trace(ax,abscissa,actual,method,zorder=4)
            if method=="nominal":
                violated=np.r_[False,ar(rows,"state_violation").astype(bool)]
                ax.scatter(abscissa[violated],actual[violated],marker="x",c=WALL,s=18,zorder=8)
            if method not in band_colors:
                continue
            budget=budgets.get((case,method))
            if budget is not None:
                plant.Pmax,plant.Bmax=int(budget["Pmax"]),int(budget["Bmax"])
            slices=replay_tubes(plant,method,rows,info["peak"])
            all_slices.extend(slices)
            lo=np.full(len(k),np.nan)
            hi=np.full(len(k),np.nan)
            lo[0]=hi[0]=actual[0]
            for step in k[1:]:
                candidates=[record for record in slices if record["step"]==step]
                if candidates:
                    lo[step]=min(record["lower"] for record in candidates)
                    hi[step]=max(record["upper"] for record in candidates)
                all_bands.append(dict(benchmark=case,method=method,trial=int(selected),step=step,
                                      x=abscissa[step],lower=lo[step],upper=hi[step]))
            color=band_colors[method]
            linestyle="-" if method=="proposed" else "--"
            ax.fill_between(abscissa,lo,hi,color=color,alpha=.18 if method=="proposed" else .10,
                            linewidth=0,zorder=2)
            for edge in (lo,hi):
                ax.plot(abscissa,edge,color=color,ls=linestyle,lw=.8,zorder=3)
            ax.vlines(abscissa[2::2],lo[2::2],hi[2::2],color=color,alpha=.43,lw=.45,zorder=3)
            available=np.isfinite(hi)
            gaps=upper-hi[(k>=8)&(k<16)&available]
            diagnostic[method]=dict(covered_steps=int(available[1:].sum()),
                                    middle_min_gap=float(gaps.min()) if len(gaps) else None,
                                    middle_median_gap=float(np.median(gaps)) if len(gaps) else None)
        qa["tube_envelopes"][case]=diagnostic
        ax.plot(forward,refs[:,coordinate],ls=(0,(4,2)),color=ref_color,lw=1.05,zorder=2)
        ax.set_xlim(forward[0]-.025*forward[-1],forward[-1]*1.025)
        ax.set_ylim(ax.get_ylim()[0],max(ax.get_ylim()[1],info["peak"]+(.09 if planar else .025)))
        shade_wall(ax,upper,lower)
        ax.set_xlabel(r"Control step $k$" if planar else r"Longitudinal position $x$ (m)")
        ax.set_ylabel(r"Position $p_k$" if planar else r"Lateral position $y$ (m)")
        boundaries=np.interp([7.5,15.5],k,forward)
        for boundary in boundaries:
            ax.axvline(boundary,color="#A0A0A0",ls=(0,(2,3)),lw=.65,zorder=1)
        for left,right,label in zip(np.r_[forward[0],boundaries],np.r_[boundaries,forward[-1]],
                                    ("Safe","Infeasible ref.","Safe")):
            ax.text((left+right)/2,.97,label,transform=ax.get_xaxis_transform(),
                    ha="center",va="top",fontsize=7)
        handles=[style_line(COLORS[m],STYLES[m]) for m in METHODS]
        handles.extend([style_line(ref_color,"--"),style_line(WALL,"--")])
        labels=[names[m] for m in METHODS]+[r"Reference $p_k^r$" if planar else r"Reference $y_k^r$","State wall"]
        fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,1.025),
                   ncol=3,columnspacing=.85,handlelength=1.6,handletextpad=.3)
        name="fig3_closed_loop_phase" if planar else "fig6_unicycle_corridor"
        savefig(fig,name,checks)
        qa[trial_key]=int(selected)
        qa.setdefault("trajectory_sources",{})[case]=sources
    table("plotted_tube_slices.csv",all_slices)
    table("plotted_tube_envelopes.csv",all_bands)
    failures=("legend_data_overlaps","legend_title_overlaps","text_bounds_errors","embedded_rasters","unicode_replacement")
    qa["pass_all"]=not any(entry[key] for entry in checks.values() for key in failures)
    (DATA/"figure_qa.json").write_text(json.dumps(qa,indent=2),encoding="utf8")
    return checks
