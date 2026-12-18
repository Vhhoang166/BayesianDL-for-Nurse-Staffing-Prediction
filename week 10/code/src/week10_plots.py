"""Main-report figures for the Week 10 benchmark."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np
import pandas as pd


COLORS = {
    "Persistence": "#7A8B99", "Seasonal naive (7-day)": "#A9B5BE", "AutoReg": "#5B7FA3",
    "SARIMA": "#7B5AA6", "Ridge": "#2E7D78", "Lasso": "#45A3A3",
    "Decision Tree": "#8D6E63", "Random Forest": "#D17A22",
    "Gradient Boosting": "#B64A3A", "SVR": "#4C956C", "MLP": "#173F5F",
}
DISPLAY = {"AutoReg": "Linear AR(p)"}


def display_name(model: str) -> str:
    return DISPLAY.get(model, model)


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 13,
        "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
        "savefig.dpi": 220,
    })


def training_fit_figure(rows, daily, fits, predictions, path):
    """Separate the final-refit diagnostic from Q4 forecast trajectories."""
    shown = ["AutoReg", "SARIMA", "Random Forest", "MLP"]
    fig, axes = plt.subplots(len(rows), 2, figsize=(14, 3.3*len(rows)+1.1), squeeze=False, sharey="row")
    for (left, right), row in zip(axes, rows):
        actual = daily.loc[daily.PROVNUM.eq(row.provider_id)].sort_values("date")
        development = actual.loc[actual.date.between("2024-01-15", "2024-09-30")]
        q4 = actual.loc[actual.date.between("2024-10-01", "2024-12-22")]
        left.plot(development.date, development.CNA_minutes_per_resident_day, color="black", lw=1.4, label="Actual")
        right.plot(q4.date, q4.CNA_minutes_per_resident_day, color="black", lw=1.4)
        for model in shown:
            training = fits.loc[fits.facility.eq(row.provider_id) & fits.model.eq(model)].sort_values("date")
            forecast = predictions.loc[predictions.facility.eq(row.provider_id) & predictions.model.eq(model)
                                       & predictions.horizon.eq(1)].sort_values("date")
            left.plot(training.date, training.fitted_prediction, lw=.9, alpha=.85, color=COLORS[model], label=display_name(model))
            right.plot(forecast.date, forecast.prediction, lw=1, color=COLORS[model])
        label = f"{row.size_group.title()}: {row.provider_id} | {row.facility_name[:45]}"
        left.set_title(label + "\nJan-Sep: how the model fits the data it learned from", loc="left", fontsize=10)
        right.set_title("Oct-Dec: actual staffing and next-day forecasts", loc="left", fontsize=11)
        for ax in (left, right):
            ax.set_ylabel("CNA minutes\nper resident-day")
            ax.grid(alpha=.18)
            ax.tick_params(axis="x", labelrotation=25, labelsize=8)
        right.set_facecolor("#fff9f2")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5,.95), ncol=5, frameon=False)
    fig.suptitle("Fitting past data is not the same as forecasting new days", fontweight="bold", fontsize=14)
    fig.text(.5, .01, "Left: in-sample diagnostic only; the model learned from all Jan-Sep data.\n"
             "Right: saved next-day forecasts, updated with new actual observations; no model refitting on Q4.", ha="center", fontsize=10)
    fig.tight_layout(rect=(0,.06,1,.90))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def create_all(result_dir: Path) -> list[Path]:
    style()
    figure_dir = result_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    # Overwrite our named outputs; leave any user-added figures untouched.
    predictions = pd.read_csv(result_dir / "week10_predictions.csv", dtype={"facility": str}, parse_dates=["forecast_origin", "date"])
    selected = pd.read_csv(result_dir / "week10_selected_facilities.csv", dtype={"provider_id": str})
    daily = pd.read_csv(result_dir / "week10_selected_daily_outcomes.csv", dtype={"PROVNUM": str}, parse_dates=["date"])
    fits = pd.read_csv(result_dir / "week10_training_fit_diagnostics.csv", dtype={"facility": str}, parse_dates=["date"])
    horizon = pd.read_csv(result_dir / "week10_metrics_by_horizon.csv")
    facility = pd.read_csv(result_dir / "week10_metrics_by_facility.csv", dtype={"facility": str})
    outputs = []

    fig, ax = plt.subplots(figsize=(11, 4.2))
    steps = [
        (.12, "Jan-Jun\ninitial fit", "#DCEAF3"),
        (.37, "Jul-Sep\nchoose settings\nusing H1 error", "#DDEFE8"),
        (.62, "Jan-Sep\nfinal refit", "#D5ECE7"),
        (.87, "Oct-Dec\ncheck forecasts\non Q4 data", "#F7E6D4"),
    ]
    for x, label, color in steps:
        ax.text(x, .66, label, ha="center", va="center", fontsize=11,
                transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=.65", facecolor=color, edgecolor="white"))
    for (left, _, _), (right, _, _) in zip(steps[:-1], steps[1:]):
        ax.annotate("", xy=(right-.105, .66), xytext=(left+.105, .66), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="->", color="#2E7D78", lw=2))
    ax.annotate("Own CNA history", xy=(.12, .18), xycoords="axes fraction", ha="center", fontweight="bold")
    ax.annotate("Facility-specific model", xy=(.50, .18), xycoords="axes fraction", ha="center", fontweight="bold")
    ax.annotate("H1 ... H10", xy=(.86, .18), xycoords="axes fraction", ha="center", fontweight="bold")
    ax.annotate("", xy=(.39, .18), xytext=(.22, .18), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", color="#2E7D78", lw=2))
    ax.annotate("", xy=(.77, .18), xytext=(.61, .18), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", color="#2E7D78", lw=2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_yticks([]); ax.set_xticks([])
    ax.set_title("First, learn what each facility's own history can tell us", loc="left", fontweight="bold")
    fig.tight_layout(); path=figure_dir/"01_experimental_design.png"; fig.savefig(path,bbox_inches="tight"); plt.close(fig); outputs.append(path)

    representatives = selected.sort_values("certified_beds").groupby("size_group", sort=False).nth(2).reset_index()
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    shown = ["AutoReg", "SARIMA", "Random Forest", "MLP"]
    for ax, row in zip(axes, representatives.itertuples(index=False)):
        sub = predictions.loc[predictions["facility"].eq(row.provider_id) & predictions["horizon"].eq(1)]
        actual = daily.loc[
            daily["PROVNUM"].eq(row.provider_id) & daily["date"].between("2024-08-01", "2024-12-22")
        ].sort_values("date")
        ax.plot(actual["date"], actual["CNA_minutes_per_resident_day"], color="black", lw=1.35, label="Actual")
        ax.axvline(pd.Timestamp("2024-10-01"), color="#B64A3A", ls="--", lw=1.3, label="Q4 boundary")
        ax.axvspan(pd.Timestamp("2024-10-01"), pd.Timestamp("2024-12-22"), color="#F7E6D4", alpha=.22)
        for model in shown:
            m = sub.loc[sub["model"].eq(model)].sort_values("date")
            ax.plot(m["date"], m["prediction"], color=COLORS[model], lw=1.0, alpha=.9, label=display_name(model))
        ax.set_title(f"{row.size_group.title()}: {row.facility_name} ({int(row.certified_beds)} beds)", loc="left")
        ax.set_ylabel("CNA minutes\nper resident-day"); ax.grid(alpha=.18)
    axes[0].legend(ncol=6, frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Pre-Q4 history helps explain where rolling one-day forecasts succeed and fail", fontweight="bold", x=.08, ha="left")
    fig.tight_layout(rect=(0,0,1,.97)); path=figure_dir/"02_representative_facility_forecasts.png"; fig.savefig(path,bbox_inches="tight"); plt.close(fig); outputs.append(path)

    fixed_origin = pd.Timestamp("2024-11-01")
    # This teaching example uses the same middle-bed-count medium facility as
    # the other figures, not a facility chosen for a favorable forecast.
    example = representatives.loc[representatives.size_group.eq("medium")].iloc[0]
    fixed = predictions.loc[predictions.facility.eq(example.provider_id)
                            & predictions.model.eq("AutoReg")
                            & predictions.forecast_origin.eq(fixed_origin)].sort_values("horizon")
    dates = fixed.date
    next_day = predictions.loc[predictions.facility.eq(example.provider_id)
                               & predictions.model.eq("AutoReg")
                               & predictions.horizon.eq(1)
                               & predictions.date.isin(dates)].sort_values("date")
    if len(fixed) != 10 or len(next_day) != 10:
        raise ValueError("The H1/H10 example needs ten matching dates.")
    if not np.isclose(fixed.prediction.iloc[0], next_day.prediction.iloc[0]):
        raise ValueError("Both example paths must start with the same H1 forecast.")
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True, sharey=True)
    for ax, path, color, heading, note in zip(axes, [next_day, fixed],
            ["#2E7D78", "#5B7FA3"],
            ["Daily H1: see today's actual staffing, then forecast tomorrow",
             "Fixed origin: forecast all ten days from November 1"],
            ["Actual Nov 2 → forecast Nov 3; actual Nov 3 → forecast Nov 4; and so on.",
             "Forecast H1 → input for H2 → input for H3 → ... → H10. No new actuals enter the path."]):
        ax.plot(dates, fixed.actual, color="black", marker="o", lw=2, label="Actual staffing")
        ax.plot(path.date, path.prediction, color=color, marker="o", lw=2.2, label="AR(p) forecast")
        ax.set_title(heading, loc="left", fontsize=12, fontweight="bold", pad=30)
        ax.text(0, 1.01, note, transform=ax.transAxes, fontsize=9, va="bottom")
        ax.set_ylabel("CNA minutes\nper resident-day")
        ax.legend(frameon=False, loc="upper right", ncol=2)
        ax.grid(alpha=.2)
    axes[-1].set_xticks(dates, [d.strftime("%b %d") for d in dates], rotation=30, ha="right")
    axes[-1].set_xlabel("The same ten future days (November 2-11)")
    fig.suptitle("A daily update gets new information; a ten-day path does not", fontweight="bold", fontsize=14)
    fig.text(.5, .93, f"Same model, same facility: {example.provider_id} | {example.facility_name}", ha="center", fontsize=10)
    fig.text(.5, .01, "The black actual line is shown for comparison. In the fixed-origin panel, the model cannot use it.\n"
             "Neither panel refits model parameters on Q4; this is one illustration, not an accuracy comparison.", ha="center", fontsize=10)
    fig.tight_layout(rect=(0,.07,1,.88), h_pad=3)
    path=figure_dir/"09_daily_h1_vs_fixed_origin_h10.png"; fig.savefig(path,bbox_inches="tight"); plt.close(fig); outputs.append(path)
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.5), sharex=True)
    for ax, row in zip(axes, representatives.itertuples(index=False)):
        sub = predictions.loc[
            predictions["facility"].eq(row.provider_id) & predictions["forecast_origin"].eq(fixed_origin)
        ].sort_values("horizon")
        actual = sub.loc[sub["model"].eq("AutoReg")]
        ax.plot(actual["horizon"], actual["actual"], color="black", marker="o", lw=2.1, label="Actual future")
        for model in shown:
            model_path = sub.loc[sub["model"].eq(model)]
            ax.plot(model_path["horizon"], model_path["prediction"], color=COLORS[model], marker="o", ms=3.5,
                    lw=1.4, label=display_name(model))
        ax.set_title(f"{row.size_group.title()}: {row.facility_name} ({int(row.certified_beds)} beds)", loc="left")
        ax.set_ylabel("CNA minutes\nper resident-day"); ax.grid(alpha=.2)
    axes[0].legend(ncol=5, frameon=False, fontsize=8, loc="upper right")
    axes[-1].set_xticks(range(1,11)); axes[-1].set_xlabel("Days ahead from fixed origin November 1 (H1-H10)")
    fig.suptitle("A fixed-origin path shows how multi-step forecast errors propagate through H1-H10", fontweight="bold", x=.08, ha="left")
    fig.tight_layout(rect=(0,0,1,.97)); path=figure_dir/"03_fixed_origin_multistep_paths.png"; fig.savefig(path,bbox_inches="tight"); plt.close(fig); outputs.append(path)

    fig, ax = plt.subplots(figsize=(13, 6))
    highlights = ["AutoReg", "Random Forest", "MLP", "Persistence"]
    for model in COLORS:
        sub=horizon.loc[horizon.model.eq(model)].sort_values("horizon")
        main = model in highlights
        ax.plot(sub.horizon,sub.mae,marker="o" if main else None,
                lw=2.5 if main else 1, label=display_name(model) if main else None,
                color=COLORS[model] if main else "#B9C2C9", alpha=1 if main else .55,
                zorder=3 if main else 1)
    for index, model in enumerate(highlights):
        values=horizon.loc[horizon.model.eq(model)].set_index("horizon").mae
        pct=100*(values.loc[10]/values.loc[1]-1)
        ax.text(1.035, .9-index*.17,
                f"{display_name(model)}\nH1 {values.loc[1]:.2f} → H10 {values.loc[10]:.2f}\n{pct:+.0f}% error",
                transform=ax.transAxes, color=COLORS[model], fontsize=11, va="top")
    ax.text(1.035,.16,"Other seven models\nare shown in light gray.",transform=ax.transAxes,fontsize=10,color="#677985")
    ax.set_xticks(range(1,11)); ax.set_xlabel("Forecast horizon (days ahead)"); ax.set_ylabel("Mean absolute error")
    ax.grid(alpha=.2); ax.legend(ncol=2,frameon=False,loc="upper left")
    ax.set_title("Looking farther ahead usually means more forecast error", loc="left", fontweight="bold")
    fig.text(.08,.015,"Same target dates for every horizon (Oct 10-Dec 22). All settings were chosen using H1 validation error.",fontsize=10)
    fig.subplots_adjust(right=.76,bottom=.14,top=.88)
    path=figure_dir/"04_forecast_horizon_degradation.png"; fig.savefig(path,bbox_inches="tight"); plt.close(fig); outputs.append(path)

    key=[1,3,7,10]; facility_key=facility.loc[facility.horizon.isin(key)]
    means=facility_key.groupby(["model","horizon"]).mae.agg(["mean","std","count"]).reset_index(); means["se95"]=1.96*means["std"]/np.sqrt(means["count"])
    overall_best=horizon.groupby("model").mae.mean().idxmin()
    fig, axes = plt.subplots(1,4,figsize=(14,5.8),sharey=True)
    comparison_models = ["Persistence", "AutoReg", "SARIMA", "Ridge", "Lasso", "Decision Tree", "Random Forest", "MLP"]
    rng=np.random.default_rng(202410)
    short={"Persistence":"Persist.","AutoReg":"AR(p)","SARIMA":"SARIMA","Ridge":"Ridge","Lasso":"Lasso","Decision Tree":"Tree","Random Forest":"RF","MLP":"MLP"}
    for ax,h in zip(axes,key):
        sub=facility_key.loc[facility_key.horizon.eq(h)]
        for idx,model in enumerate(comparison_models):
            values=sub.loc[sub.model.eq(model),"mae"].to_numpy()
            ax.scatter(idx+rng.normal(0,.045,len(values)),values,s=18,alpha=.5,color=COLORS[model])
            ax.plot([idx-.22,idx+.22],[np.median(values)]*2,color=COLORS[model],lw=3)
        ax.set_xticks(range(len(comparison_models)),[short[m] for m in comparison_models],rotation=55,ha="right")
        ax.set_title(f"H{h}",fontweight="bold"); ax.grid(axis="y",alpha=.18)
    axes[0].set_ylabel("Facility MAE; line = median")
    fig.suptitle(f"{display_name(overall_best)} has the lowest observed aggregate MAE, but facility results overlap",x=.06,ha="left",fontweight="bold")
    fig.tight_layout(rect=(0,0,1,.95)); path=figure_dir/"05_model_comparison_key_horizons.png"; fig.savefig(path,bbox_inches="tight"); plt.close(fig); outputs.append(path)

    matrix=facility.groupby(["facility","facility_name","model"]).apply(lambda x: np.average(x.mae,weights=x.n_predictions),include_groups=False).rename("mae").reset_index().pivot(index=["facility","facility_name"],columns="model",values="mae")
    matrix=matrix[list(COLORS)]
    info=selected.set_index("provider_id")
    rank={"small":0,"medium":1,"large":2}
    matrix=matrix.iloc[sorted(range(len(matrix)),key=lambda j:(rank[info.loc[matrix.index[j][0],"size_group"]],matrix.index[j][0]))]
    extra=matrix.sub(matrix.min(axis=1),axis=0)
    for relative, values, filename in [(True,extra,"06_facility_model_heterogeneity.png"),
                                       (False,matrix,"06b_facility_absolute_mae.png")]:
        fig, ax=plt.subplots(figsize=(14,8))
        image=ax.imshow(values.values,aspect="auto",cmap="YlOrRd",
                        norm=PowerNorm(gamma=.5,vmin=0,vmax=extra.to_numpy().max()) if relative else None,
                        **({} if relative else {"vmin":0}))
        ax.set_xticks(range(len(matrix.columns)),[display_name(x) for x in matrix.columns],rotation=35,ha="right")
        labels=[f"{info.loc[i[0],'size_group'].title()} | {i[0]} | {i[1][:24]}" for i in matrix.index]
        ax.set_yticks(range(len(matrix)),labels,fontsize=8)
        for j,row in enumerate(matrix.to_numpy()):
            ax.text(int(np.nanargmin(row)),j,"★",ha="center",va="center",fontsize=14,color="#173F5F",fontweight="bold")
            if relative:
                for col,value in enumerate(values.iloc[j]):
                    label="0" if value==0 else ("<0.01" if value<.01 else f"{value:.2f}")
                    ax.text(col,j+.22,label,ha="center",va="center",fontsize=7,
                            color="white" if image.norm(value)>.65 else "#19324a")
        for boundary in [4.5,9.5]: ax.axhline(boundary,color="white",lw=3)
        fig.colorbar(image,ax=ax,label="Extra MAE above this facility's best observed model" if relative else "Absolute MAE across H1-H10")
        ax.set_title("The best observed model is not the same for every facility",loc="left",fontweight="bold")
        ax.set_xlabel("Stars mark retrospective Q4 winners, not deployment choices. "
                      +("Zero means the row's lowest MAE." if relative else "Lower absolute MAE is better."),fontsize=10)
        fig.tight_layout(); path=figure_dir/filename; fig.savefig(path,bbox_inches="tight"); plt.close(fig); outputs.append(path)

    chosen=["AutoReg","SVR","Random Forest","MLP"]
    size=facility.loc[facility.model.isin(chosen)].copy()
    summary=(size.groupby(["size_group","model"])
             .apply(lambda x: np.average(x.mae,weights=x.n_predictions),include_groups=False)
             .rename("abs_error").reset_index())
    fig,ax=plt.subplots(figsize=(9.5,5.5)); groups=["small","medium","large"]; x=np.arange(3); width=.19
    for j,model in enumerate(chosen):
        vals=[summary.loc[(summary.size_group.eq(g))&(summary.model.eq(model)),"abs_error"].iloc[0] for g in groups]
        ax.bar(x+(j-1.5)*width,vals,width,label=display_name(model),color=COLORS[model])
    ax.set_xticks(x,[g.title() for g in groups]); ax.set_ylabel("Mean absolute error across H1-H10\n(common target dates)"); ax.legend(frameon=False,ncol=2); ax.grid(axis="y",alpha=.18)
    ax.set_title("Forecast difficulty and model behavior differ across facility size groups",loc="left",fontweight="bold")
    fig.tight_layout(); path=figure_dir/"07_size_group_comparison.png"; fig.savefig(path,bbox_inches="tight"); plt.close(fig); outputs.append(path)
    path = figure_dir / "08_training_fit_and_q4_forecasts.png"
    training_fit_figure(list(representatives.itertuples(index=False)), daily, fits, predictions, path)
    outputs.append(path)
    appendix = figure_dir / "appendix_training_fit"
    appendix.mkdir(exist_ok=True)
    for row in selected.itertuples(index=False):
        training_fit_figure([row], daily, fits, predictions, appendix / f"{row.provider_id}_training_fit.png")
    return outputs
