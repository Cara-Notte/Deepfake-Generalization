"""Charts for the findings tab, drawn from the saved result files."""

import altair as alt
import pandas as pd

MODELS = {"efficientnet": "EfficientNet-B0", "swin": "Swin-Tiny"}
COLORS = alt.Scale(domain=list(MODELS.values()), range=["#2A62B8", "#C26A00"])
INK, MUTED, GRID = "#17262B", "#506269", "#D5DDE0"


def _style(chart):
    return (chart.configure(font="Schibsted Grotesk", background="#F6F8F8", padding={"left": 16, "right": 20, "top": 14, "bottom": 14})
            .configure_view(stroke=None)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=GRID, domain=False, ticks=False,
                            labelFontSize=13, titleFontSize=13, titleFontWeight="normal", labelPadding=8, labelLimit=0)
            .configure_title(color=INK, fontSize=15, fontWeight=600, anchor="start")
            .configure_legend(labelColor=INK, labelFontSize=13, title=None, orient="top", symbolStrokeWidth=3))


def _auc(title="AUROC"):
    return alt.Y("auc:Q", title=title, scale=alt.Scale(domain=[0.3, 1]), axis=alt.Axis(values=[0.3, 0.5, 0.7, 0.9]))


def load(results):
    """Mean score per model, image set and noise level. Clean internal scores use the full test split."""
    data = pd.concat([pd.read_csv(results / "internal_test.csv"), pd.read_csv(results / "df40.csv")])
    data["model"] = data.model.map(MODELS)
    data["split"] = data.test_set.map(lambda name: "DF40" if name == "df40" else "Familiar images")
    columns = ["auc", "accuracy", "fake_recall", "real_recall"]
    clean = data[(data.noise == 0) & (data.test_set != "internal_test_sample")][["model", "split", *columns]]
    noise = (data[data.test_set != "internal_test_full"].rename(columns={"noise": "level"})
             .groupby(["model", "split", "level"], as_index=False)[columns].mean())
    return clean, noise


def transfer_chart(data):
    x = alt.X("split:N", title=None, sort=["Familiar images", "DF40"], axis=alt.Axis(labelAngle=0, labelFontSize=14),
              scale=alt.Scale(padding=0.35))
    base = alt.Chart(data).encode(
        x=x, y=_auc(), color=alt.Color("model:N", scale=COLORS),
        tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("split:N", title="Images"),
                 alt.Tooltip("auc:Q", title="AUROC", format=".3f")])
    labels = alt.Chart(data[data.split == "DF40"]).mark_text(align="left", dx=12, fontSize=14, color=INK).encode(
        x=x, y="auc:Q", text=alt.Text("auc:Q", format=".2f"))
    return _style((base.mark_line(strokeWidth=2.5) + base.mark_circle(size=110, opacity=1) + labels).properties(height=330))


def noise_chart(noise, split):
    base = alt.Chart(noise[noise.split == split]).encode(
        x=alt.X("level:Q", title="Added noise", axis=alt.Axis(values=[0, 0.01, 0.03, 0.05], format=".2f", grid=False)),
        y=_auc(), color=alt.Color("model:N", scale=COLORS),
        tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("level:Q", title="Noise"),
                 alt.Tooltip("auc:Q", title="AUROC", format=".3f")])
    layered = base.mark_line(strokeWidth=2.5) + base.mark_circle(size=80, opacity=1)
    return _style(layered.properties(height=300, title=split))
