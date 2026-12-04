"""Gradio Space: explore the three-element Windkessel model interactively.

Move the sliders and see the arterial pressure and flow waveforms the model
produces for those parameters. Runs on CPU.
"""

import numpy as np
import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from windkessel.sim import Params, simulate, analytic_mean_pressure


def plot(hr, sv, c, rp, zc):
    p = Params(hr_bpm=hr, stroke_volume_ml=sv, compliance=c,
               resistance=rp, impedance=zc, cycles=30)
    res = simulate(p)

    fig, ax = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    ax[0].plot(res["t"], res["P"], color="#b03030")
    ax[0].set_ylabel("Pressure (mmHg)")
    ax[0].set_title("Arterial pressure")
    ax[1].plot(res["t"], res["Q"], color="#3050b0")
    ax[1].set_ylabel("Flow (ml/s)")
    ax[1].set_xlabel("Time (s)")
    ax[1].set_title("Aortic inflow")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()

    summary = (
        f"SBP {res['sbp']:.1f} mmHg | DBP {res['dbp']:.1f} mmHg | "
        f"MAP {res['map']:.1f} mmHg | PP {res['pulse_pressure']:.1f} mmHg\n"
        f"analytic MAP {analytic_mean_pressure(p):.1f} mmHg"
    )
    return fig, summary


with gr.Blocks(title="Windkessel model explorer") as demo:
    gr.Markdown(
        "# Three-element Windkessel model\n"
        "Explore how arterial compliance, peripheral resistance, and "
        "characteristic impedance shape the pressure waveform. "
        "Synthetic model output, not patient data."
    )
    with gr.Row():
        with gr.Column():
            hr = gr.Slider(50, 100, value=72, label="Heart rate (bpm)")
            sv = gr.Slider(50, 100, value=70, label="Stroke volume (ml)")
            c = gr.Slider(0.8, 2.6, value=1.5, step=0.05, label="Compliance C (ml/mmHg)")
            rp = gr.Slider(0.6, 1.6, value=1.0, step=0.02, label="Resistance Rp (mmHg·s/ml)")
            zc = gr.Slider(0.02, 0.12, value=0.05, step=0.005, label="Impedance Zc (mmHg·s/ml)")
        with gr.Column():
            fig = gr.Plot()
            summary = gr.Textbox(label="Summary", lines=3)
    for s in (hr, sv, c, rp, zc):
        s.change(plot, [hr, sv, c, rp, zc], [fig, summary])
    demo.load(plot, [hr, sv, c, rp, zc], [fig, summary])

if __name__ == "__main__":
    demo.launch()
