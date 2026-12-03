"""Live use of the server's GPU(s): how busy, memory, temperature, power, the last minutes as a chart, and
which processes (of any user) hold GPU memory. Refreshes by itself every 2 seconds."""
from __future__ import annotations

import os
from datetime import datetime

import pandas as pd
import streamlit as st

from app import charts, ui

ui.page_header("GPU", "Live use of the server's GPU, refreshed every 2 seconds. It shows every job on the "
                      "server, not only this app.")
sampler = ui.gpu_sampler()


def _gb(mib: float) -> str:
    return f"{mib / 1024:.1f}"


@st.fragment(run_every=2)
def live() -> None:
    snap = sampler.latest()
    if snap is None:
        st.info("No NVIDIA GPU found on this machine (nvidia-smi is not available).")
        return
    history = sampler.readings()
    for g in snap.gpus:
        with st.container(border=True):
            st.markdown(f"**GPU {g.index}** · {g.name}")
            m = st.columns(4)
            m[0].metric("Busy", f"{g.utilization:.0f} %" if g.utilization is not None else "–",
                        help="Share of the last moment in which the GPU was running work.")
            m[1].metric("Memory used", f"{_gb(g.memory_used_mib)} / {_gb(g.memory_total_mib)} GB",
                        delta=f"{_gb(g.memory_free_mib)} GB free", delta_color="off", delta_arrow="off")
            m[2].metric("Temperature", f"{g.temperature:.0f} °C" if g.temperature is not None else "–")
            m[3].metric("Power", f"{g.power_draw:.0f} W" if g.power_draw is not None else "–",
                        delta=f"limit {g.power_limit:.0f} W" if g.power_limit else None, delta_color="off",
                        delta_arrow="off")
            rows = [(datetime.fromtimestamp(s.time), series, value)
                    for s in history for x in s.gpus if x.index == g.index
                    for series, value in (("GPU busy", x.utilization), ("Memory used", x.memory_percent))
                    if value is not None]
            if len(rows) > 2:
                st.altair_chart(charts.gpu_history(pd.DataFrame(rows, columns=["time", "series", "value"])),
                                width="stretch")
            else:
                st.caption("Collecting readings for the chart…")

    st.markdown("**Processes using the GPU**")
    if not snap.processes:
        st.caption("None: the GPU is idle.")
    else:
        me = os.getpid()
        table = pd.DataFrame([{"GPU": p.gpu, "user": p.user, "memory (GB)": round(p.memory_mib / 1024, 2),
                               "running for": p.running_for,
                               "process": ("this app · " if p.pid == me else "") + p.command,
                               "pid": p.pid} for p in snap.processes])
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={"process": st.column_config.TextColumn(width="large"),
                                    "pid": st.column_config.NumberColumn(format="%d")})
    st.caption(f"Read at {datetime.fromtimestamp(snap.time):%H:%M:%S}. The chart shows up to the last 15 "
               "minutes; readings pause when nobody has used the app for 5 minutes.")


live()
