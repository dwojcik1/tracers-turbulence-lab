"""
Polar view of orbits in magnetic latitude and local time.
"""

import numpy as np

CRAFT_COLORS = {'1': '#1f77b4', '2': '#d62728'}


def _xy(mlat, mlt) -> tuple:
    """Noon at the top and dawn on the right, for both hemispheres."""
    r, angle = 90 - np.abs(np.asarray(mlat, dtype=float)), np.radians((np.asarray(mlt, dtype=float) - 6) * 15)
    return r * np.cos(angle), r * np.sin(angle)


def polar_dial(tracks: list, south: bool, title: str = '', edge: float = 40.0, height: int = 560):
    """Tracks over one polar cap. tracks: [(name, color, track(), interval or None)]; the interval is drawn thick."""
    import plotly.graph_objects as go
    from sunearthlab.plots import lab_style
    fig = go.Figure()
    reach = 90 - edge
    circle = np.linspace(0, 24, 241)
    sign = '−' if south else ''
    for lat in np.arange(80, edge - 1, -10):
        x, y = _xy(np.full(241, lat), circle)
        fig.add_trace(go.Scatter(x=x, y=y, mode='lines', line=dict(color='black' if lat == edge else '#c8c8c8', width=1),
                                 showlegend=False, hoverinfo='skip'))
        if lat > edge:
            fig.add_annotation(x=(90 - lat) * np.cos(np.radians(45)), y=(90 - lat) * np.sin(np.radians(45)), showarrow=False,
                               text=f"{sign}{lat:.0f}°", font=dict(size=11, color='#666'), bgcolor='rgba(255,255,255,0.7)')
    for hour in range(0, 24, 3):
        x, y = _xy([90, edge], [hour, hour])
        fig.add_trace(go.Scatter(x=x, y=y, mode='lines', line=dict(color='#dddddd', width=1), showlegend=False,
                                 hoverinfo='skip'))
        xt, yt = _xy([edge - 0.06 * reach], [hour])
        name = {12: '12 h, noon', 0: '0 h'}.get(hour, f"{hour} h")
        fig.add_annotation(x=float(xt[0]), y=float(yt[0]), text=name, showarrow=False, font=dict(size=12, color='black'))

    def draw(place, width, name, color, legend):
        here = place[(place['mlat'] < 0) == south]
        here = here[here['mlat'].abs() > edge]
        if here.empty:
            return
        x, y = _xy(here['mlat'], here['mlt'])
        cut = np.nonzero(np.diff(here.index.values).astype('timedelta64[s]').astype(int) > 150)[0] + 1       # another orbit
        x, y = np.insert(x, cut, np.nan), np.insert(y, cut, np.nan)
        text = np.insert(np.array([f"{t:%H:%M} UT<br>{a:.1f}° MLAT, {h:.1f} h MLT<br>{z:.0f} km" for t, a, h, z in
                                   zip(here.index, here['mlat'], here['mlt'], here['alt'])], dtype=object), cut, '')
        fig.add_trace(go.Scatter(x=x, y=y, mode='lines', line=dict(color=color, width=width), name=name, showlegend=legend,
                                 opacity=1 if width > 2 else 0.6, customdata=text,
                                 hovertemplate="%{customdata}<extra>" + name + "</extra>"))
        if width > 2:
            fig.add_trace(go.Scatter(x=x[-1:], y=y[-1:], mode='markers', marker=dict(size=10, color=color), name=name,
                                     showlegend=False, hoverinfo='skip'))
    for name, color, place, interval in tracks:
        if interval is None:
            draw(place, 2.2, name, color, True)
        else:
            draw(place, 1.2, f"{name}, orbit around it", color, False)
            draw(interval, 4.5, name, color, True)
    lab_style(fig, height=height, title=title)
    fig.update_layout(width=height, margin=dict(l=10, r=10, t=46, b=10), title_font_size=16, hovermode='closest',
                      legend=dict(x=0.0, y=0.0, xanchor='left', yanchor='bottom', bgcolor='rgba(255,255,255,0.85)'))
    span = [-1.14 * reach, 1.14 * reach]
    fig.update_xaxes(range=span, visible=False, scaleanchor='y', scaleratio=1, constrain='domain')
    fig.update_yaxes(range=span, visible=False, constrain='domain')
    return fig
