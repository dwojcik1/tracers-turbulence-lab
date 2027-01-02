"""
A request: the chosen products with their spacecraft and interval, their names, size limits and the link that reopens them.

A request is {'items': [item, ...]} with item = {inst, product, probe, coord, trange}: every product has its own
spacecraft (probe), coordinates and time range. An uploaded file is {'items': [], 'file': name}.
"""

import streamlit as st

from sunearthlab.errors import DataError

from tracers_data import INSTRUMENTS, MISSION_START, SPACECRAFT, coordinates, craft, expected_samples, spec_label

MAX_SAMPLES = 8_000_000      # per product: keeps a free Streamlit Cloud instance within memory
MAX_TOTAL_SAMPLES = 16_000_000   # all products of a request together
MAX_ITEMS = 16               # products in one request
TIME_FORMAT = '%Y-%m-%d %H:%M:%S'
_LINK_FMT = '%Y-%m-%dT%H:%M:%S'
_LINK_HINT = "Copy the link again from Share Link in the sidebar, or choose the data in the form."


def go_to(page: str):
    """Open a page by its key in streamlit_app.py and keep the loaded request in the address."""
    st.switch_page(st.session_state['pages'][page], query_params=share_params() or None)


def request_item(inst: str, product: str, probe: str, coord: str, trange) -> dict:
    coords = coordinates(inst, product, probe)
    return {'inst': inst, 'product': product, 'probe': probe, 'coord': coord if coord in coords else coords[0],
            'trange': list(trange)}


def interval_text(trange) -> str:
    t0, t1 = trange
    n = 16 if t0[17:] == t1[17:] == '00' else 19      # seconds only when there are any
    return f"{t0[:n]} – {t1[11:n] if t0[:10] == t1[:10] else t1[:n]}"


def item_label(it: dict, when: bool = True) -> str:
    return ", ".join(x for x in (craft(it['probe']), spec_label(it), it['coord'].upper(),
                                 interval_text(it['trange']) if when else "") if x)


def common_value(items: list, field: str):
    """The value all items share, else None."""
    return items[0][field] if items and all(it[field] == items[0][field] for it in items) else None


def share_params() -> dict:
    """Request as address parameters. One spacecraft and interval for all products give the short form
    (sc, t0, t1, p=mag.db.fac); otherwise each p holds all of its own."""
    req = st.session_state.get('request')
    if not st.session_state.get('data_loaded') or not req or req.get('file') or not req.get('items'):
        return {}
    items = req['items']
    iso = lambda t: t.replace(' ', 'T')
    code = lambda it: ".".join(x for x in (it['inst'], it['product'], it['coord']) if x)
    probe, trange = common_value(items, 'probe'), common_value(items, 'trange')
    if probe and trange:
        return {'sc': probe, 't0': iso(trange[0]), 't1': iso(trange[1]), 'p': [code(it) for it in items]}
    return {'p': ["~".join((code(it), it['probe'], iso(it['trange'][0]), iso(it['trange'][1]))) for it in items]}


def request_from_link():
    """The request in the address, or None. Raises DataError for a malformed link."""
    from datetime import datetime
    qp = st.query_params
    codes = qp.get_all('p')
    short = {'sc', 't0', 't1'} <= set(qp.keys())
    if not codes or not (short or all(c.count('~') == 3 for c in codes)):
        return None
    items = []
    for code in codes[:MAX_ITEMS]:
        parts = code.split('~')
        if len(parts) == 4:
            name, probe, a, b = parts
        elif short:
            name, probe, a, b = code, qp.get('sc'), qp.get('t0'), qp.get('t1')
        else:
            raise DataError(f"cannot read the product '{code}'", _LINK_HINT)
        inst, product, coord = (name.split('.') + ['', ''])[:3]
        if inst not in INSTRUMENTS or product not in INSTRUMENTS[inst].products:
            raise DataError(f"unknown product '{name}'", _LINK_HINT)
        if coord not in INSTRUMENTS[inst].coords[product]:
            raise DataError(f"unknown coordinate system '{coord}' for {INSTRUMENTS[inst].short}", _LINK_HINT)
        if probe not in SPACECRAFT:
            raise DataError(f"unknown spacecraft '{probe}'", _LINK_HINT)
        try:
            t0, t1 = (datetime.strptime(t, _LINK_FMT) for t in (a, b))
        except (TypeError, ValueError):
            raise DataError(f"cannot read the times '{a}' and '{b}'", _LINK_HINT) from None
        if not t0 < t1:
            raise DataError("the interval ends before it starts", _LINK_HINT)
        if t0.date() < MISSION_START or t1.date() > datetime.now().date():
            raise DataError(f"the interval must lie between {MISSION_START} and today", _LINK_HINT)
        items.append(request_item(inst, product, probe, coord, (t0.strftime(TIME_FORMAT), t1.strftime(TIME_FORMAT))))
    return {'items': items}


def share_link() -> str:
    from urllib.parse import urlencode
    base = (st.context.url or '').split('?')[0]
    return f"{base}?{urlencode(share_params(), doseq=True)}"


def request_summary(req: dict) -> tuple:
    """(products, spacecraft, time) strings; the last two are empty when the products differ in them."""
    if req.get('file'):
        return req['file'], '', ''
    items = st.session_state.get('loaded_items') or req['items']
    probe, trange, coord = (common_value(items, f) for f in ('probe', 'trange', 'coord'))
    if probe and trange:
        products = " + ".join(spec_label(it) + (f", {it['coord'].upper()}" if not coord and it['coord'] else "") for it in items)
        return products, craft(probe), interval_text(trange)
    return f"{len(items)} products", ", ".join(craft(p) for p in sorted({it['probe'] for it in items})), ''


def sample_count(it: dict) -> float:
    import pandas as pd
    return expected_samples(it, (pd.Timestamp(it['trange'][1]) - pd.Timestamp(it['trange'][0])).total_seconds())


def _too_large(it: dict) -> DataError | None:
    """Why a product is not loaded because of its size, if it is not."""
    import pandas as pd
    hours = (pd.Timestamp(it['trange'][1]) - pd.Timestamp(it['trange'][0])).total_seconds() / 3600
    longest = INSTRUMENTS[it['inst']].max_hours
    if hours > longest:
        return DataError(f"{item_label(it)}: {hours:.3g} h is more than the {longest:g} h of {INSTRUMENTS[it['inst']].short} "
                         "data this app loads at once", "Check the dates or choose a shorter interval, such as one pass.")
    if sample_count(it) > MAX_SAMPLES:
        return DataError(f"{item_label(it)}: about {sample_count(it):,.0f} samples, more than the {MAX_SAMPLES:,} this "
                         "app handles", "Choose a shorter interval.")
    return None


def request_problems(items: list) -> list:
    problems = [msg for it in items if (msg := _too_large(it))]
    if not problems and (total := sum(sample_count(it) for it in items)) > MAX_TOTAL_SAMPLES:
        problems.append(DataError(f"the products together have about {total:,.0f} samples, more than the "
                                  f"{MAX_TOTAL_SAMPLES:,} this app holds at once", "Remove some or shorten their intervals."))
    if len(items) > MAX_ITEMS:
        problems.append(DataError(f"{len(items)} products are more than the {MAX_ITEMS} this app loads at once",
                                  "Remove some from the load list."))
    return problems
