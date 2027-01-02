"""
A request: the chosen products with their spacecraft and interval, and the link that reopens them.

A request is {'items': [item, ...]} with item = {inst, product, probe, coord, trange}: every product has its own
spacecraft (probe), coordinates and time range.
"""

import streamlit as st

from sunearthlab.errors import DataError
from sunearthlab.session.address import LINK_HINT, link_interval
from sunearthlab.session.requests import ItemRequests, common_value

from session.products import load_product, neighbor_pass
from tracers_data import INSTRUMENTS, SPACECRAFT, coordinates, expected_samples, prefetch, product_label, spec_label


def request_item(inst: str, product: str, probe: str, coord: str, trange) -> dict:
    coords = coordinates(inst, product, probe)
    return {'inst': inst, 'product': product, 'probe': probe, 'coord': coord if coord in coords else coords[0],
            'trange': list(trange)}


def _seconds(it: dict) -> float:
    import pandas as pd
    return (pd.Timestamp(it['trange'][1]) - pd.Timestamp(it['trange'][0])).total_seconds()


class TracersRequests(ItemRequests):
    product_field = 'product'
    max_items = 16
    earlier_help = "Same products for the pass before, or for the interval just before when it is not a pass"
    later_help = "Same products for the pass after, or for the interval just after when it is not a pass"

    def load_item(self, it: dict) -> dict:
        return load_product(it['inst'], it['product'], it['probe'], tuple(it['trange']), it['coord'])

    def prefetch(self, items: list):
        prefetch(items)

    def product(self, it: dict) -> str:
        return spec_label(it)

    def product_tag(self, it: dict) -> str:
        return {'db': 'δB', 'b': 'full field'}.get(it['product']) or product_label(it['inst'], it['product']).split(',')[0]

    def samples(self, it: dict) -> float:
        return expected_samples(it, _seconds(it))

    def too_long(self, it: dict) -> DataError | None:
        inst, hours = INSTRUMENTS[it['inst']], _seconds(it) / 3600
        if hours > inst.max_hours:
            return DataError(f"{self.label(it)}: {hours:.3g} h is more than the {inst.max_hours:g} h of {inst.short} data this app "
                             "loads at once", "Check the dates or choose a shorter interval, such as one pass.")

    def neighbor(self, it: dict, direction: int):
        return neighbor_pass(it['probe'], it['trange'], direction)

    def fill_item(self, it: dict):
        S = st.session_state
        S["probes"], S["inst_key"], S["level"] = [it['probe']], it['inst'], INSTRUMENTS[it['inst']].level
        S[f"product_{it['inst']}"], S[f"coord_{it['inst']}_{it['product']}"] = it['product'], it['coord']

    def to_link(self, req: dict) -> dict:
        """One spacecraft and interval for all products give the short form (sc, t0, t1, p=mag.db.fac); otherwise each p
        holds all of its own."""
        items = req['items']
        iso = lambda t: t.replace(' ', 'T')
        code = lambda it: ".".join(x for x in (it['inst'], it['product'], it['coord']) if x)
        probe, trange = common_value(items, 'probe'), common_value(items, 'trange')
        if probe and trange:
            return {'sc': probe, 't0': iso(trange[0]), 't1': iso(trange[1]), 'p': [code(it) for it in items]}
        return {'p': ["~".join((code(it), it['probe'], iso(it['trange'][0]), iso(it['trange'][1]))) for it in items]}

    def from_link(self, query) -> dict | None:
        codes = query.get_all('p')
        short = {'sc', 't0', 't1'} <= set(query.keys())
        if not codes or not (short or all(c.count('~') == 3 for c in codes)):
            return None
        items = []
        for code in codes[:self.max_items]:
            parts = code.split('~')
            if len(parts) == 4:
                name, probe, a, b = parts
            elif short:
                name, probe, a, b = code, query.get('sc'), query.get('t0'), query.get('t1')
            else:
                raise DataError(f"cannot read the product '{code}'", LINK_HINT)
            inst, product, coord = (name.split('.') + ['', ''])[:3]
            if inst not in INSTRUMENTS or product not in INSTRUMENTS[inst].products:
                raise DataError(f"unknown product '{name}'", LINK_HINT)
            if coord not in INSTRUMENTS[inst].coords[product]:
                raise DataError(f"unknown coordinate system '{coord}' for {INSTRUMENTS[inst].short}", LINK_HINT)
            if probe not in SPACECRAFT:
                raise DataError(f"unknown spacecraft '{probe}'", LINK_HINT)
            items.append(request_item(inst, product, probe, coord, link_interval(a, b)))
        return {'items': items}
