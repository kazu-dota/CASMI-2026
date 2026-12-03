"""Issue #55: EntropyAnalogRanker whose spectra of one molecule are combined by averaging.

The Issue #21 ranker weights a neighbour structure by the maximum, over the molecule's query
spectra, of its entropy similarity. Here, within each polarity, a neighbour's weight is the
mean over that polarity's query spectra of its best similarity in each spectrum's top-K list
(0 when it is not in a spectrum's list): a structure must match the spectra at every
collision energy, not just one. Polarities are still combined by the maximum. Nothing is
learned; everything else (neighbour search, candidates, Tanimoto voting) is unchanged.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from competition.chem import neutral_mass
from competition.entropy_ranker import EntropyAnalogRanker


class QmeanEntropyRanker(EntropyAnalogRanker):
    def rank(self, queries: pd.DataFrame, scenarios: list[str], policy) -> dict:
        # (scenario, molecule, mode) -> one {key: best sim} per query spectrum
        per_spec: dict[tuple[str, str, str], dict[int, dict[str, float]]] = defaultdict(dict)
        for sc, qi, keys, sims in self.neighbours(queries, scenarios, policy):
            mol, mode = queries.molecule_id[qi], queries.ionization_mode[qi]
            best = per_spec[(sc, mol, mode)].setdefault(qi, {})
            for key, sim in zip(keys, sims, strict=True):
                if key is not None and sim > best.get(key, 0.0):
                    best[key] = float(sim)
        # every query spectrum counts, also one without any neighbour
        n_spec = queries.groupby(["molecule_id", "ionization_mode"]).size().to_dict()

        neigh: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
        for (sc, mol, mode), specs in per_spec.items():
            n = n_spec[(mol, mode)]
            tot: dict[str, float] = defaultdict(float)
            for best in specs.values():
                for key, sim in best.items():
                    tot[key] += sim
            out = neigh[(sc, mol)]
            for key, s in tot.items():
                out[key] = max(out.get(key, 0.0), s / n)

        masses, mkeys = {}, {}
        for mol, grp in queries.groupby("molecule_id"):
            ms = [neutral_mass(mz, a) for mz, a in zip(grp.precursor_mz, grp.adduct, strict=True)]
            ms = [x for x in ms if x]
            masses[mol] = float(np.median(ms)) if ms else None  # as in AnalogRanker.rank
            mkeys[mol] = grp.mkey.iloc[0]

        result: dict[str, dict[str, list[str]]] = {sc: {} for sc in scenarios}
        for sc in scenarios:
            for mol, mass in masses.items():
                drop = policy.pool_keys_to_drop(mkeys[mol], sc)
                result[sc][mol] = self._score(mass, neigh.get((sc, mol), {}), drop)
        return result
