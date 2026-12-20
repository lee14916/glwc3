"""Shared processing, analysis, and plotting helpers for the N-sigma paper."""

import hashlib
import inspect
import json

import h5py
import matplotlib as mpl
import numpy as np
import util_Nsgm as yn


PAPER_STYLE = {
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.linewidth": 0.8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.size": 2,
    "ytick.minor.size": 2,
    "xtick.minor.width": 0.6,
    "ytick.minor.width": 0.6,
    "legend.fontsize": 8,
    "lines.linewidth": 1.0,
    "lines.markeredgewidth": 1.0,
    "lines.markersize": 3.5,
    "errorbar.capsize": 3,
}


def paper_style(overrides=None):
    return PAPER_STYLE | (overrides or {})


def apply_paper_style(overrides=None):
    mpl.rcParams.update(paper_style(overrides))


def sigma_literature_values(study, channel):
    """Convert a quoted measurement to MeV without merging distinct studies."""
    entry = study['values'][channel]
    scale = entry.get('scale', 1.0)
    value = entry['value'] * scale
    if 'error_total' in entry:
        minus = plus = entry['error_total'] * scale
    elif 'errors' in entry:
        error = np.linalg.norm(entry['errors']) * scale
        minus, plus = error, error
    else:
        minus = entry['error_minus'] * scale
        plus = entry['error_plus'] * scale
    if not np.all(np.isfinite([value, minus, plus])) or min(minus, plus) < 0:
        raise ValueError(f"Invalid uncertainty in {study['id']}: {channel}")
    return value, minus, plus


def plot_sigma_literature(studies, channel, groups):
    """Group by extraction method; marker fill encodes lattice-spacing status."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    by_id = {study['id']: study for study in studies}
    ids = [key for group in groups for key in group['ids']]
    if len(set(ids)) != len(ids) or len(by_id) != len(studies):
        raise ValueError('Duplicate literature IDs')
    styles = {
        'direct': ('green', 'o'),
        'fh': ('blue', 's'),
        'chiral': ('orange', 'D'),
        'phenomenology': ('#555555', '^'),
        'photoproduction': ('#555555', '^'),
    }
    labels = {'piN': r'$\sigma_{\pi N}$ [MeV]', 's': r'$\sigma_s$ [MeV]',
              'c': r'$\sigma_c$ [MeV]'}
    limits = {'piN': (28, 72), 's': (10, 75), 'c': (40, 120)}
    with mpl.rc_context(paper_style({'text.usetex': False, 'font.family': 'serif'})):
        width = 3.5
        # Model-dependent photoproduction extractions need their own linear scale.
        panels = [[group for group in groups if group['method'] != 'photoproduction']]
        photo = [group for group in groups if group['method'] == 'photoproduction']
        if photo:
            panels.append(photo)
        heights = [.65 + .23 * (sum(len(g['ids']) for g in panel) + 1.5 * len(panel))
                   for panel in panels]
        figure, axes = plt.subplots(len(panels), 1, figsize=(width, sum(heights)),
                                    gridspec_kw={'height_ratios': heights}, squeeze=False)
        for panel_index, (panel, axis) in enumerate(zip(panels, axes[:, 0])):
            positions, names, headers = [], [], []
            position = 0
            for group in panel:
                headers.append(len(names))
                positions.append(position)
                names.append(group['label'])
                color, marker = styles[group['method']]
                if position and channel != 's':
                    axis.axhline(position - .55, color='.85', lw=.5, ls='-', marker='')
                for key in group['ids']:
                    position += 1
                    row = by_id[key]
                    value, minus, plus = sigma_literature_values(row, channel)
                    point_color = 'red' if key == 'this_work' else row.get('plot_color', color)
                    face = 'white' if row['category'] in ['finite_a', 'this_work'] else point_color
                    if key == 'this_work':
                        axis.axvspan(value - minus, value + plus, color=point_color, alpha=.13)
                    entry = row['values'][channel]
                    if 'error_stat' in entry:
                        stat = entry['error_stat'] * entry.get('scale', 1.0)
                        if not np.isfinite(stat) or not 0 <= stat <= min(minus, plus):
                            raise ValueError(f"Invalid statistical uncertainty in {key}: {channel}")
                        axis.errorbar(value, position, xerr=stat, fmt='none',
                                      ecolor=point_color, elinewidth=.7, capsize=2.5,
                                      capthick=.7, zorder=2.5)
                    axis.errorbar(value, position, xerr=[[minus], [plus]], fmt=marker,
                                  color=point_color, mfc=face, ms=4, elinewidth=.7,
                                  capsize=2.5, capthick=.7, zorder=3)
                    positions.append(position)
                    name = row['values'][channel].get('label', row['label'])
                    names.append(name.replace('chiQCD', r'$\chi$QCD').replace('N pi', r'$N\pi$'))
                position += 1.6
            axis.set_yticks(positions, names, fontsize=7.5)
            for index in headers:
                axis.get_yticklabels()[index].set_fontweight('bold')
                axis.get_yticklabels()[index].set_fontsize(7)
            axis.set_ylim(positions[-1] + .7, -.7 if channel == 's' else -1.8)
            axis.set_xlim(*(limits[channel] if panel_index == 0 else (200, 550)))
            ticks = {'piN': [30, 40, 50, 60, 70], 's': [20, 40, 60],
                     'c': [40, 60, 80, 100, 120]}[channel]
            axis.set_xticks(ticks if panel_index == 0 else [200, 300, 400, 500])
            axis.set_xlabel(labels[channel])
            axis.tick_params(direction='in', top=True, right=False, axis='x')
            axis.tick_params(axis='y', length=0, pad=5)
            axis.set_axisbelow(True)
            axis.grid(False)
            if channel != 's':
                handles = [Line2D([], [], color='black', marker='o', mfc=face,
                                  ls='', label=label) for face, label in
                           [('white', r'Lattice: $a>0$'), ('black', r'Lattice: $a\to0$')]]
                axis.legend(handles=handles, loc='upper center', ncol=2, fontsize=7,
                            frameon=False, handletextpad=.4, columnspacing=.8)
        figure.tight_layout(pad=.7)
    return figure, axes[:, 0] if photo else axes[0, 0]


def plot_sigma_compact(studies, rows, channel, *, reference_id='default', height=None):
    """One row per study; marker shape separates alternative analyses."""
    import matplotlib.pyplot as plt

    by_id = {study['id']: study for study in studies}
    colors = {'direct': 'red', 'fh': 'green', 'phenomenology': 'blue'}
    group_names = {'direct': 'Direct', 'fh': 'F-H', 'phenomenology': 'Pheno.'}
    alternatives = {'this_work_piN_lg', 'this_work_A48_lg', 'pndme25',
                    'pndme21', 'mainz23_two_state', 'liang25',
                    'this_work_piN_standard', 'this_work_A48_standard',
                    'this_work_s_light_gap', 'this_work_s_standard',
                    'this_work_s_selected', 'this_work_piN_selected'}
    gevp_fits = {'this_work_piN_lg', 'this_work_A48_lg', 'this_work'}
    alternatives.difference_update(gevp_fits)
    with mpl.rc_context(paper_style({'text.usetex': False, 'font.family': 'serif'})):
        figure, axis = plt.subplots(figsize=(3.5, height if height is not None else
                                            3.1 if channel == 'piN' else 2.1))
        if reference_id not in (None, 'default'):
            center, minus, plus = sigma_literature_values(by_id[reference_id], channel)
            axis.axvspan(center - minus, center + plus, color='red',
                         alpha=.10, zorder=.5, linewidth=0)
        previous_group = None
        for index, row in enumerate(rows):
            group = row['group']
            if group != previous_group:
                if index:
                    yu.addRefLine(axis, index - .5, color='.55', ls='-', lw=.55, zorder=1)
                axis.text(155 if channel == 'c' else 72 if channel == 's' else 92, index - .34,
                          group_names[group], color='black',
                          fontsize=7, ha='right', va='top')
                previous_group = group
            count = len(row['ids'])
            offsets = np.linspace(-.28 if count == 3 else -.20,
                                  .28 if count == 3 else .20, count) if count > 1 else [0]
            for key, offset in zip(row['ids'], offsets):
                study = by_id[key]
                mean, minus, plus = sigma_literature_values(study, channel)
                entry = study['values'][channel]
                color = colors[group]
                if reference_id == 'default' and key in ('this_work_piN_lg', 'this_work'):
                    axis.axvspan(mean - minus, mean + plus, color=color,
                                 alpha=.10, zorder=.5, linewidth=0)
                marker = ('D' if group == 'phenomenology' else
                          '*' if key in gevp_fits else
                          '^' if key == 'liang25_one_loop_p4' else
                          'o' if key in alternatives else 's')
                face = 'white' if study['category'] in ('finite_a', 'this_work') else color
                marker_size = 7 if marker == '*' else 3.5
                if key == 'mainz23' and channel == 'piN':
                    marker_size = 2.5  # Keep the small statistical interval distinct from the square.
                if 'error_stat' in entry:
                    stat = entry['error_stat'] * entry.get('scale', 1.0)
                    if not np.isfinite(stat) or not 0 <= stat <= min(minus, plus):
                        raise ValueError(f"Invalid statistical uncertainty in {key}: {channel}")
                    if not (np.isclose(stat, minus, rtol=1e-12, atol=0)
                            and np.isclose(stat, plus, rtol=1e-12, atol=0)):
                        axis.errorbar(mean, index + offset, xerr=stat, fmt='none', color=color,
                                      elinewidth=.8, capsize=2, capthick=.8, zorder=3)
                axis.errorbar(mean, index + offset, xerr=[[minus], [plus]], fmt=marker,
                              color=color, mfc=face, ms=marker_size, elinewidth=.8,
                              capsize=2, capthick=.8, zorder=4)
        axis.set(xlim=(20, 160) if channel == 'c' else (15, 95) if channel == 'piN' else (10, 75),
                 ylim=(len(rows) - .35, -.7),
                 xlabel=r'$\sigma_c$ [MeV]' if channel == 'c' else r'$\sigma_{\pi N}$ [MeV]' if channel == 'piN' else r'$\sigma_s$ [MeV]')
        axis.set_yticks(range(len(rows)), [row['label'] for row in rows], fontsize=7)
        axis.set_xticks([40, 80, 120] if channel == 'c' else [20, 40, 60, 80] if channel == 'piN' else [20, 40, 60])
        axis.tick_params(direction='in', top=True, right=True)
        axis.tick_params(axis='y', direction='in', length=3, width=.8,
                         left=True, right=False, pad=4)
        axis.grid(False)
        figure.subplots_adjust(left=.31, right=.98, top=.97,
                               bottom=max(.16, .40 / figure.get_figheight()))
    return figure, axis


def plot_sigma_piN_compact(studies, rows):
    return plot_sigma_compact(studies, rows, 'piN')


def validate_sigma_piN_selection(literature, root):
    """Check static literature entries against the paired, verified B64 fit caches."""
    from pathlib import Path

    base = Path(root) / '__codex_ignore/cB211.072.64/pkl/analysis_3pt_light_codex'
    provenance = literature['piN_fit_provenance']
    assert yu.load_pkl(base / 'internal_ignore/verified_input_samples_codex.pkl') == provenance['input_sample_guard']
    studies = {study['id']: study for study in literature['studies']}
    unit = yu.ens2amul_iso['b'] * yu.ens2aInv['b']
    samples = {}
    for key, record in provenance['fits'].items():
        fits = yu.load_pkl(base / 'internal_ignore' / (record['cache'] + '.pkl'))
        fit = next(fit for fit in fits if tuple(fit[0]) == tuple(record['window']))
        assert hashlib.sha256(fit[1].tobytes()).hexdigest() == record['sample_sha256'], key
        samples[key] = fit[1][:, 0] * unit
        assert samples[key].shape == (732,)
        mean, error = yu.jackme(samples[key])
        quoted = studies[key]['values']['piN']
        assert np.allclose([mean, error], [quoted['value'], quoted['error_stat']], atol=1e-10, rtol=0), key
    selected = yu.load_pkl(base / 'reg_ignore/standard_ratio_selected.pkl')
    assert selected['case'] == 'IV' and tuple(selected['window']) == (12, 2)
    assert np.array_equal(selected['fit'][1][:, 0] * unit, samples['this_work_piN_standard'])
    central, stat = yu.jackme(samples['this_work_piN_standard'])
    difference = samples['this_work_piN_lg'] - samples['this_work_piN_standard']
    systematic = abs(yu.jackme(difference)[0])
    quoted = studies['this_work_piN_selected']['values']['piN']
    assert np.allclose([central, stat, systematic, np.hypot(stat, systematic)],
                       [quoted['value'], quoted['error_stat'], quoted['error_systematic'], quoted['error_total']],
                       atol=1e-10, rtol=0)
    return dict(mean=float(central), stat=float(stat), systematic=float(systematic),
                total=float(np.hypot(stat, systematic)))


def validate_sigma_s_selection(literature, root):
    """Validate the strange methods and quoted result against full cached samples."""
    from pathlib import Path

    base = Path(root) / '__codex_ignore/cB211.072.64/pkl/analysis_3pt_strange_charm_codex'
    provenance = literature['s_fit_provenance']
    assert yu.load_pkl(base / 'internal_ignore/verified_input_samples_full_tfs2to22_codex.pkl') == provenance['input_sample_guard']
    studies = {study['id']: study for study in literature['studies']}
    unit = .018267 * yu.ens2aInv['b']
    samples = {}
    for key, record in provenance['fits'].items():
        fits = yu.load_pkl(base / 'internal_ignore' / (record['cache'] + '.pkl'))
        fit = next(fit for fit in fits if tuple(fit[0]) == tuple(record['window']))
        assert hashlib.sha256(fit[1].tobytes()).hexdigest() == record['sample_sha256'], key
        samples[key] = fit[1][:, 0] * unit
        assert samples[key].shape == (732,)
        quoted = studies[key]['values']['s']
        assert np.allclose(yu.jackme(samples[key]), [quoted['value'], quoted['error_stat']], atol=1e-10, rtol=0), key
    selection = yu.load_pkl(base / 'reg_ignore/strange_comparison_selected_codex.pkl')
    assert tuple(selection['standard_window']) == (10, 2)
    assert tuple(selection['gevp_window']) == tuple(selection['standard_window'])
    assert selection['separations'] == list(range(2, 23))
    assert selection['gevp_ratio'] == 'full R_GEVP'
    assert selection['standard_correlated'] and not selection['gevp_correlated']
    for case, key in [('I', 'this_work_s_shared'), ('IV', 'this_work_s_standard'), ('GEVP', 'this_work')]:
        assert np.array_equal(selection['samples'][case], samples[key])
    central, stat = yu.jackme(samples['this_work_s_standard'])
    systematic = abs(yu.jackme(samples['this_work'] - samples['this_work_s_standard'])[0])
    quoted = studies['this_work_s_selected']['values']['s']
    assert np.allclose([central, stat, systematic, np.hypot(stat, systematic)],
                       [quoted['value'], quoted['error_stat'], quoted['error_systematic'], quoted['error_total']],
                       atol=1e-10, rtol=0)
    return dict(mean=float(central), stat=float(stat), systematic=float(systematic),
                total=float(np.hypot(stat, systematic)))


def validate_sigma_c_selection(literature, root):
    """Validate the charm comparison against aligned constant-fit samples."""
    from pathlib import Path

    base = Path(root) / '__codex_ignore/cB211.072.64/pkl/analysis_3pt_strange_charm_codex'
    selection = yu.load_pkl(base / 'reg_ignore/charm_comparison_selected_codex.pkl')
    assert tuple(selection['window']) == (12, 4)
    assert selection['separations'] == list(range(2, 25))
    assert not selection['correlated'] and selection['gevp_ratio'] == 'full R_GEVP'
    assert selection['input_guard'] == yu.load_pkl(base / 'internal_ignore/verified_charm_full_inputs_tfs2to24_cut4_codex.pkl')
    provenance = literature['c_fit_provenance']
    assert selection['gevp_ratio'] == provenance['gevp_ratio']
    assert selection['input_guard'] == provenance['input_sample_guard']
    for name, samples in selection['samples'].items():
        assert samples.shape == (732,)
        assert hashlib.sha256(samples.tobytes()).hexdigest() == provenance['sample_sha256'][name]
    central, stat = yu.jackme(selection['samples']['standard'])
    systematic = abs(yu.jackme(selection['samples']['gevp_full'] - selection['samples']['standard'])[0])
    quoted = next(s for s in literature['studies'] if s['id'] == 'this_work_c_selected')['values']['c']
    assert np.allclose([central, stat, systematic, np.hypot(stat, systematic)],
                       [quoted['value'], quoted['error_stat'], quoted['error_systematic'], quoted['error_total']],
                       rtol=0, atol=1e-10)
    return dict(mean=float(central), stat=float(stat), systematic=float(systematic),
                total=float(np.hypot(stat, systematic)))


def plot_strange_selected_fit_scan(fits, unit, spacing, standard_window, gevp_window):
    """Show the extended standard and GEVP scans on independent vertical scales."""
    import matplotlib.pyplot as plt

    specifications = [
        [('strange_shared', 2, 'red', 's', r'$R_{\rm std}$, I', None),
         ('strange_iv', 2, 'purple', 'o', r'$R_{\rm std}$, IV', standard_window)],
        [('strange_gevp_const', gevp_window[1], 'darkorange', 'D', r'$R_{\rm GEVP}$, const.', gevp_window)],
    ]
    with mpl.rc_context(paper_style({'text.usetex': False, 'font.family': 'serif'})):
        figure, axes = plt.subplots(1, 2, figsize=(7.1, 2.5))
        for axis, methods in zip(axes, specifications):
            limits = []
            for offset, (key, cut, color, marker, label, window) in zip([-.07, .07], methods):
                scan = sorted((fit for fit in fits[key] if fit[0][1] == cut), key=lambda fit: fit[0])
                x = np.array([fit[0][0] for fit in scan]) * spacing + offset * spacing
                values = np.array([yu.jackme(fit[1][:, 0] * unit) for fit in scan])
                assert np.isfinite(values).all(), key
                selected = None if window is None else next(i for i, fit in enumerate(scan) if fit[0] == window)
                unresolved = np.zeros(len(scan), dtype=bool)
                if key == 'strange_iv':
                    # Keep these points visible, but flag a gap or amplitude consistent with zero.
                    for i, fit in enumerate(scan):
                        means, errors = yu.jackme(fit[1][:, 1:3])
                        unresolved[i] = np.any(np.abs(means) <= errors)
                resolved = ~unresolved
                chosen = None
                if selected is not None:
                    assert resolved[selected], 'The selected Case-IV fit is poorly constrained.'
                    chosen = int(np.count_nonzero(resolved[:selected]))
                errorbar_with_selected(axis, x[resolved], values[resolved, 0], values[resolved, 1], chosen,
                                       color=color, fmt=marker, mfc='white', label=label)
                if unresolved.any():
                    axis.errorbar(x[unresolved], values[unresolved, 0], values[unresolved, 1],
                                  color='.45', fmt='x', label='IV, poorly constrained')
                limits.extend((values[:, 0] - values[:, 1]).tolist())
                limits.extend((values[:, 0] + values[:, 1]).tolist())
            margin = .10 * max(max(limits) - min(limits), 10)
            axis.set(xlabel=r'$t_s^{\rm low}$ [fm]', ylabel=r'$\sigma_s$ [MeV]',
                     xlim=(.4, 2.2), xticks=[.5, 1, 1.5, 2],
                     ylim=(min(limits) - margin, max(limits) + margin))
            axis.tick_params(direction='in', top=True, right=True)
            axis.grid(False)
            axis.legend(loc='lower left' if axis is axes[0] else 'upper left',
                        fontsize=7, frameon=False)
        figure.tight_layout(w_pad=1.2)
    return figure, axes


def ratio_legend_handles(labels):
    """Representative open/filled circles for a baseline/transformed ratio pair."""
    return [mpl.lines.Line2D([], [], color="black", marker="o", ls="",
                            mfc=face, label=label)
            for label, face in zip(labels, ["white", "black"])]


def compact_four_panels(figure, axes):
    """Ratio, midpoint, fit, and gap panels with space for the gap-axis label."""
    axes = np.atleast_2d(axes)
    figure.tight_layout(w_pad=0)
    left, right = axes[0, 0].get_position().x0, axes[0, -1].get_position().x1
    gap, energy_gap = .012, .075
    weights = np.array([1.3, 1, 1, 1])
    unit = (right - left - 2 * gap - energy_gap) / weights.sum()
    x = left
    for column, (axis, weight) in enumerate(zip(axes[0], weights)):
        position = axis.get_position()
        if column:
            x += energy_gap if column == 3 else gap
        axis.set_position([x, position.y0, unit * weight, position.height])
        axis.tick_params(axis="y", left=True, right=True, labelleft=column in [0, 3])
        x += unit * weight


def errorbar_with_selected(
    axis, x, y, yerr, selected=None, *, color, fmt, mfc=None, label=None,
    star_size=5.5, **kwargs,
):
    """Draw selected entries once as open stars and all others with ``fmt``."""
    x, y, yerr = map(np.atleast_1d, (x, y, yerr))
    mask = np.zeros(x.size, dtype=bool)
    if selected is not None:
        indices = np.atleast_1d(selected)
        mask = indices.astype(bool) if indices.dtype == bool else mask
        if indices.dtype != bool:
            mask[indices.astype(int)] = True

    if np.any(~mask):
        axis.errorbar(x[~mask], y[~mask], yerr[~mask], color=color, fmt=fmt,
                      mfc=mfc, label=label, **kwargs)
    if np.any(mask):
        axis.errorbar(
            x[mask], y[mask], yerr[mask], color=color, fmt="*", mfc="white",
            mec=color, mew=PAPER_STYLE["lines.markeredgewidth"], ms=star_size,
            label=label if np.all(mask) else None, **kwargs,
        )


def finish_shared_y_panels(figure, axes, *, w_pad=0.5, wspace=0.06, rect=None):
    """Apply consistent spacing and retain y ticks on shared-y interior panels."""
    axes = np.atleast_2d(axes)
    for row in axes:
        for column, axis in enumerate(row):
            axis.tick_params(axis="y", which="both", left=True, right=True,
                             labelleft=column == 0)

    kwargs = {"w_pad": w_pad}
    if rect is not None:
        kwargs["rect"] = rect
    figure.tight_layout(**kwargs)
    figure.subplots_adjust(wspace=wspace)


import matplotlib.pyplot as plt
import util as yu


def fit_meff_comparison(meff, ranges, starts, *, corrQ=True, label, overwrite=False):
    """Keep multistate fits and use uncorrelated one-state comparison scans."""
    specification = np.asarray([repr([list(r) for r in ranges]), repr(list(starts)), str(corrQ)])
    cache_label = f"{label}_{sample_cache_tag(meff, specification)}"
    if not overwrite and yu.load_pkl_internal(cache_label) is None:
        legacy = yu.load_pkl_internal(label)
        if legacy is not None and _meff_cache_matches(legacy, meff, ranges, corrQ):
            yu.save_pkl_internal(cache_label, legacy)
        elif legacy is not None:
            print(f"Recompute stale effective-mass cache: {label}", flush=True)
    scans = list(yu.doFits_meff_nst(
        meff, ranges, starts.copy(), corrQ=corrQ, label=cache_label, overwrite=overwrite))
    scans[0] = yu.doFits_2pt(
        meff, ranges[0], yu.func_meff_1st, starts[:1], corrQ=False,
        label=f"{label}_one_state_uncorrelated_{sample_cache_tag(meff)}", overwrite=overwrite)
    return scans


def _meff_cache_matches(scans, meff, ranges, correlated):
    """Allow legacy-cache migration only when its objectives match current data."""
    if len(scans) != len(ranges):
        return False
    upper = yu.find_fitmax(meff)
    models = [yu.func_meff_1st, yu.func_meff_2st, yu.func_meff_3st]
    for fits, lowers, model in zip(scans, ranges, models):
        if [f[0] for f in fits] != [t for t in lowers if upper - t >= 2]:
            return False
        for lower, parameters, chi2, ndof in fits:
            times = np.arange(lower, upper)
            if parameters.shape[0] != len(meff) or ndof != len(times) - parameters.shape[1]:
                return False
            mean, _, covariance = yu.jackmec(meff[:, times])
            if not correlated:
                covariance = np.diag(np.diag(covariance))
            residual = np.array([model(times, *p) - mean for p in parameters])
            expected = np.sum(np.linalg.solve(np.linalg.cholesky(covariance), residual.T)**2, axis=0)
            if not np.allclose(expected, np.ravel(chi2), rtol=1e-7, atol=1e-7):
                return False
    return True

def sample_cache_tag(*arrays):
    """Identify the actual samples used by a cached analysis."""
    import hashlib
    digest = hashlib.sha256()
    for values in arrays:
        values = np.ascontiguousarray(values)
        digest.update(str((values.shape, values.dtype.str)).encode('ascii'))
        digest.update(values.tobytes())
    return digest.hexdigest()[:16]

def cached_fit_scan(fitter, *args, label, cache_inputs=(), overwrite=False, **kwargs):
    """Key the user's fit cache by its bound arguments and any callback inputs."""
    def signature(value):
        if isinstance(value, np.ndarray):
            return {"samples": sample_cache_tag(value)}
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {str(key): signature(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
        if isinstance(value, (list, tuple, range)):
            return [signature(item) for item in value]
        if callable(value):
            code = value.__code__
            return {"callback": value.__qualname__, "code": code.co_code.hex(),
                    "constants": repr(code.co_consts), "names": code.co_names}
        return value

    bound = inspect.signature(fitter).bind(*args, **kwargs)
    bound.apply_defaults()
    setup = {"fitter": fitter.__name__, "arguments": signature(bound.arguments),
             "callback_inputs": signature(cache_inputs)}
    encoded = json.dumps(setup, sort_keys=True, allow_nan=False).encode("utf-8")
    tag = hashlib.sha256(encoded).hexdigest()[:16]
    result = fitter(*args, label=label + "_" + tag, overwrite=overwrite, **kwargs)
    # Legacy names are current exports for downstream notebooks, not cache keys.
    yu.save_pkl_internal(label, result)
    yu.save_pkl_internal(label + "_setup", setup)
    return result


def guard_fit_cache(*inputs, label="verified_input_samples_codex"):
    """Stop legacy label-only cache reuse after an analysis input changes."""
    current = sample_cache_tag(*inputs)
    previous = yu.load_pkl_internal(label)
    if previous is not None and previous != current:
        raise ValueError("Analysis inputs changed. Review/rekey the affected fit caches before rerunning; "
                         "do not discard this guard and reuse old label-only fits.")
    if previous is None:
        yu.save_pkl_internal(label, current)


def plot_eigenvectors(times, components, scans, selected, spacing, config):
    """Component data and lower-bound scans, with the later GEVP time on both axes."""
    with mpl.rc_context(paper_style({"lines.markersize": 3.3, "errorbar.capsize": 2.5})):
        fig, axes = yu.getFigAxs(3, 2, sharex="col", sharey="row", Lrow=1.05, Lcol=1.75)
        lower, upper = config["window"]
        for row, name in enumerate(["v", "s", "w"]):
            mean, error = yu.jackme(components[name])
            display = (times >= config["display"][0]) & (times <= config["display"][1])
            fitted = (times >= lower) & (times <= upper)
            for mask, face in [(display & ~fitted, "red"), (display & fitted, "white")]:
                axes[row, 0].errorbar(times[mask] * spacing, mean[mask], error[mask],
                                      fmt="s", color="red", mfc=face)
            scan = scans[name]
            x = np.array([fit[0] for fit in scan]) * spacing
            values = np.array([yu.jackme(fit[1]) for fit in scan])
            selection = [fit[0] for fit in scan].index(lower)
            errorbar_with_selected(axes[row, 1], x, values[:, 0], values[:, 1], selection,
                                   color="red", fmt="s", mfc="red")
            mean, error = yu.jackme(selected[name])
            for axis in (axes[row] if row < 2 else [axes[row, 0]]):
                axis.axhspan(mean - error, mean + error, color="red", alpha=.18, linewidth=0)
        values = np.array([yu.jackme(-fv[1] * fs[1]) for fv, fs in zip(scans["v"], scans["s"])])
        mean, error = values[selection]
        axes[2, 1].axhspan(mean - error, mean + error, color="blue", alpha=.15, linewidth=0)
        errorbar_with_selected(axes[2, 1], x + .012, values[:, 0], values[:, 1], selection,
                               color="blue", fmt="d", mfc="blue")
        labels = [r"$v_{0,N\sigma}/v_{0,N}$", r"$v_{1,N}/v_{1,N\sigma}$", r"$W$"]
        for row, label in enumerate(labels):
            axes[row, 0].set(ylabel=label, **config["rows"][row])
            for axis in axes[row]:
                axis.tick_params(axis="y", left=True, right=True)
                axis.margins(x=.08)
        axes[2, 0].set(xlabel=r"$t$ [fm]", **config.get("left", {}))
        axes[2, 1].set(xlabel=r"$t_{\rm low}$ [fm]", **config.get("right", {}))
        for color, marker, label in [("red", "s", "direct fit"), ("blue", "d", "reconstructed")]:
            axes[2, 1].plot([], [], color=color, marker=marker, ls="", label=label)
        axes[2, 1].legend(loc="upper center", bbox_to_anchor=(.5, .94), fontsize=7,
                          handletextpad=.35, borderaxespad=0)
        fig.tight_layout(w_pad=0, h_pad=0)
        fig.subplots_adjust(wspace=0, hspace=0)
        yu.finalizePlot("GEVP_vw", tightQ=False)


def plot_correlator_comparison(channel, masses, fit_scans, selection, selected_samples,
                              laplace_data, spacing, energy_unit, config):
    A, AINV_GEV = spacing, energy_unit
    PLOT_STYLE = paper_style({"lines.markersize": 3.3, "errorbar.capsize": 2.5})
    include_three_state = config.get("include_three_state", any(len(scans) > 2 and len(scans[2]) for scans in fit_scans))
    with mpl.rc_context(PLOT_STYLE):
        fig, panels = plt.subplot_mosaic(
            [["effective", "effective"], ["ground", "excited"]], figsize=(7.1, 3.35),
            gridspec_kw={"height_ratios": [1, 1.05], "width_ratios": [1.6, 1]},
        )
        effective, ground, excited = panels.values()
        fit_colors = ["red", "green", "blue"]
        projection_shifts = [0, .012]
        state_shifts = [-.04, 0, .04]
        for method, masses, fits_by_state, shift, filled in zip(
            ["standard", "GEVP-improved"], masses, fit_scans,
            projection_shifts, [False, True],
        ):
            mean, error = yu.jackme(masses)
            display_times = config["display_times"][int(filled)]
            effective.errorbar(display_times * A + shift, mean[display_times] * AINV_GEV,
                               error[display_times] * AINV_GEV, fmt="s", color="black",
                               mfc="black" if filled else "white", label=method)
            for state, (fits, marker, method_shift) in enumerate(zip(fits_by_state, ["s", "o", "d"], state_shifts)):
                if state == 2 and not include_three_state:
                    continue
                for lower, parameters, _, _ in fits:
                    value, uncertainty = yu.jackme(parameters[:, 0] * AINV_GEV)
                    x = lower * A + shift + method_shift
                    ground.errorbar(
                        x, value, uncertainty, color=fit_colors[state],
                        fmt=marker,
                        mfc=fit_colors[state] if filled else "white",
                        markersize=PLOT_STYLE["lines.markersize"],
                    )
                    if state:
                        value, uncertainty = yu.jackme(np.sum(parameters[:, :2], axis=1) * AINV_GEV)
                        excited.errorbar(
                            x, value, uncertainty, color=fit_colors[state],
                            fmt=marker,
                            mfc=fit_colors[state] if filled else "white",
                            markersize=PLOT_STYLE["lines.markersize"],
                        )

        for axis in [ground, excited]:
            selected_x = selection[1] * A + projection_shifts[selection[0]] + state_shifts[1]
            yu.addRefLine(axis, selected_x, hv="v")

        for axis, samples in [(effective, selected_samples[:, 0]), (ground, selected_samples[:, 0]),
                              (excited, np.sum(selected_samples[:, :2], axis=1))]:
            value, uncertainty = yu.jackme(samples * AINV_GEV)
            axis.axhspan(value - uncertainty, value + uncertainty,
                         color=fit_colors[1], alpha=.16, linewidth=0)

        laplace_face = "white" if selection[0] == 0 else "darkorange"
        laplace_label = "Laplace on standard" if selection[0] == 0 else "Laplace on GEVP"
        laplace_times, laplace_masses, laplace_scans = laplace_data
        mean, error = yu.jackme(laplace_masses * energy_unit)
        effective.errorbar(laplace_times * A + .024, mean, error, fmt="^", color="darkorange",
                           mfc=laplace_face, label=laplace_label)
        for axis, index in [(ground, 0), (excited, 1)]:
            x = np.array([fit[0] for fit in laplace_scans]) * A + .024
            values = np.array([yu.jackme((fit[1][:, 0] if index == 0 else fit[1][:, :2].sum(axis=1)) * energy_unit)
                               for fit in laplace_scans])
            if len(values):
                axis.errorbar(x, values[:, 0], values[:, 1], fmt="^", color="darkorange", mfc=laplace_face)

        effective.set(xlabel=r"$t$ [fm]", ylabel=r"$E^{\rm eff}$ [GeV]")
        effective.xaxis.labelpad = 1
        ground.set(xlabel=r"$t_{\rm low}$ [fm]", ylabel=r"$E_0$ [GeV]")
        excited.set(xlabel=r"$t_{\rm low}$ [fm]", ylabel=r"$E_1$ [GeV]")
        for name, axis in panels.items():
            axis.set(**config.get(name, {}))
            if name not in config:
                low, high = axis.get_ylim()
                axis.set_ylim(low, high + .3 * (high - low))
                axis.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
                axis.margins(x=.06)
        effective.legend(**{"loc": "upper center", "bbox_to_anchor": (.5, .90),
                            "ncols": 3, "borderaxespad": 0, **config.get("effective_legend", {})})
        fit_handles = [
            mpl.lines.Line2D([], [], marker=marker, color=color, ls="", label=label)
            for marker, color, label in zip(["s", "o", "d"], fit_colors,
                                            ["one-state", "two-state", "three-state"])
            if include_three_state or label != "three-state"
        ]
        ground.legend(handles=fit_handles, loc="upper right", bbox_to_anchor=(.98, .90),
                      ncols=2, fontsize=7, borderaxespad=0)
        fig.tight_layout(w_pad=1.2, h_pad=.9)
        yu.finalizePlot(f"C2pt_{channel}_GEVP_compare", tightQ=False)


def plot_overlap_ratios(scans, selections, spacing, config):
    A = spacing
    PLOT_STYLE = paper_style({"lines.markersize": 3.3, "errorbar.capsize": 2.5})
    with mpl.rc_context(PLOT_STYLE):
        fig, axis = plt.subplots(figsize=(3.4, 2.1))
        specifications = [
            ("N", 1, "blue", "o", r"$N$, two-state", -.012),
            ("N", 2, "red", "d", r"$N$, three-state", 0),
            ("Nsgm", 1, "darkorange", "s", r"$\widetilde{N\sigma}$, two-state", .012),
        ]
        for channel, state, color, marker, label, shift in specifications:
            fits = scans.get((channel, state), [])
            if not fits:
                continue
            if channel == "Nsgm":
                fits = [fit for fit in fits if yu.jackme(fit[1][:, 2])[1] < 2]
            x = np.array([fit[0] for fit in fits]) * A + shift
            values = np.array([yu.jackme(fit[1][:, 2]) for fit in fits])
            selected = next((i for i, fit in enumerate(fits) if state == 1 and fit[0] == selections[channel]), None)
            errorbar_with_selected(
                axis, x, values[:, 0], values[:, 1], selected, color=color, fmt=marker,
                mfc=color, label=label,
            )
        axis.set(xlabel=r"$t_{\rm low}$ [fm]", ylabel=r"$|Z_{k,1}/Z_{k,0}|^2$",
                 **config)
        if "ylim" not in config:
            axis.set_ylim(0, axis.get_ylim()[1] * 1.35)
        axis.legend(loc="upper center", bbox_to_anchor=(.5, .92), ncols=3, fontsize=6.8,
                    columnspacing=.7, handletextpad=.25, borderaxespad=0)
        fig.tight_layout(pad=.25)
        yu.finalizePlot("C2pt_overlap_compare", tightQ=False)


def plot_scan(axis, fits, cut, color, marker, label, shift=0, energy=False, selection=None, open_symbol=False, *, xunit, yunit, energy_unit):
    scan = sorted((fit for fit in fits if fit[0][1] == cut), key=lambda fit: fit[0][0])
    if not scan:
        return
    x = (np.array([fit[0][0] for fit in scan]) + shift) * xunit
    samples = [fit[1][:, 1] * energy_unit if energy else fit[1][:, 0] * yunit for fit in scan]
    values = np.array([yu.jackme(data) for data in samples])
    selected = None if selection is None else next(
        index for index, fit in enumerate(scan) if fit[0] == selection
    )
    errorbar_with_selected(
        axis, x, values[:, 0], values[:, 1], selected, color=color, fmt=marker, label=label,
        mfc="white" if open_symbol else None,
    )


def draw_ratio_pair(axis, baseline, transformed, cuts, labels, midpoint_axis=None, tfmin=None, legend_loc="lower left", *, xunit, yunit, limits=None):
    ratios = [yu.symmetrizeRatio(baseline), yu.symmetrizeRatio(transformed)]
    tfs_reference = sorted(set(baseline) | set(transformed))
    for ratio, cut, face, shift in zip(ratios, cuts, ["white", None], [0, .1]):
        yu.plot_rainbow(axis, ratio, tfmin=tfmin, tcmin=cut, xunit=xunit, yunit=yunit,
                        mfc=face, shift=shift, mid_tfshift=3 * shift, ax_mid=midpoint_axis,
                        tfs_reference=tfs_reference)
    handles = ratio_legend_handles(labels)
    axis.legend(handles, labels, loc=legend_loc, ncols=2, fontsize=7,
                columnspacing=.7, handletextpad=.25, framealpha=1)
    if limits:
        axis.set(**limits)
        if midpoint_axis is not None:
            midpoint_axis.set(**limits)


def start_ratio_plot(baseline, transformed, cuts, labels, columns=3, *, xunit, yunit, limits):
    def options(ratio, cut, face, shift):
        return {"tf2ratio": yu.symmetrizeRatio(ratio),
                "rainbow:[tfmin,tfmax,tcmin,dt]": [None, None, cut, None],
                "xyunit": (xunit, yunit), "mfc:[global]": [face],
                "shift:[rainbow,midpoint,fit]": [shift, 3 * shift, 0]}
    figure, axes = yu.makePlot_3pt(options(baseline, cuts[0], "white", 0),
        shows=["rainbow", "midpoint"] + [None] * (columns - 2),
        Lrow=2.35, Lcol=7.1 / columns, sharey=False)
    yu.makePlot_3pt(options(transformed, cuts[1], None, .1),
        shows=["rainbow", "midpoint"] + [None] * (columns - 2), figAxs=(figure, axes), sharey=False)
    axes[0, 0].legend(handles=ratio_legend_handles(labels), loc="upper center",
                      bbox_to_anchor=(.5, .96), ncols=2, columnspacing=.8, handletextpad=.3, framealpha=1)
    for axis in axes[0, :2]:
        axis.set(**limits)
    axes[0, 0].set_ylabel(r"$\sigma_{\pi N}$ [MeV]")
    axes[0, 1].tick_params(labelleft=False)
    return figure, axes


def fit_band(axis, x, samples, color, alpha, zorder=.7):
    mean, error = yu.jackme(samples)
    axis.fill_between(x, mean - error, mean + error, facecolor=color,
                      alpha=alpha, linewidth=0, edgecolor="none", zorder=zorder)


def case_iv_bands(axis, tfs, fit, nucleon, xunit, yunit, *, second=False,
                  midpoint=None, midpoint_tfs=None, alpha=.30):
    """Match the color and horizontal offset used by plot_rainbow at each separation."""
    (low, cut), pars = fit[:2]
    def prediction(ts, ti):
        return yunit * yu.func_ratioSYM_2st_0ra11(
            ts, ti, *pars.T[:, :, None], *nucleon[:, 1:].T[:, :, None])

    start = len(tfs) if second else 0
    for i, tf in enumerate(tfs):
        if tf < low:
            continue
        line = axis.containers[start + i].lines[0]
        ti = np.linspace(cut, tf - cut, 161)
        x = (ti - tf / 2) * xunit + np.mean(line.get_xdata())
        fit_band(axis, x, prediction(tf, ti), line.get_color(), alpha)
    if midpoint is not None:
        # For odd separations the data use the earlier of the two reflected insertions.
        if midpoint_tfs is not None:
            ts = np.array([tf for tf in midpoint_tfs if tf >= low])
            ti = ts // 2
        else:
            ts = np.linspace(low, max(tfs), 201)
            ti = ts / 2
        fit_band(midpoint, ts * xunit, prediction(ts, ti), yu.colors8[4], .33)


def plot_standard_gevp(ratio_standard, ratio_gevp, fit_cases, nucleon_standard,
                       nsigma_selected, xunit, yunit, energy_unit, config, output_name,
                       *, selected_iv=None):
    from functools import partial
    scan_plot = partial(plot_scan, xunit=xunit, yunit=yunit, energy_unit=energy_unit)
    STANDARD_CUT = config.get("cut", 2)
    AINV_GEV = energy_unit
    figure, axes = start_ratio_plot(ratio_standard, ratio_gevp, [1, 1],
                                    [r"$R_{\rm std}$", r"$R_{\rm GEVP}^{d}$"], 4, xunit=xunit, yunit=yunit, limits=config["limits"])
    if selected_iv is not None:
        case_iv_bands(axes[0, 0], list(ratio_standard), selected_iv, nucleon_standard,
                      xunit, yunit, midpoint=axes[0, 1], alpha=.42)
    fit_axis, gap_axis = axes[0, 2], axes[0, 3]
    styles = config.get("fit_styles", [
        ("red", "o", "I", -.4, False),
        ("green", "^", "II", -.2, True),
        ("blue", "s", "III", 0, True),
        ("purple", "v", "IV", .2, True),
        ("darkorange", "d", "V", .4, True),
    ])
    if len(fit_cases) != len(styles):
        raise ValueError("Each fit case needs one plotting style")
    for fits, (color, marker, label, shift, has_energy) in zip(fit_cases, styles):
        selection = config.get("selection") if label == config.get("selection_case", "III") else None
        scan_plot(fit_axis, fits, STANDARD_CUT, color, marker, rf"$R_{{\rm std}}$, {label}", shift,
                  selection=selection, open_symbol=True)
        if has_energy:
            scan_plot(gap_axis, fits, STANDARD_CUT, color, marker, "_nolegend_", shift,
                      energy=True, selection=selection, open_symbol=True)
    gap_mean, gap_error = yu.jackme(nucleon_standard[:, 1] * AINV_GEV)
    gap_axis.axhspan(gap_mean - gap_error, gap_mean + gap_error, color="red", alpha=.14,
                     label=r"$\Delta E_1^{\rm 2pt}$")
    nsigma_mean, nsigma_error = yu.jackme((nsigma_selected[:, 0] - nucleon_standard[:, 0]) * AINV_GEV)
    gap_axis.axhspan(nsigma_mean - nsigma_error, nsigma_mean + nsigma_error, color="grey", alpha=.2,
                     label=r"$\Delta\widetilde E_0^{N\sigma}$")
    fit_axis.set(**config["limits"], xlabel=r"$t_s^{\rm low}$ [fm]")
    gap_axis.set(ylabel=r"$\Delta E$ [GeV]", **config.get("gap", {}), xlabel=r"$t_s^{\rm low}$ [fm]")
    fit_axis.legend(ncols=2, fontsize=6, loc="lower left",
                    handlelength=1, handletextpad=.3, columnspacing=.5, borderpad=.3)
    gap_axis.legend(ncols=1, loc="upper right", fontsize=6.5,
                    bbox_to_anchor=(.96, .97), borderaxespad=0, handletextpad=.3)
    axes[0, 0].set(**config["rainbow"])
    axes[0, 1].set(**config["midpoint"])
    for axis in [fit_axis, gap_axis]:
        axis.set(**config["scan"])
    compact_four_panels(figure, axes)
    yu.finalizePlot(output_name, tightQ=False)


def plot_laplace_summary(ratio_standard, ratio_laplace, ratio_gevp, ratio_laplace_gevp,
                         fit_cases, xunit, yunit, energy_unit, config, output_name,
                         *, fits_laplace_gevp_iv=None, band_fits=None):
    from functools import partial
    pair = partial(draw_ratio_pair, xunit=xunit, yunit=yunit, limits=config["limits"])
    scan_plot = partial(plot_scan, xunit=xunit, yunit=yunit, energy_unit=energy_unit)
    fits_standard_no_diagonal, laplace_fits, fits_laplace_gevp = fit_cases
    STANDARD_CUT, LAPLACE_CUT = config.get("cuts", (2, 4))
    figure, axes = plt.subplots(1, 3, figsize=(7.1, 2.35), sharey=True,
                                gridspec_kw={"width_ratios": [1.3, 1, 1.3]})
    pair(axes[0], ratio_standard, ratio_laplace, [STANDARD_CUT, LAPLACE_CUT],
                    [r"$R_{\rm std}$", r"$R_{\rm Lap}$"], legend_loc="upper center")
    pair(axes[2], ratio_gevp, ratio_laplace_gevp, [STANDARD_CUT, LAPLACE_CUT],
                    [r"$R_{\rm GEVP}^{d}$", r"$R_{\rm LG}$"], legend_loc="upper center")
    if band_fits is not None:
        standard_iv, filtered_iv, nucleon = band_fits
        case_iv_bands(axes[0], list(ratio_standard), standard_iv, nucleon, xunit, yunit, alpha=.42)
        case_iv_bands(axes[2], list(ratio_laplace_gevp), filtered_iv, nucleon, xunit, yunit, second=True)
    axes[0].set_xlabel(r"$t_{\rm ins}-t_s/2$ [fm]")
    axes[2].set_xlabel(r"$t_{\rm ins}-t_s/2$ [fm]")
    methods = [
        (fits_standard_no_diagonal, STANDARD_CUT, "red", "d", r"$R_{\rm std}$, V", -.2, True),
        (laplace_fits, LAPLACE_CUT, "darkorange", "s", r"$R_{\rm Lap}$", 0, False),
        (fits_laplace_gevp, LAPLACE_CUT, "green", "^", r"$R_{\rm LG}$, V", .2, False),
    ]
    if fits_laplace_gevp_iv is not None:
        methods[-1] = (*methods[-1][:5], .4, methods[-1][-1])
        methods.insert(2, (fits_laplace_gevp_iv, LAPLACE_CUT, "purple", "v",
                           r"$R_{\rm LG}$, IV", .2, False))
    for fits, cut, color, marker, label, shift, open_symbol in methods:
        scan_plot(axes[1], fits, cut, color, marker, label, shift, open_symbol=open_symbol)
    axes[0].set_ylabel(r"$\sigma_{\pi N}$ [MeV]")
    axes[1].set(xlabel=r"$t_s^{\rm low}$ [fm]", **config["limits"])
    axes[1].legend(loc="lower left", fontsize=6.5)
    for axis in [axes[0], axes[2]]:
        axis.set(**config["rainbow"])
    axes[1].set(**config["scan"])
    finish_shared_y_panels(figure, axes, w_pad=.5, wspace=.06)
    figure.subplots_adjust(left=.09)
    yu.finalizePlot(output_name, tightQ=False)


def filter_insertion_ratio(ratios, gap_samples, displacement):
    """Apply L/lambda^2 sample by sample; leave unsupported endpoints undefined."""
    eigenvalue = 2 * np.cosh(displacement * np.asarray(gap_samples)) - 2
    filtered = {}
    d = displacement
    for ts, values in ratios.items():
        if len(values) != len(eigenvalue):
            raise ValueError("Filter and ratio samples must be aligned")
        result = np.full_like(values, np.nan)
        difference = values[:, 2*d:] + values[:, :-2*d] - 2 * values[:, d:-d]
        result[:, d:-d] = values[:, d:-d] - difference / eigenvalue[:, None]
        filtered[ts] = result
    return filtered


def plot_laplace_midpoints(reduced, filtered_reduced, xunit, yunit, config, output_name):
    """Compare unfiltered and filtered midpoints at column width."""
    figure, axis = plt.subplots(figsize=(3.4, 2.25))
    cuts = config.get("cuts", (2, 4))
    tfs = sorted(reduced)
    labels = config.get("labels", [r"$R_{\rm GEVP}^{d}$", r"$R_{\rm LG}$"])
    handles = ratio_legend_handles(labels)
    for index, ts in enumerate(tfs):
        for values, cut, face, shift in zip([reduced, filtered_reduced], cuts, ["white", None], [0, .3]):
            if ts // 2 < cut:
                continue
            midpoint = .5 * (values[ts][:, ts // 2] + values[ts][:, (ts + 1) // 2])
            mean, error = yu.jackme(midpoint * yunit)
            yu.errorbar(axis, (ts + shift) * xunit, mean, error,
                        color=yu.colors16[index], fmt=yu.fmts16[index], mfc=face)
    axis.legend(handles=handles, loc="upper left", ncols=2,
                fontsize=7.5, columnspacing=.7, handletextpad=.3, framealpha=1)
    axis.set(ylabel=config["ylabel"], xlabel=r"$t_s$ [fm]",
             **config["limits"], **config["midpoint"])
    figure.tight_layout(pad=.25)
    yu.finalizePlot(output_name, tightQ=False)
    plt.close(figure)


def plot_appendix_ratios(datasets, filtered=False):
    """Compare A24/A48 ratios and midpoints without repeating their fit scans."""
    from matplotlib.lines import Line2D

    kinds = ["gevp", "rlg"] if filtered else ["standard", "gevp"]
    labels = ([r"$R_{\rm GEVP}^{d}$", r"$R_{\rm LG}$"] if filtered
              else [r"$R_{\rm std}$", r"$R_{\rm GEVP}^{d}$"])
    cuts = [2, 4] if filtered else [1, 1]
    with mpl.rc_context(paper_style({"lines.markersize": 3.6, "errorbar.capsize": 2.5})):
        figure, axes = plt.subplots(2, 2, figsize=(7.1, 4.2), sharey="row",
                                   gridspec_kw={"width_ratios": [1.6, 1]})
        for row, data in enumerate(datasets):
            ensemble, ratios = data["ensemble"], data["ratios"]
            rainbow, midpoint = axes[row]
            spacing, scale = data["spacing"], data["yunit"]
            tfs = sorted(ratios[kinds[0]])
            for kind, cut, face, shift in zip(kinds, cuts, ["white", None], [0, .1]):
                yu.plot_rainbow(rainbow, yu.symmetrizeRatio(ratios[kind]), tcmin=cut,
                                xunit=spacing, yunit=scale, mfc=face, shift=shift,
                                ax_mid=midpoint, mid_tfshift=3 * shift, tfs_reference=tfs)
            rainbow.legend(handles=ratio_legend_handles(labels), loc="upper center", ncols=2,
                           fontsize=8, columnspacing=1, handletextpad=.35, framealpha=1)
            rainbow.text(.035, .06, yu.ens2label[ensemble], transform=rainbow.transAxes, fontsize=10)
            handles = [Line2D([], [], color=yu.colors16[i], marker=yu.fmts16[i], linestyle="none",
                              markersize=4, label=str(ts)) for i, ts in enumerate(tfs)]
            midpoint.legend(handles=handles, title=r"$t_s/a$", title_fontsize=8, fontsize=7.5,
                            ncols=len(tfs), loc="upper center", framealpha=1,
                            handletextpad=.2, columnspacing=.5, borderpad=.35)
            extent = (max(tfs) / 2 - cuts[0] + .65) * spacing
            rainbow.set(xlim=(-extent, extent), xlabel=r"$t_{\rm ins}-t_s/2$ [fm]",
                        ylabel=r"$\sigma_{\pi N}$ [MeV]",
                        ylim=(80, 260) if ensemble == "a24" else (0, 80))
            rainbow.xaxis.set_major_locator(mpl.ticker.MultipleLocator(.3))
            rainbow.yaxis.set_major_locator(mpl.ticker.MultipleLocator(40 if ensemble == "a24" else 20))
            midpoint.set(xlabel=r"$t_s$ [fm]",
                         xlim=((min(tfs)-.7)*spacing, (max(tfs)+1)*spacing))
            midpoint.xaxis.set_major_locator(mpl.ticker.MultipleLocator(.2))
            for axis in axes[row]:
                axis.tick_params(which="both", direction="in", top=True, right=True)
        finish_shared_y_panels(figure, axes, wspace=.09)
        name = "appendix_gevp_laplace" if filtered else "appendix_standard_gevp"
        yu.finalizePlot(name, tightQ=False)


def plot_double_laplace(ratio_gevp, ratio_double_laplace, double_cut, xunit, yunit, config):
    figure, axes = plt.subplots(1, 2, figsize=(3.4, 1.75), sharey=True,
                                gridspec_kw={"width_ratios": [1.3, 1]})
    baseline = ratio_gevp
    filtered = {tf: ratio for tf, ratio in ratio_double_laplace.items() if tf >= config.get("filtered_min", 2 * double_cut)}
    draw_ratio_pair(axes[0], baseline, filtered, [1, double_cut],
                    [r"$R_{\rm GEVP}^{d}$", r"$R_{\rm L2G}^{\Sigma}$"], axes[1], xunit=xunit, yunit=yunit, limits=config.get("limits"),
                    legend_loc=config.get("legend_loc", "lower left"))
    axes[0].set_ylabel(r"$\sigma_{\pi N}$ [MeV]")
    axes[0].set_xlabel(r"$t_{\rm ins}-t_s/2$ [fm]")
    axes[1].set_xlabel(r"$t_s$ [fm]")
    axes[0].set(**config["rainbow"])
    axes[1].set(**config["midpoint"])
    if "limits" not in config:
        low, high = axes[0].get_ylim()
        axes[0].set_ylim(low, high + .45 * (high - low))
        axes[0].yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
        axes[1].xaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
    finish_shared_y_panels(figure, axes, w_pad=.5, wspace=.06)
    yu.finalizePlot("RLG_RL2G", tightQ=False)


def plot_energy_scales(ensemble, nucleon_standard, nsigma_selected, standard_gap,
                       laplace_gap, rlg_gap, energy_unit, config=None, *, show_resonances=True):
    ENS, AINV_GEV = ensemble, energy_unit
    mpi = yu.ens2mpi[ENS] / 1000
    minimum_momentum = 2 * np.pi * .1973269804 / (yu.ens2NL[ENS] * yu.ens2a[ENS])
    nucleon = nucleon_standard[:, 0] * AINV_GEV
    moving_nucleon = np.sqrt(nucleon**2 + minimum_momentum**2)
    moving_pion1 = np.sqrt(mpi**2 + minimum_momentum**2)
    moving_pion2 = np.sqrt(mpi**2 + 2 * minimum_momentum**2)

    references = [
        nucleon, nucleon + 2 * mpi, moving_nucleon + moving_pion1,
        moving_nucleon + mpi + moving_pion1, nucleon + 2 * moving_pion1,
        nucleon + 2 * moving_pion2,
    ]
    reference_labels = [
        r"$N_0$", r"$N_0\pi_0\pi_0$", r"$N_1\pi_1$",
        r"$N_1\pi_0\pi_1$", r"$N_0\pi_1\pi_1$", r"$N_0\pi_2\pi_2$",
    ]
    scales = [
        nucleon + standard_gap * AINV_GEV,
        nucleon + laplace_gap * AINV_GEV,
        nsigma_selected[:, 0] * AINV_GEV,
        np.sum(nucleon_standard[:, :2], axis=1) * AINV_GEV,
        nucleon + rlg_gap * AINV_GEV,
        (nucleon_standard[:, 1] + nsigma_selected[:, 0]) * AINV_GEV,
        np.sum(nsigma_selected[:, :2], axis=1) * AINV_GEV,
    ]
    scale_labels = [
        r"$E_1^{\rm 3pt}$", r"$E_1^{\rm Lap}$", r"$\widetilde E_0^{N\sigma}$",
        r"$E_1^{\rm 2pt}$", r"$E_1^{\rm LG}$",
        r"$m_N+\Delta E_1^{\rm 2pt}+\Delta\widetilde E_0^{N\sigma}$",
        r"$\widetilde E_1^{N\sigma}$",
    ]
    scale_y = [2.4, 2.9, 3.4, 1.0, 4.8, 5.3, 5.8]
    if not show_resonances:
        scale_y = [1.0, 1.5, 2.0, .5, 2.5, 3.0, 3.5]
    upper = 6.2 if show_resonances else 3.9

    figure, axis = plt.subplots(figsize=(7.1, 3.0 if show_resonances else 2.3))
    for y, samples, color, marker in zip(
        scale_y, scales, ["green"] * 3 + ["red"] + ["blue"] * 3, yu.fmts8[:7]
    ):
        value, error = yu.jackme(samples)
        yu.errorbar(axis, [value], [y], xerr=[error], color=color, fmt=marker)

    resonance_y = [1.9, .5, 4.3]
    resonance_labels = [r"$N\sigma$", r"$N^*$", r"$N^*\sigma$"]
    resonance = [[yu.jackme(nucleon)[0] + .5, .55 / 2], [1.440, .350 / 2], [1.940, .900 / 2]]
    if show_resonances:
        for y, (value, error), marker in zip(resonance_y, resonance, [yu.fmts8[i] for i in [0, 2, 3]]):
            yu.errorbar(axis, [value], [y], xerr=[error], color="black", fmt=marker, mfc="white")

    reference_values = np.array([yu.jackme(samples) for samples in references])
    for value in reference_values[:, 0]:
        yu.addRefLine(axis, value, hv="v", color="grey", ls="--", lw=.8, zorder=0)
    for (value, _), label, side in zip(reference_values, reference_labels, [1, -1, 1, 1, 1, 1]):
        axis.text(value + side * .012, upper - .12, label, rotation=90, rotation_mode="anchor",
                  ha="right", va="top" if side > 0 else "bottom", fontsize=7.5, clip_on=True)

    y_positions = [.5, 1.0, 1.9, 2.4, 2.9, 3.4, 4.3, 4.8, 5.3, 5.8]
    y_labels = [resonance_labels[1], scale_labels[3], resonance_labels[0],
                *scale_labels[:3], resonance_labels[2], *scale_labels[4:]]
    if not show_resonances:
        y_positions, y_labels = zip(*sorted(zip(scale_y, scale_labels)))
    axis.set(xlabel=r"$E$ [GeV]", ylim=(.2, upper),
             yticks=y_positions, yticklabels=y_labels)
    if config:
        axis.set(**config)
    else:
        axis.margins(x=.05)
        axis.xaxis.set_major_locator(mpl.ticker.MaxNLocator(7))
    figure.tight_layout(pad=.25)
    yu.finalizePlot("energy_scales", tightQ=False)


# Rest-frame scalar contractions for the three Appendix D processing notebooks.
# Vacuum subtraction and source/sink reconstruction follow processData.ipynb.
OPS = ["g;0,0,0;G1g;a;l1;p", "g;0,0,0;G1g;N0sgm0,a;l1;p,sgm"]
BWZ = {"B3pt", "W3pt", "Z3pt"}
DIRECT = {"N-jPi", "N-jPf", "N-j-pi0i", "N-pi0f-j"}


def file_sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_scalar_contractions(path, block_size, separations, current="j+"):
    """Read only needed operators/current, preserving raw configuration order."""
    data = {"2pt": {}, "3pt": {}, "VEV": {"j": {}, "pi0f": {}}}
    with h5py.File(path) as source:
        cfgs = source["cfgs"].asstr()[:].tolist()
        if len(set(cfgs)) != len(cfgs):
            raise ValueError("Duplicate configuration IDs")
        for diagram, group in source["diags"].items():
            pairs = group["opabs"].asstr()[:]
            selected = []
            for index, pair in enumerate(pairs):
                sink, origin = [op.split(";") for op in pair.split("_")]
                if (all(op[0] == "g" and op[1] == "0,0,0" and op[2] == "G1g"
                        and op[3] in {"a", "N0sgm0,a"} for op in [sink, origin])
                        and sink[-2] == origin[-2] and sink[-2] in {"l1", "l2"}):
                    selected.append(index)
            if not selected:
                continue
            for flavor, dataset in group["data"].items():
                fields = flavor.split("_")
                three_point = "_deltat_" in flavor
                if three_point and (fields[1] != current or int(fields[-1]) not in separations):
                    continue
                if dataset.shape[0] != len(cfgs):
                    raise ValueError(f"Configuration count mismatch: {dataset.name}")
                if three_point:
                    scalar = group["inserts"].asstr()[:].tolist().index("id")
                    samples = yu.jackknife(dataset[:, :, selected, scalar].astype(np.complex128), d=block_size)
                    sink_flavor, insertion_current, source_flavor, _, tf = fields
                    if samples.shape[1] != int(tf) + 1:
                        raise ValueError(f"Insertion-time extent mismatch: {dataset.name}")
                else:
                    samples = yu.jackknife(dataset[:, :, selected].astype(np.complex128), d=block_size)
                    sink_flavor, source_flavor = fields
                for index, pair in enumerate(pairs[selected]):
                    sink, origin = pair.split("_")
                    sink = sink.rsplit(";", 1)[0] + ";" + sink_flavor
                    origin = origin.rsplit(";", 1)[0] + ";" + source_flavor
                    target = data["3pt" if three_point else "2pt"].setdefault(sink + "_" + origin, {})
                    if three_point:
                        target = target.setdefault(f"id_{insertion_current}_{tf}", {})
                    if diagram in target:
                        raise ValueError(f"Duplicate operator/diagram: {pair}, {flavor}, {diagram}")
                    target[diagram] = samples[:, :, index]
        # Promote before blocking/resampling, not after large vacuum terms cancel.
        data["VEV"]["pi0f"]["sgm"] = yu.jackknife(source["VEV/pi0f/data/sgm"][:].astype(np.complex128), d=block_size)
        data["VEV"]["j"][f"id_{current}"] = yu.jackknife(source[f"VEV/j/data/{current}"][:].astype(np.complex128), d=block_size)[:, 0]
    return data, cfgs


class ScalarContractions:
    """Vacuum-subtracted rest-frame scalar matrices, including missing partners."""

    def __init__(self, data, sample_count, time_extent, nucleon_connected=None):
        self.data = data
        self.sample_count = sample_count
        self.time_extent = time_extent
        self.nucleon_connected = nucleon_connected

    @staticmethod
    def remove_sigma(operator):
        fields = operator.split(";")
        if fields[3] == "N0sgm0,a" and fields[-1] == "p,sgm":
            fields[3], fields[-1] = "a", "p"
            return ";".join(fields)
        raise ValueError(f"Not a rest-frame N-sigma operator: {operator}")

    def two_diagram(self, sink, origin, diagram):
        terms = self.data["2pt"].get(sink + "_" + origin, {})
        if diagram not in terms:
            return 0
        result = terms[diagram].copy()
        parts = diagram.split("-")
        vev = self.data["VEV"]["pi0f"]["sgm"][:, None]
        if "pi0f" in parts:
            reduced = "-".join(p for p in parts if p != "pi0f")
            result -= self.data["2pt"][self.remove_sigma(sink) + "_" + origin][reduced] * vev
        if "pi0i" in parts:
            reduced = "-".join(p for p in parts if p != "pi0i")
            result -= self.data["2pt"][sink + "_" + self.remove_sigma(origin)][reduced] * vev.conj()
        if "pi0f" in parts and "pi0i" in parts:
            reduced = "-".join(p for p in parts if p not in {"pi0f", "pi0i"})
            pair = self.remove_sigma(sink) + "_" + self.remove_sigma(origin)
            result += self.data["2pt"][pair][reduced] * vev * vev.conj()
        return result

    def two(self, sink, origin, diagrams):
        result = np.zeros((self.sample_count, self.time_extent), dtype=complex)
        result += np.sum([self.two_diagram(sink, origin, diagram)
                          for diagram in self.data["2pt"].get(sink + "_" + origin, {})
                          if diagram in diagrams], axis=0)
        result += np.conj(np.sum([self.two_diagram(origin, sink, diagram)
                                 for diagram in self.data["2pt"].get(origin + "_" + sink, {})
                                 if diagram in diagrams and diagram in {"T", "T-pi0f"}], axis=0))
        return result

    def two_matrix(self, diagrams=yn.diags_all):
        matrices = []
        for ops in [OPS, [yn.op_flipl(op) for op in OPS]]:
            matrix = np.transpose([[self.two(a, b, diagrams) for b in ops] for a in ops], (2, 3, 0, 1))
            matrices.append((matrix + matrix.swapaxes(2, 3).conj()) / 2)
        return ((matrices[0] + matrices[1].conj()) / 2).real

    def three_diagram(self, sink, origin, insertion, diagram):
        if (diagram == "NJN" and self.nucleon_connected is not None
                and sink.split(";")[3] == origin.split(";")[3] == "a"):
            return self.nucleon_connected[int(insertion.split("_")[-1])]
        terms = self.data["3pt"].get(sink + "_" + origin, {}).get(insertion, {})
        if diagram not in terms:
            return 0
        result = terms[diagram].copy()
        parts = diagram.split("-")
        vev = self.data["VEV"]["pi0f"]["sgm"][:, None]
        if "pi0f" in parts:
            reduced = "-".join(p for p in parts if p != "pi0f")
            pair = self.remove_sigma(sink) + "_" + origin
            result -= self.data["3pt"][pair][insertion][reduced] * vev
        if "pi0i" in parts:
            reduced = "-".join(p for p in parts if p != "pi0i")
            pair = sink + "_" + self.remove_sigma(origin)
            result -= self.data["3pt"][pair][insertion][reduced] * vev.conj()
        if "pi0f" in parts and "pi0i" in parts:
            reduced = "-".join(p for p in parts if p not in {"pi0f", "pi0i"})
            pair = self.remove_sigma(sink) + "_" + self.remove_sigma(origin)
            result += self.data["3pt"][pair][insertion][reduced] * vev * vev.conj()
        if "j" in parts:
            reduced = "-".join(p for p in parts if p != "j")
            tf = int(insertion.split("_")[-1])
            current_key = "_".join(insertion.split("_")[:2])
            result -= (self.two_diagram(sink, origin, reduced)[:, tf]
                       * self.data["VEV"]["j"][current_key])[:, None]
        return result

    def three(self, sink, origin, insertion, diagrams):
        result = np.zeros((self.sample_count, int(insertion.split("_")[-1]) + 1), dtype=complex)
        forward = self.data["3pt"].get(sink + "_" + origin, {}).get(insertion, {})
        reverse = self.data["3pt"].get(origin + "_" + sink, {}).get(insertion, {})
        partners = {"B3pt", "W3pt", "Z3pt", "T-j", "T-pi0f-j", "T-jPf",
                    "B3pt-pi0f", "W3pt-pi0f", "Z3pt-pi0f"}
        if "NJN-pi0f" not in forward:
            partners.add("NJN-pi0i")
        result += np.sum([self.three_diagram(sink, origin, insertion, diagram)
                          for diagram in forward if diagram in diagrams], axis=0)
        partner = np.zeros_like(result) + np.sum([
            self.three_diagram(origin, sink, insertion, diagram)
            for diagram in reverse if diagram in diagrams and diagram in partners], axis=0)
        result += partner[:, ::-1].conj()  # gtCj['id'] = +1
        return result

    def three_matrix(self, tf, diagrams=yn.diags_all, current="j+"):
        matrices = []
        for ops in [OPS, [yn.op_flipl(op) for op in OPS]]:
            matrix = np.transpose([[self.three(a, b, f"id_{current}_{tf}", diagrams)
                                    for b in ops] for a in ops], (2, 3, 0, 1))
            matrices.append((matrix + matrix[:, ::-1].swapaxes(2, 3).conj()) / 2)
        # Both operators have the same row: row-sign product and fourCPTstar['id'] are +1.
        return (matrices[0] + matrices[1].conj()) / 2


def compact_topology_data(raw_path, reference_path, block_size, time_extent):
    """Validate against production matrices, then retain only reusable small arrays."""
    saved = yu.load_pkl(reference_path)
    if saved is None:
        raise FileNotFoundError(reference_path)
    c2, c3, matched = saved[:3]
    data, cfgs = read_scalar_contractions(raw_path, block_size, c3)
    if len(cfgs) // block_size != len(c2):
        raise ValueError("Blocking differs from production")
    connected = {tf: saved[3][tf][:, :, 0, 0].real for tf in c3} if len(saved) > 3 else None
    contractions = ScalarContractions(data, len(c2), time_extent, connected)
    np.testing.assert_allclose(contractions.two_matrix(), c2, rtol=1e-9, atol=2e-12)
    subsets = {"bwz": {}, "direct": {}}
    for tf, full in c3.items():
        np.testing.assert_allclose(contractions.three_matrix(tf), full, rtol=1e-8, atol=2e-12)
        for name, diagrams in [("bwz", BWZ), ("direct", DIRECT)]:
            present = set().union(*(set(v.get(f"id_j+_{tf}", {})) for v in data["3pt"].values()))
            if not diagrams <= present:
                raise ValueError(f"Missing {name} diagrams at ts={tf}: {diagrams - present}")
            subset = contractions.three_matrix(tf, diagrams)
            np.testing.assert_array_equal(subset[:, :, 0, 0], 0)
            np.testing.assert_allclose(subset[:, :, 0, 1], subset[:, ::-1, 1, 0].conj(), rtol=1e-10, atol=1e-12)
            subsets[name][tf] = subset
    metadata = {
        "schema": 1, "ensemble": reference_path.parents[3].name,
        "raw_filename": raw_path.name, "raw_sha256": file_sha256(raw_path),
        "reference_sha256": file_sha256(reference_path),
        "processor_sha256": file_sha256(__file__),
        "configurations": cfgs, "block_size": block_size,
        "used_configurations": len(c2) * block_size,
        "discarded_tail": cfgs[len(c2) * block_size:],
        "operators": OPS, "separations": sorted(c3),
        "diagram_sets": {"bwz": sorted(BWZ), "direct": sorted(DIRECT)},
    }
    return {"metadata": metadata, "c2": c2, "c3": c3,
            "matched_c2": matched, **subsets}
