"""B64 Appendix E. Run the final cells of the light and strange/charm notebooks."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import util as yu
import util_codex as yuc

LOWERS = range(8, 19, 2)
CASES = dict(I=yu.func_ratioSYMshare_2st, II=yu.func_ratioSYM_2st,
             III=yu.func_ratioSYM_2st_share11, IV=yu.func_ratioSYM_2st_0ra11)


def window(data, low, cut):
    ts, ti = np.array([(s, i) for s in sorted(data) if s >= low
                       for i in range(cut, s // 2 + 1)]).T
    return ts, ti, np.column_stack([data[s][:, i] for s, i in zip(ts, ti)])


def fit(model, data, start, **options):
    center, score, nd, _ = yu.jackfit(model, data, start, getFilterInfoQ=True,
                                       maxfev=3000, **options)
    pars, _, dof, warnings = yu.jackfit(model, data, center[0], maxfev=3000, **options)
    if warnings or dof != nd or not np.isfinite(pars).all():
        raise ValueError(f'Check fit with seed {start} and {warnings} warnings')
    return pars, float(score[0]), nd


def scan(ratios, unit, reference, p2=None, offset=0):
    """Use the nominal cut as the initial guess at each lower bound."""
    sym = yu.symmetrizeRatio(ratios)
    result = {}
    low0, cut0 = reference[0]
    for low in LOWERS:
        cuts = range(1 + offset, 5 + offset)
        for cut in sorted(cuts, key=lambda x: x != cut0):
            if low < 2 * cut:
                continue
            ts, ti, data = window(sym, low, cut)
            if p2 is None:
                def model(p):
                    return np.full(data.shape[1], p[0])
                start = [data.mean()]
                options = dict(mask='uncorrelated')
            else:
                def model(p):
                    return CASES['IV'](ts, ti, *p)
                start = (reference[1] if cut == cut0 else result[low, cut0][0]).mean(0)
                options = dict(parsExtra_jk=p2[:, 1:])
            pars, score, nd = fit(model, data, start, **options)
            result[low, cut] = pars, score, nd
    selected = result[low0, cut0][0][:, 0] * unit
    np.testing.assert_allclose(selected, reference[1][:, 0] * unit, atol=.01, rtol=1.e-4)
    for (low, cut), (pars, score, nd) in sorted(result.items()):
        g = pars[:, 0] * unit
        print(low, cut, 'MeV', yu.jackme(g), 'shift', yu.jackme(g-selected),
              'chi2/dof', score, nd, 'gap' if p2 is not None else '',
              yu.jackme(pars[:, 1]*yu.ens2aInv['b']) if p2 is not None else '')
    return result


def joint_fits(c2, c3, p2, ratios, unit):
    """Fit the correlators in one data vector with the full cross-covariance."""
    ts, ti, data3 = window(yu.symmetrizeRatio(c3), 12, 2)
    times = np.arange(8, yu.find_fitmax(yu.jackmap(yu.c2pt2meff, c2)) + 1)
    data = np.column_stack([c2[:, times], data3])
    scale = data.mean(0)
    e, d, r = p2.mean(0)
    norm = scale[0] / yu.func_c2pt_2st(times[0], e, 1, d, r)
    results = {}
    print('Joint C2 range', times[[0, -1]])
    for case, ratio in ratios.items():
        def model(p):
            e, d, r, a = p[:4]
            two = yu.func_c2pt_2st(times, e, a*norm, d, r)
            # Restore the denominator analytically. No measured C2 enters C3.
            three = (yu.func_c2pt_2st(ts, e, a*norm, d, r)
                     * CASES[case](ts, ti, *p[4:], d, r))
            return np.concatenate([two, three])/scale
        start = [e, d, r, 1., *ratio.mean(0)]
        pars, score, nd = fit(model, data/scale, start)
        pars[:, 3] *= norm
        results[case] = pars, score, nd
        print('Joint', case, yu.jackme(pars[:, 4]*unit), 'shift',
              yu.jackme((pars[:, 4]-ratio[:, 0])*unit), 'chi2/dof', score, nd)
        if case == 'I':
            # Fix only the common gap to the two-point fit on each sample.
            def fixed_gap(p):
                return model([p[0], p[-1], *p[1:-1]])

            fixed, _, _ = fit(fixed_gap, data/scale, [e, r, 1., *ratio.mean(0)],
                              parsExtra_jk=p2[:, 1:2])
            print('Case I gap (MeV), two-point and joint',
                  yu.jackme(p2[:, 1]*yu.ens2aInv['b']), yu.jackme(pars[:, 1]*yu.ens2aInv['b']))
            print('Joint I with fixed gap', yu.jackme(fixed[:, 3]*unit),
                  'shift from two-step', yu.jackme((fixed[:, 3]-ratio[:, 0])*unit))
    return results


def light_inputs(c2, c3, standard, filtered, p2, scans, lg, unit):
    selected = {k: next(f for f in fits if f[0] == (12, 2)) for k, fits in scans.items()}
    ratios = {k: f[1] for k, f in selected.items()}
    joint = joint_fits(c2, c3, p2, ratios, unit)
    left = scan(standard, unit, selected['IV'], p2)
    right = scan(filtered, unit, lg, p2, offset=2)
    return dict(joint=joint, ratios=ratios, left=left, right=right, unit=unit)


def heavy_inputs(standard, full, selected, alternate, unit, p2=None):
    return dict(left=scan(standard, unit, selected, p2), right=scan(full, unit, alternate),
                unit=unit, windows=(selected[0], alternate[0]))


STYLE = yuc.paper_style()


@plt.rc_context({'lines.markersize': 2.35, 'lines.markeredgewidth': .65,
                 'lines.linewidth': .72, 'errorbar.capsize': 1.35,
                 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                 'axes.labelsize': 8.5, 'savefig.pad_inches': .025})
def scans(name, ylabel, labels, left, right, unit, windows, limits=(0, 80)):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(3.55, 2.35))
    fig.subplots_adjust(left=.15, right=.995, wspace=0, top=.815, bottom=.35)
    axes[0].set_ylabel(ylabel + ' [MeV]', labelpad=2)
    axes[0].set_yticks([0, 100, 200, 300] if limits[0] < 0 else range(0, 81, 20))
    for col, (ax, results, window0) in enumerate(zip(axes, (left, right), windows)):
        ax.set(xlim=(7,19), xticks=list(LOWERS), ylim=limits)
        ax.set_xlabel(r'$t_s^{\rm low}/a$', labelpad=1)
        ax.tick_params(pad=2, length=2.5)
        trans = ax.get_xaxis_transform()
        cuts = sorted({c for _, c in results})
        keys = [Line2D([],[],marker='None',ls='none',label=r'$t_{\rm ins}^{\rm cut}/a$')]
        ax.plot([0,1],[-.31,-.31],transform=ax.transAxes,color='.55',lw=.45,clip_on=False,
                marker='None',ls='-')
        for j, cut in enumerate(cuts):
            color, marker = yu.colors8[j], yu.fmts8[j]
            keys.append(Line2D([],[],marker=marker,color=color,mfc=color,ls='none',label=str(cut)))
            row = -.383 - j*.118
            if col == 0:
                ax.plot(6.42,row,marker=marker,color=color,mfc=color,transform=trans,clip_on=False)
            for low in LOWERS:
                if low < 2*cut:
                    ax.text(low,row,'–',color='.55',ha='center',va='center',transform=trans)
                    continue
                pars, score, nd = results[low, cut]
                mean, err = yu.jackme(pars[:, 0]*unit)
                x = low + (j-1.5)*.415
                selected = (low, cut) == window0
                yuc.errorbar_with_selected(ax, x, mean, err, 0 if selected else None,
                                           color=color, fmt=marker, mfc=color, ls='none', star_size=4.5)
                box = None
                if selected:
                    box = dict(boxstyle='square,pad=.08',fc='white',ec=color,lw=.55)
                ax.text(low,row,f'{score/nd:.2f}',color=color,ha='center',va='center',
                        transform=trans,fontsize=6.7,bbox=box)
        ax.legend(handles=keys, title=labels[col], title_fontsize=8, fontsize=7,
                  loc='lower center', bbox_to_anchor=(.5,1.012), ncol=5, frameon=False,
                  handlelength=.6, handletextpad=.18, columnspacing=.65, labelspacing=.24,
                  borderaxespad=0, borderpad=.15)
    axes[0].text(-.165,-.56,r'$\chi^2/\mathrm{dof}$',rotation=90,ha='center',va='center',
                 transform=axes[0].transAxes,fontsize=7.5)
    axes[1].plot([0,0],[-.8,-.31],transform=axes[1].transAxes,color='.55',lw=.45,clip_on=False,
                 marker='None',ls='-')
    yu.finalizePlot(name,tightQ=False)


def heavy_plots(strange, charm):
    with plt.rc_context(STYLE):
        scans('sigma_s_windows',r'$\sigma_s$',
              (r'$R_{\rm std}$, IV',r'$R_{\rm GEVP}$, constant'), **strange)
        scans('sigma_c_windows',r'$\sigma_c$',
              (r'$R_{\rm std}$, constant',r'$R_{\rm GEVP}$, constant'), limits=(-50,350), **charm)


def comparison(ratios, joint, unit):
    fig, ax = plt.subplots(figsize=(3.35, 2.06))
    for i, case in enumerate(CASES):
        for j, (dx, g, label) in enumerate([
            (-.13, ratios[case][:, 0], 'Two-step fit'),
            (.13, joint[case][0][:, 4], 'Joint fit')]):
            yu.errorbar(ax, i+dx, *yu.jackme(g*unit), fmt=yu.fmts8[j], color=yu.colors8[j],
                        mfc=yu.colors8[j] if j==0 else 'white', label=label if i==0 else None)
    ax.set(xticks=range(len(CASES)),xticklabels=list(CASES),ylabel=r'$\sigma_{\pi N}$ [MeV]',
           xlim=(-.5,len(CASES)-.5),ylim=(35,57))
    ax.legend(loc='upper left',ncol=2,handlelength=1,handletextpad=.3,columnspacing=1)
    yu.finalizePlot('sigma_piN_joint', tightQ=False)


def light_plots(joint, ratios, left, right, unit):
    with plt.rc_context(STYLE):
        scans('sigma_piN_windows',r'$\sigma_{\pi N}$',(r'$R_{\rm std}$, IV',r'$R_{\rm LG}$, IV'),
              left, right, unit, ((12,2),(12,4)))
        comparison(ratios,joint,unit)
