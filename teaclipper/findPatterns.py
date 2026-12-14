#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct 17 13:47:25 2025

@author: dario (dario.fritzewski@kuleuven.be)
"""

from . import interactiveAmigo
import ast
import csv
import shutil
import traceback
from pathlib import Path
from matplotlib import pyplot as plt


def analyse_all(TICs, LCdir='./TU/', red_name='', version='detrended', STSdir='./STS/',
                analysis_file=2, pattern_path='./AMiGO_patterns/'):
    '''
    Loop through all stars given in the TICs list to find and fit period spacing patterns
    with AMiGO.

    Parameters
    ----------
    TICs : list-like
        All TIC IDs to consider.
    LCdir : str, optional
        Path to the parent directory of your TESSutils reduction. The default is './TU/'.
    red_name : str, optional
        The name of your TU reduction trailing every directory in your LCdir. The default is ''.
    version : str, optional
        Which version of the light curve to read. Either 'TU' meaning the raw LC as produced
        by TESSutils, or 'detrended' meaining the LC after polynomial detrending. The default
        is 'TU'.
    STSdir : str, optional
        Path to the star shadow put. The code assumes the same filename structure as the
        lightcurves. The default is './STS/'.
    analysis_file : int, optional
        Highest executed step in the star shadow analysis. Set to 2 for only pre-whitening,
        or to 5 for the full eclipsing binary chain. The default is 2.
    pattern_path : str, optional
        Path to directory that (will) store the AMiGO results.
        The default is './AMiGO_patterns/'.

    Returns
    -------
    None.

    '''
    # load the GUI
    amigo_gui = interactiveAmigo.InteractivePatternPlotter(pattern_path=pattern_path)

    # read existing pass/fail lists
    if pattern_path[-1] != '/':
        pattern_path += '/'
    try:
        with open(pattern_path + 'fail_list.txt', 'r', encoding='utf-8') as flist:
            failed_TICs = [int(line.rstrip()) for line in flist]
    except FileNotFoundError:
        failed_TICs = []

    try:
        with open(pattern_path + 'pass_list.txt', 'r', encoding='utf-8') as plist:
            passed_TICs = [int(line.rstrip()) for line in plist]
    except FileNotFoundError:
        passed_TICs = []

    # loop through all TICs
    for TIC in TICs:

        if (TIC in passed_TICs) or (TIC in failed_TICs):
            print(f'Skipping {TIC} as it has been analysed before.')
            continue

        try:
            star = interactiveAmigo.StarData(TIC, LCdir=LCdir, red_name=red_name, STSdir=STSdir,
                                             version=version, analysis_file=analysis_file)
        except FileNotFoundError:
            if analysis_file == 5:
                try:
                    star = interactiveAmigo.StarData(TIC, LCdir=LCdir, red_name=red_name,
                                                     STSdir=STSdir, version=version,
                                                     analysis_file=2)
                except FileNotFoundError:
                    print(f'TIC {TIC} could not be found. Skipping.')
                    continue
                except Exception as e:
                    print(f"Error processing TIC {TIC}: {e}")
                    continue
            else:
                print(f'TIC {TIC} could not be found. Skipping.')
                continue
        except Exception as e:
            print(f"Error processing TIC {TIC}: {e}")
            continue
        # call the analysis
        gui = interactiveAmigo.InteractivePatternPlotter(pattern_path=pattern_path)
        try:
            gui.make_analysis(star)
        except Exception:
            print(f'TIC {TIC}: analysis failed, skipping.')
            traceback.print_exc()
        finally:
            plt.close(gui.fig)


def _read_tic_list(path: Path) -> set:
    if not path.exists():
        return set()
    tics = set()
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            s = line.strip()
            if s:
                try:
                    tics.add(int(s))
                except ValueError:
                    pass
    return tics


def _ensure_flat_amigo_files(amigo_root: Path, tic: int, meta_by_tic: dict) -> None:
    """Stage ``TIC<tic>_spacings.amigo`` and ``TIC<tic>_modelling_summary.csv`` in ``amigo_root``."""
    flat_amigo = amigo_root / f'TIC{tic}_spacings.amigo'
    sub_dir = amigo_root / f'TIC{tic}'
    if not flat_amigo.exists():
        sub_amigo = sub_dir / f'TIC{tic}_spacings.amigo'
        if sub_amigo.exists():
            shutil.copy2(sub_amigo, flat_amigo)

    flat_summary = amigo_root / f'TIC{tic}_modelling_summary.csv'
    if not flat_summary.exists():
        sub_summary = sub_dir / f'TIC{tic}_modelling_summary.csv'
        if sub_summary.exists():
            shutil.copy2(sub_summary, flat_summary)
        elif tic in meta_by_tic:
            row = meta_by_tic[tic]
            f_rot = float(row['f_rot_d_inv'])
            pi0 = float(row['pi_0_s'])
            k = int(row['k'])
            m = int(row['m'])
            cmd = repr({
                'frot_bnd': [round(max(0.0, f_rot - 0.2), 3), round(f_rot + 0.2, 3), 0.005],
                'Pi0_bnd': [int(max(500, round(pi0 - 600, -1))), int(round(pi0 + 600, -1)), 10],
                'kval': k,
                'mval': m,
                'nthreads': 16,
            })
            cols = ['frot', 'frot_e', 'Pi0', 'Pi0_e', 'alpha', 'chi2_min', 'amigo_command', 'gyre_dir']
            with flat_summary.open('w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerow({
                    'frot': f_rot, 'frot_e': 0.0, 'Pi0': pi0, 'Pi0_e': 0.0,
                    'alpha': float(row['alpha_g']), 'chi2_min': float(row['chi2_red']),
                    'amigo_command': cmd, 'gyre_dir': '',
                })


def vet_automatic_patterns(amigo_root, TICs=None, LCdir='./TU/', red_name='',
                           version='detrended', STSdir='./STS/', analysis_file=2,
                           skip_vetted=True):
    """
    Launch ``interactiveAmigo`` to manually vet, adjust, or reject patterns
    produced by :func:`teaclipper.automaticPattern.run_pattern_finder`.
    """
    root = Path(amigo_root)
    import matplotlib
    backend = matplotlib.get_backend().lower()
    if 'inline' in backend or 'agg' == backend:
        for candidate in ('Qt5Agg', 'QtAgg', 'MacOSX', 'TkAgg'):
            try:
                plt.switch_backend(candidate)
                print(f'Switched matplotlib backend from {backend} to {candidate} for interactive GUI.')
                break
            except Exception:
                continue
        else:
            raise RuntimeError(
                f'Matplotlib backend "{backend}" is non-interactive; run `%matplotlib qt` in Spyder before calling vet_automatic_patterns().'
            )
    meta_csv = root / 'all_stars_pattern_metadata.csv'
    meta_by_tic = {}
    if meta_csv.exists():
        with meta_csv.open('r', newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                t = int(row['tic'])
                if t not in meta_by_tic or int(row.get('pattern_rank', 1)) == 1:
                    meta_by_tic[t] = row

    if TICs is None:
        if meta_by_tic:
            TICs = sorted(
                meta_by_tic.keys(),
                key=lambda t: float(meta_by_tic[t].get('score', 0.0)),
                reverse=True,
            )
        else:
            TICs = sorted(
                int(p.name[3:]) for p in root.glob('TIC*')
                if p.is_dir() and p.name[3:].isdigit()
            )

    done = set()
    if skip_vetted:
        done |= _read_tic_list(root / 'pass_list.txt')
        done |= _read_tic_list(root / 'softfail_list.txt')
        done |= _read_tic_list(root / 'fail_list.txt')

    for tic in TICs:
        tic = int(tic)
        if tic in done:
            print(f'Skipping {tic} (already vetted).')
            continue
        _ensure_flat_amigo_files(root, tic, meta_by_tic)
        try:
            star = interactiveAmigo.StarData(
                tic, LCdir=LCdir, red_name=red_name, STSdir=STSdir,
                version=version, analysis_file=analysis_file,
            )
        except Exception as exc:
            print(f'TIC {tic}: could not load StarData ({exc}). Skipping.')
            continue
        gui = interactiveAmigo.InteractivePatternPlotter(pattern_path=str(root) + '/')
        try:
            gui.make_analysis(star)
        except Exception:
            print(f'TIC {tic}: vetting GUI failed, skipping.')
            traceback.print_exc()
        finally:
            plt.close(gui.fig)
