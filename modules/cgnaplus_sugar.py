"""
Sugar atoms for cgNA+ structures, in two short steps. Written to be copied into the cgNA+ code.

  a) sugar_inputs(seq, w)                 one strand -> model inputs (N x 54) and which model each row needs
  b) predict_sugar(inputs, which, models) model inputs -> the six sugar atoms of every nucleotide (N x 18)

  sugar_for_pdb(seq, w, models) does a) and b) for both strands and moves the sugars into the structure;
  its two tables are what the PDB builder takes as watson_sugar and crick_sugar.

  o3_to_bonded_residue(Pw, Pc) is needed once sugars are written: the O3' of a phosphate group is bonded to
  the C3' of the nucleotide on its 5' side, so in a PDB file it belongs to that residue, not to the residue
  of its P.

This file gives the same model inputs as the main scripts of this folder (1_build_data.py ... 6_write_pdb.py),
without the MD reading code around them. It needs only numpy, pandas, xgboost, the cgNA+ modules (frames,
Etrans) and the ideal atoms of Ideal_coords_2.py. Inside this folder, run "import sugar" first: it puts
original/ and the cgNA+ modules on the search path.

Example
    import sugar, cgnaplus_sugar
    models = cgnaplus_sugar.load_models('models')
    inputs, which = cgnaplus_sugar.sugar_inputs(seq, w)                 # a)
    sugar_local = cgnaplus_sugar.predict_sugar(inputs, which, models)   # b)
    watson_sugar, crick_sugar = cgnaplus_sugar.sugar_for_pdb(seq, w, models)

How one input row is made (nucleotide k of a strand, numbered 0 to N-1 from 5' to 3')
  Take the 3-base window around k from w (54 numbers), build its frames with cgDNAUtils.frames, and write
  everything in the frame of base k:
    - the letters of the previous, own and next nucleotide (one-hot, order A C G T)       12 numbers
    - C1' and the glycosidic N (N9 for A, G; N1 for C, T) of the previous and next base   12 numbers
    - the five atoms of the phosphate group before k (p5) and after k (p3)                30 numbers
  The own base is not an input: in its own frame it is the same for a given letter.
  At the 5' end there is no previous nucleotide and no p5; at the 3' end no next nucleotide and no p3.
  Those 25 numbers are NaN, and the row goes to the 5' end model or the 3' end model instead of the
  interior model.

  The window is bases k-1, k, k+1 (interior), bases 0, 1, 2 (5' end, k = 0) or N-3, N-2, N-1 (3' end, k = N-1).

Output of the models: x y z of C5', C4', O4', C1', C3', C2' (order of sugar_atom_label), in the frame of the own
base. To place them in the structure: atoms @ R.T + r, the same rule as for the ideal base atoms.

The Crick strand
  It is read as its own strand: sequence comp(seq) (the reverse complement) and coordinates c = Etrans(N) w.
  Its row m (5'->3') sits on base pair N-1-m, and its base frame is Rc @ diag(1, -1, -1).

What this file does not do
  The sugars are predicted one by one, so a bond to the base or to a phosphate can come out too long or too
  short, mostly in Monte-Carlo samples. The main scripts repair this afterwards (least-squares fit in
  sugar/pdb.py, or an AmberTools minimisation); that step is not needed to get the sugars, and is left out here.
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from pathlib import Path

from .cgDNAUtils import frames, comp
from .E_transform import Etrans                   # cgNA+ module: Watson description -> Crick description
from .Ideal_coords_2 import A, C, G, T, P          # ideal atoms; first atom C1', second the glycosidic N

sugar_atom_label = [
                        'C5px', 'C5py', 'C5pz',
                        'C4px', 'C4py', 'C4pz',
                        'O4px', 'O4py', 'O4pz',
                        'C1px', 'C1py', 'C1pz',
                        'C3px', 'C3py', 'C3pz',
                        'C2px', 'C2py', 'C2pz'
                        ]



IDEAL = {'A': A, 'C': C, 'G': G, 'T': T, 'P': P}
LETTERS = 'ACGT'
FLIP = np.diag([1.0, -1.0, -1.0])                # Crick base frames: the same flip as Pmat in frames
MODEL_FILES = {'interior': 'interior_xgbr.json', 'end5': 'end5_xgbr.json', 'end3': 'end3_xgbr.json'}


MODEL_DIR = Path(__file__).resolve().parent.parent / "Sugar_parameters"

def load_sugar_models(model_dir=MODEL_DIR):
    """the three XGBoost models: interior, 5' end (first nucleotide of a strand), 3' end (last nucleotide)"""
    models = {}
    for name, filename in MODEL_FILES.items():
        models[name] = xgb.Booster()
        models[name].load_model(f'{model_dir}/{filename}')
    return models


def one_hot(letter):
    vector = np.zeros(4)
    vector[LETTERS.index(letter)] = 1
    return vector


def place(ideal, R, r):
    """ideal atoms (rows) -> their place: rotation, then translation (as fit_atomistic_coords)"""
    return np.matmul(np.asarray(ideal, float), R.T) + r


# ----------------------------------------------------------------------------------------------------------
# a) sequence and coordinates -> model inputs
# ----------------------------------------------------------------------------------------------------------
def sugar_inputs(seq, w):
    """
    seq : sequence of one strand, 5'->3', N letters
    w   : cgNA+ coordinates of that strand, 24N-18 values
    Returns inputs (N, 54) float32 with NaN on a missing side, and which (N names: 'end5', 'interior' or 'end3').
    """
    seq = seq.upper()
    n = len(seq)
    w = np.asarray(w, float).ravel()
    assert n >= 3 and w.size == 24 * n - 18, (n, w.size)

    inputs = np.full((n, 54), np.nan, np.float32)        # a side that does not exist stays NaN, letters included
    which = []
    for k in range(n):
        if k == 0:
            first, own, name = 0, 0, 'end5'
        elif k == n - 1:
            first, own, name = n - 3, 2, 'end3'
        else:
            first, own, name = k - 1, 1, 'interior'
        which.append(name)

        window = w[24 * first: 24 * first + 54]
        letters = seq[first: first + 3]
        _, _, _, _, Rw, rw, Rpw, rpw, _, _ = frames(window)
        R, r = Rw[own].T, rw[own]                 # everything is written in the frame of the own base

        def base(j):
            """C1' and N of window base j, own base frame, 6 numbers"""
            return place(IDEAL[letters[j]][:2], np.matmul(R, Rw[j]), np.matmul(R, rw[j] - r)).ravel()

        def phosphate(j):
            """phosphate group j of the window (1: between bases 0 and 1, 2: between 1 and 2), 15 numbers"""
            return place(IDEAL['P'], np.matmul(R, Rpw[j]), np.matmul(R, rpw[j] - r)).ravel()

        row = inputs[k]
        row[4:8] = one_hot(letters[own])                              # own letter
        if own > 0:                                                    # a previous nucleotide exists
            row[0:4] = one_hot(letters[own - 1])
            row[12:18] = base(own - 1)
            row[24:39] = phosphate(own)                                # p5
        if own < 2:                                                    # a next nucleotide exists
            row[8:12] = one_hot(letters[own + 1])
            row[18:24] = base(own + 1)
            row[39:54] = phosphate(own + 1)                            # p3
    return inputs, which


# ----------------------------------------------------------------------------------------------------------
# b) model inputs -> sugar atoms
# ----------------------------------------------------------------------------------------------------------
def predict_sugar(inputs, which, models):
    """
    inputs, which : output of sugar_inputs
    models        : output of load_models
    Returns (N, 18): x y z of C5', C4', O4', C1', C3', C2' of each nucleotide, in the frame of its own base.
    """
    which = np.asarray(which)
    sugar = np.zeros((len(which), 18), np.float32)
    for name, model in models.items():
        rows = np.flatnonzero(which == name)
        if rows.size:
            sugar[rows] = model.predict(xgb.DMatrix(inputs[rows]))
    return sugar


# ----------------------------------------------------------------------------------------------------------
# both strands, in the structure (for the PDB builder)
# ----------------------------------------------------------------------------------------------------------
def sugar_for_pdb(seq, w, models):
    """
    seq, w : Watson sequence and cgNA+ coordinates (24N-18) of one structure
    Returns watson_sugar, crick_sugar: tables indexed by base pair 0..N-1, columns sugar_atom_label (18),
    global coordinates (the same frame as the bases and phosphates placed from frames(w)).
    """
    n = len(seq)
    _, _, Rc, rc, Rw, rw, _, _, _, _ = frames(w)

    watson = predict_sugar(*sugar_inputs(seq, w), models)
    crick = predict_sugar(*sugar_inputs(comp(seq), np.matmul(Etrans(n), w)), models)

    rows_w, rows_c = {}, {}
    for b in range(n):
        rows_w[b] = place(watson[b].reshape(6, 3), Rw[b], rw[b]).ravel()
        m = n - 1 - b                                                   # Crick nucleotide on base pair b
        rows_c[b] = place(crick[m].reshape(6, 3), np.matmul(Rc[b], FLIP), rc[b]).ravel()
    watson_sugar = pd.DataFrame.from_dict(rows_w, orient='index', columns=sugar_atom_label)
    crick_sugar = pd.DataFrame.from_dict(rows_c, orient='index', columns=sugar_atom_label)
    return watson_sugar, crick_sugar


# ----------------------------------------------------------------------------------------------------------
# O3' in the residue it is bonded to (for the PDB file)
# ----------------------------------------------------------------------------------------------------------
def move_o3(groups, o3_goes_to):
    """
    groups : {key: P, OP1, OP2, O5', O3'} (tables with atom names as index), key = residue of the P
    o3_goes_to(key) : residue whose C3' the O3' of that group is bonded to
    Returns {residue: P, OP1, OP2, O5' of its own group, then the O3' it is bonded to}.
    """
    own = {key: group.drop(index="O3'") for key, group in groups.items() if len(group)}
    o3 = {o3_goes_to(key): group.loc[["O3'"]] for key, group in groups.items() if len(group)}
    return {key: pd.concat([part[key] for part in (own, o3) if key in part]) for key in sorted(set(own) | set(o3))}


def o3_to_bonded_residue(watson_phosphates, crick_phosphates):
    """
    Phosphate groups as placed from frames, keyed by base pair: Watson group k lies between base pairs
    k-1 and k, Crick group k between k and k+1. Their O3' goes to residue k-1 (Watson) and k+1 (Crick).
    Then the only atoms missing in the file are O5' at the two 5' ends and O3' at the two 3' ends.
    """
    return move_o3(watson_phosphates, lambda k: k - 1), move_o3(crick_phosphates, lambda k: k + 1)
