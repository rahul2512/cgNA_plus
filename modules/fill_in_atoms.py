import numpy as np
import pandas as pd
from .cgnaplus_sugar import sugar_for_pdb, load_sugar_models, o3_to_bonded_residue
from .cgDNAUtils import frames
####### Ideal coordinate matrix 
A = np.array([
              [-2.479, 5.346, 0.000],     # C1'
              [-1.291, 4.498, 0.000],     # N9
              [-1.267, 3.124, 0.000],   # C4
              [ 0.024, 4.897, 0.000],    # C8
              [-2.320, 2.290, 0.000],    # N3
              [ 0.877, 3.902, 0.000],    # N7
              [ 0.071, 2.771, 0.000],    # C5
              [ 0.369, 1.398, 0.000],    # C6
              [ 1.611, 0.909, 0.000],    # N6
              [-0.668, 0.532, 0.000],    # N1
              [-1.912, 1.023, 0.000]    # C2
              ])   


C = np.array([
              [-2.477, 5.402, 0.000],    # C1'
              [-1.285, 4.542, 0.000],    # N1
              [-1.471, 3.158, 0.000],     # C2
              [-0.023, 5.068, 0.000],     # C6
              [-0.391, 2.344, 0.000],    # N3
              [ 1.056, 4.275, 0.000],    # C5
              [ 0.837, 2.868, 0.000],    # C4
              [-2.628, 2.709, 0.001],    # O2
              [ 1.875, 2.027, 0.000]    # N4
              ])   # C6 # 9



T = np.array([
              [-2.481, 5.354, 0.000],    # C1'
              [-1.284, 4.500, 0.000],    # N1
              [-1.462, 3.135, 0.000],    # C2
              [-0.024, 5.057, 0.000],    # C6
              [-0.298, 2.407, 0.000],    # N3 #10 
              [ 1.106, 4.338, 0.000],    # C5
              [ 0.994, 2.897, 0.000],    # C4
              [-2.562, 2.608, 0.000],    # O2
             [ 2.466, 4.961, 0.001],    # C7
              [ 1.944, 2.119, 0.000]    # O4
              ])

G = np.array([
              [-2.477, 5.399, 0.000],     # C1'
              [-1.289, 4.551, 0.000],    # N9
              [-1.265, 3.177, 0.000],      # C4
              [ 0.023, 4.962, 0.000],    # C8
              [-2.342, 2.364, 0.000],    # N3
              [ 0.870, 3.969, 0.000],    # N7
              [ 0.071, 2.883, 0.000],    # C5
              [ 0.424, 1.460, 0.000],    # C6
              [ 1.554, 0.955, 0.000],    # O6
              [-0.700, 0.641, 0.000],    # N1
              [-1.999, 1.087, 0.000],    # C2
             [-2.949, 0.139,-0.001]    # N2
              ])    

U = np.array([
              [-2.481, 5.354,  0.000],   # C1'
              [-1.284, 4.500,  0.000],   # N1
              [-1.462, 3.131,  0.000],   # C2
              [-2.563, 2.608,  0.000],   # O2
              [-0.302, 2.397,  0.000],   # N3
              [ 0.989, 2.884,  0.000],   # C4
              [ 1.935, 2.094, -0.001],   # O4
              [ 1.089, 4.311,  0.000],   # C5
              [-0.024, 5.053,  0.000]    # C6
             ])

P = np.array([[ 0.0000, 0.0000,  0.0000],   # P
              [-1.2082, 0.8543,  0.0003],   # OP1
              [ 1.2083, 0.8547,  0.0000],   # OP2
              [ 0.0000,-0.9302,  1.3149],   # O5'
              [ 0.0000,-0.9296, -1.3145]])   # O3'

P5 = np.array([[ 0.0000,-0.9302,  1.3149],   # O5'
               [ 0.0000,-0.9296, -1.3145]])   # O3'

atom_names = {
    'A': ["C1'", "N9", "C4", "C8", "N3", "N7", "C5", "C6", "N6", "N1", "C2"],
    'T': ["C1'", "N1", "C2", "C6", "N3", "C5", "C4", "O2", "C7", "O4"],
    'U': ["C1'", "N1", "C2", "O2", "N3", "C4", "O4", "C5", "C6"],
    'C': ["C1'", "N1", "C2", "C6", "N3", "C5", "C4", "O2", "N4"],
    'G': ["C1'", "N9", "C4", "C8", "N3", "N7", "C5", "C6", "O6", "N1", "C2", "N2"],
    'P': ["P", "OP1", "OP2", "O5'", "O3'"],
    'P5': ["O5'", "O3'"],
}

ideal_atoms_all = {
    key: pd.DataFrame(coords, index=atom_names[key], columns=['x', 'y', 'z'])
    for key, coords in {'A': A, 'T': T, 'C': C, 'G': G, 'U': U, 'P': P, 'P5': P5}.items()
}


def add_terminal_oxygens(phosphates, sugar, crick=False):
    result = {key: value.copy() for key, value in phosphates.items()}
    indices = sorted(sugar.index, reverse=crick)  # 5' -> 3'

    if len(indices) < 2:
        raise ValueError("At least two residues are required")

    ends = [
        # terminal, neighbor, oxygen, sugar anchors
        (indices[0], indices[1], "O5'", ("C5", "C4", "O4")),
        (indices[-1], indices[-2], "O3'", ("C3", "C4", "C2")),
    ]

    for target, neighbor, oxygen, anchors in ends:
        if target in result and oxygen in result[target].index:
            continue

        def sugar_coords(index):
            columns = [
                f"{atom}p{axis}"
                for atom in anchors
                for axis in "xyz"
            ]
            return sugar.loc[index, columns].to_numpy(dtype=float).reshape(3, 3)

        source = sugar_coords(neighbor)
        destination = sugar_coords(target)

        u, _, vt = np.linalg.svd(
            (source - source.mean(axis=0)).T
            @ (destination - destination.mean(axis=0))
        )
        correction = np.eye(3)
        correction[-1, -1] = np.linalg.det(u @ vt)
        rotation = u @ correction @ vt

        neighbor_oxygen = result[neighbor].loc[oxygen].to_numpy(dtype=float)

        direction = (neighbor_oxygen - source[0]) @ rotation
        direction /= np.linalg.norm(direction)
        position = destination[0] + 1.43 * direction

        columns = result[target].columns if target in result else result[neighbor].columns
        row = pd.DataFrame([position], index=[oxygen], columns=columns)
        result[target] = (
            pd.concat([result[target], row]) if target in result else row
        )

    return result

def fit_atomistic_coords(rot,trans,seq):
    c = {}
    for enum,k in enumerate(rot.keys()):
        try:
            c[k] = np.matmul(ideal_atoms_all[seq[enum]],rot[k].T) + trans[k] ## rotation followed by translation
        except:
            None   ### so now the 3' phos is ignored 
    return c


def fit_atomistic_coords2(rot,trans,seq, flipR = False):
    if flipR:
        for k in rot.keys():
            try:
                rot[k] = np.matmul(rot[k], np.diag([1, -1, -1]))
            except:
                None
    c = {}
    for enum,k in enumerate(rot.keys()):
        try:
            c[k] = np.matmul(ideal_atoms_all[seq[enum]],rot[k].T) + trans[k] ## rotation followed by translation
        except:
            None
    return c


def dicts_to_amber_pdb_df(
    watson_bases: dict,
    crick_bases: dict,
    watson_phosphates: dict | None = None,
    crick_phosphates: dict | None = None,
    watson_sequence: str = "",
    watson_sugar: pd.DataFrame | None = None,
    crick_sugar: pd.DataFrame | None = None,
    crick_sequence: str = "",
    watson_chain: str = "A",
    crick_chain: str = "B",
    prime_names: bool = True,
    include_c1p: bool = True,
    crick_3to5: bool = True,
    deduplicate_c1p: bool = True,
    mark_3prime_end: bool = True,
    occupancy: float = 1.00,
    tempfactor: float = 0.00,
    molecule: str = "DNA",
) -> pd.DataFrame:
    """
    Convert Watson/Crick base, optional phosphate, and optional sugar coordinates + sequence
    into an AMBER-style PDB DataFrame with DG/DC naming, 5' start labels (DG5, DC5, ...),
    continuous resseq across strands, 3'->5' Crick dict indexing support, and TER rows.
    """
    watson_phosphates = watson_phosphates or {}
    crick_phosphates = crick_phosphates or {}
    watson_bases = watson_bases or {}
    crick_bases = crick_bases or {}

    if molecule.upper() == "DNA":
        complement_map = {
            "A": "T",
            "T": "A",
            "G": "C",
            "C": "G",
        }
    elif molecule.upper() == "RNA":
        complement_map = {
            "A": "U",
            "U": "A",
            "G": "C",
            "C": "G",
        }
    elif molecule.upper() == "HYB":
        complement_map = {
            "A": "U",
            "T": "A",
            "G": "C",
            "C": "G",
        }

    watson_seq_5to3 = watson_sequence.strip().upper()
    crick_seq_5to3  = crick_sequence.strip().upper()

    def format_resname(base: str, is_5prime: bool, is_3prime: bool) -> str:
        b = base.strip().upper()
        base_letter = b[1:] if b.startswith("D") and len(b) > 1 else b
        core = f"D{base_letter}"
        if is_5prime:
            return f"{core}5"
        if mark_3prime_end and is_3prime:
            return f"{core}3"
        return core

    def infer_element(atom_name: str) -> str:
        clean = atom_name.strip().upper()
        for ch in clean:
            if ch.isalpha():
                return ch
        return ""

    def normalize_atom_name(name: str) -> str:
        s = str(name).strip()
        if prime_names and len(s) >= 2 and s[-1].lower() == "p" and s[-2].isdigit():
            return s[:-1] + "'"
        return s

    def sugar_zero_based_indices(sugar_df: pd.DataFrame | None) -> set[int]:
        if sugar_df is None or sugar_df.empty:
            return set()
        idx_vals = list(sugar_df.index)
        if all(isinstance(i, (int, np.integer)) for i in idx_vals) and min(idx_vals) >= 1 and 0 not in idx_vals:
            return {int(i) - 1 for i in idx_vals}
        return {int(i) for i in idx_vals if isinstance(i, (int, np.integer))}

    def extract_coord_block(coord_block) -> list[tuple[str, float, float, float]]:
        if coord_block is None:
            return []
        if isinstance(coord_block, pd.DataFrame):
            if coord_block.empty:
                return []
            atom_names = list(coord_block.index)
            vals = coord_block.to_numpy(dtype=float)
        else:
            vals = np.asarray(coord_block, dtype=float)
            if vals.size == 0:
                return []
            if vals.ndim == 1:
                vals = vals.reshape(1, -1)
            atom_names = [f"AT{i + 1}" for i in range(vals.shape[0])]

        extracted = []
        for name, xyz in zip(atom_names, vals):
            s_name = normalize_atom_name(str(name))
            if not include_c1p and s_name.upper() in {"C1P", "C1'", "C1*"}:
                continue
            extracted.append((s_name, float(xyz[0]), float(xyz[1]), float(xyz[2])))
        return extracted

    def extract_sugar_for_idx(sugar_df: pd.DataFrame | None, idx: int) -> list[tuple[str, float, float, float]]:
        if sugar_df is None or sugar_df.empty:
            return []
        if idx in sugar_df.index:
            row = sugar_df.loc[idx]
        elif (idx + 1) in sugar_df.index:
            row = sugar_df.loc[idx + 1]
        else:
            return []

        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]

        atoms_xyz: dict[str, dict[str, float]] = {}
        order: list[str] = []
        for col in row.index:
            c_str = str(col).strip()
            if len(c_str) < 2 or c_str[-1].lower() not in {"x", "y", "z"}:
                continue
            axis = c_str[-1].lower()
            prefix = c_str[:-1]
            if prefix not in atoms_xyz:
                atoms_xyz[prefix] = {}
                order.append(prefix)
            atoms_xyz[prefix][axis] = float(row[col])

        extracted = []
        for prefix in order:
            xyz = atoms_xyz[prefix]
            if {"x", "y", "z"}.issubset(xyz.keys()):
                s_name = normalize_atom_name(prefix)
                if not include_c1p and s_name.upper() in {"C1P", "C1'", "C1*"}:
                    continue
                extracted.append((s_name, xyz["x"], xyz["y"], xyz["z"]))
        return extracted

    records = []
    serial = 1
    resseq = 1

    w_indices = sorted(
        set(watson_phosphates.keys())
        | set(watson_bases.keys())
        | sugar_zero_based_indices(watson_sugar)
    )
    c_indices = sorted(
        set(crick_phosphates.keys())
        | set(crick_bases.keys())
        | sugar_zero_based_indices(crick_sugar)
    )

    if crick_3to5:
        c_indices = list(reversed(c_indices))

    strands = [
        (watson_chain, watson_seq_5to3, watson_phosphates, watson_sugar, watson_bases, w_indices),
        (crick_chain, crick_seq_5to3, crick_phosphates, crick_sugar, crick_bases, c_indices),
    ]

    for chain_id, seq_5to3, phos_dict, sugar_df, base_dict, ordered_indices in strands:
        last_resname = ""
        last_resseq = resseq
        for step, idx in enumerate(ordered_indices):
            base_char = seq_5to3[step] if step < len(seq_5to3) else "N"
            is_5prime = step == 0
            is_3prime = step == len(ordered_indices) - 1
            resname = format_resname(base_char, is_5prime=is_5prime, is_3prime=is_3prime)

            atoms: list[tuple[str, float, float, float]] = []
            seen_names: set[str] = set()

            def add_atoms(atom_list: list[tuple[str, float, float, float]]) -> None:
                for atom_name, x, y, z in atom_list:
                    norm_key = atom_name.upper().replace("P", "'")
                    if deduplicate_c1p and norm_key == "C1'" and norm_key in seen_names:
                        continue
                    seen_names.add(norm_key)
                    atoms.append((atom_name, x, y, z))

            if idx in phos_dict:
                add_atoms(extract_coord_block(phos_dict[idx]))
            add_atoms(extract_sugar_for_idx(sugar_df, idx))
            if idx in base_dict:
                add_atoms(extract_coord_block(base_dict[idx]))

            for atom_name, x, y, z in atoms:
                records.append({
                    "record": "ATOM",
                    "serial": serial,
                    "name": atom_name,
                    "resname": resname,
                    "chain": chain_id,
                    "resseq": resseq,
                    "x": x,
                    "y": y,
                    "z": z,
                    "occupancy": occupancy,
                    "tempfactor": tempfactor,
                    "element": infer_element(atom_name),
                })
                serial += 1

            last_resname = resname
            last_resseq = resseq
            resseq += 1

        if ordered_indices:
            records.append({
                "record": "TER",
                "serial": serial,
                "name": np.nan,
                "resname": last_resname,
                "chain": chain_id,
                "resseq": last_resseq,
                "x": np.nan,
                "y": np.nan,
                "z": np.nan,
                "occupancy": np.nan,
                "tempfactor": np.nan,
                "element": np.nan,
            })
            serial += 1

    columns = [
        "record", "serial", "name", "resname", "chain",
        "resseq", "x", "y", "z", "occupancy", "tempfactor", "element",
    ]
    return pd.DataFrame(records, columns=columns)


def format_pdb_line(row: pd.Series) -> str:
    """Format a single DataFrame row into fixed-width PDB format."""
    record = str(row["record"]).strip().upper()
    serial = int(row["serial"]) if pd.notna(row["serial"]) else 0
    chain = str(row["chain"]).strip()[:1] if pd.notna(row["chain"]) else " "
    resname = str(row["resname"]).strip()[:4] if pd.notna(row["resname"]) else ""
    resseq = int(row["resseq"]) if pd.notna(row["resseq"]) else 0

    if record == "TER":
        return f"TER   {serial:5d}      {resname:>3s} {chain:1s}{resseq:4d}"

    raw_name = str(row["name"]).strip() if pd.notna(row["name"]) else ""
    atom_field = f"{raw_name:<4s}" if len(raw_name) >= 4 else f" {raw_name:<3s}"

    altloc = " "
    icode = " "
    x = float(row["x"])
    y = float(row["y"])
    z = float(row["z"])
    occ = float(row["occupancy"]) if pd.notna(row["occupancy"]) else 1.00
    tfac = float(row["tempfactor"]) if pd.notna(row["tempfactor"]) else 0.00
    element = str(row["element"]).strip().rjust(2)[:2] if pd.notna(row["element"]) else "  "

    return (
        f"{record:<6s}{serial:5d} {atom_field}{altloc:1s}{resname:>3s} {chain:1s}"
        f"{resseq:4d}{icode:1s}   {x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{tfac:6.2f}"
        f"          {element:>2s}"
    )


def save_pdb_df(df: pd.DataFrame, filepath: str, include_end: bool = True) -> str:
    """Save an AMBER-style PDB DataFrame to a .pdb file and return the filepath."""
    if not filepath.lower().endswith(".pdb"):
        filepath = f"{filepath}.pdb"

    lines = [format_pdb_line(row) for _, row in df.iterrows()]
    if include_end:
        lines.append("END")

    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return filepath


def _prepare_for_pdb(ground_state, wseq, cseq, nbp, NA, sugar_models):
    _, _, Rc, rc, Rw, rw, Rpw , rpw , Rpc, rpc = frames(ground_state)
    Bw = fit_atomistic_coords2(Rw , rw , wseq)
    ###### following ensures the crick strand is reversed to match the complementary sequence orientation
    Bc = fit_atomistic_coords2(Rc, rc , cseq[::-1], flipR=True)
    Pw = fit_atomistic_coords2(Rpw, rpw, 'P'*nbp)
    Pc = fit_atomistic_coords2(Rpc, rpc, 'P'*nbp)
    watson_sugar, crick_sugar = sugar_for_pdb(wseq, ground_state, sugar_models)
    Pws, Pcs = o3_to_bonded_residue(Pw, Pc) ### shifts the O3'
    Pws = add_terminal_oxygens(Pws, watson_sugar)
    Pcs = add_terminal_oxygens(Pcs, crick_sugar, crick=True)
    dd = dicts_to_amber_pdb_df(watson_bases = Bw, watson_phosphates = Pws,
                        crick_bases = Bc, crick_phosphates = Pcs, watson_sequence = wseq, crick_sequence = cseq,
                        watson_sugar = watson_sugar, crick_sugar = crick_sugar, molecule=NA)
    return dd
