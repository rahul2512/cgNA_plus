import sys
from ..modules import cgDNAUtils as tools
from .dsDNAclass import dsDNA, _html_savepath
from ..modules.fill_in_atoms import  save_pdb_df, _prepare_for_pdb, format_pdb_line
from ..modules.cgnaplus_sugar import load_sugar_models 

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.colors import qualitative
from plotly.subplots import make_subplots
import scipy as sci
import time
import warnings
from numpy import matlib as mb
from pathlib import Path

class cgDNA:
###########################################################################
#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
#                       CLASS DEFINITION 
#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
###########################################################################
    def __init__(self,sequence,ps='ps2_cgf'):
        if ps == 'ps1':
            self.paramset = 'cgDNA+ps1.mat'
            self.NA = "DNA"
            self.wseq = sequence
            self.cseq = tools.comp(sequence)
        if ps == 'ps2_cur':
            self.paramset = 'cgDNA+_Curves_BSTJ_10mus_FS.mat'
            self.NA = "DNA"
            self.wseq = sequence
            self.cseq = tools.comp(sequence)
        if ps == 'ps2_cgf':
            self.paramset = 'Prmset_cgDNA+_CGF_10mus_int_12mus_ends.mat'
            self.NA = "DNA"
            self.wseq = sequence
            self.cseq = tools.comp(sequence)
        if ps == 'ps_rna':
            self.paramset = 'Prmset_cgRNA+_OL3_CGF_10mus_int_12mus_ends.mat'
            self.NA = "RNA"
            self.wseq = sequence.replace("T", "U")
            self.cseq = tools.comp(sequence).replace("T", "U")
        if ps == 'ps_hyb':
            self.paramset = 'cgHYB+_CGF_OL3_BSC1_10mus_FS_GC_ends.mat'
            self.NA = "HYB"
            self.wseq = sequence
            self.cseq = tools.comp(sequence).replace("T", "U")
        if ps == 'ps_mdna':
            self.paramset = 'Dimethylated-hemi.mat'
            self.NA = "MDNA"
            self.wseq = sequence
            self.cseq = tools.comp(sequence)
        if ps == 'ps_hdna':
            self.paramset = 'Dihmethylated-hemi.mat'
            self.NA = "HDNA"
            self.wseq = sequence
            self.cseq = tools.comp(sequence)
        if ps == 'dna_mle':
            self.paramset = 'cgDNA+_MLE_ends12mus_ends_CGF_BSC1.mat'
            self.NA = "DNA"
            self.wseq = sequence
            self.cseq = tools.comp(sequence)
        self.seq = sequence
        self.nbp = len(sequence)
        self.dofs = 24*self.nbp-18
        self.ground_state,self.stiff = tools.constructSeqParms(sequence,self.paramset)
        self.mc_samples = None
        self.Struct3D = dsDNA()
        self.shapes = {}
        
###########################################################################
#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
#                       CLASS MEHTODS 
#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
###########################################################################    

###########################################################################
#                       2D PLOTS 
###########################################################################    


    def frames(self):
        self.Struct3D.ConstructFromShape(self.ground_state,self.seq)


    def plot2D(self, *cgDNA, RotDeg=0, LineWidth=1, savename=None):
        """Display six-panel coordinate plots; optionally save them as HTML."""
        if RotDeg not in (0, 1):
            raise ValueError("RotDeg must be 0 (rad/5) or 1 (degrees).")
        if LineWidth <= 0:
            raise ValueError("LineWidth must be positive.")
        if savename is not None:
            savepath = _html_savepath(savename)

        structures = (self, *cgDNA)
        coordinates = [tools.DecomposeCoord(structure.ground_state) for structure in structures]
        panels = (
            ("Intra", ("Buckle", "Propeller", "Opening", "Shear", "Stretch", "Stagger"), 0, 1),
            ("Inter", ("Tilt", "Roll", "Twist", "Shift", "Slide", "Rise"), 4, 5),
            ("Watson phosphate", ("Rotation 1", "Rotation 2", "Rotation 3", "Translation 1", "Translation 2", "Translation 3"), 6, 7),
            ("Crick phosphate", ("Rotation 1", "Rotation 2", "Rotation 3", "Translation 1", "Translation 2", "Translation 3"), 2, 3),
        )
        rotation_unit = "degrees" if RotDeg else "rad/5"
        figures = []
        for title, names, rotation_index, translation_index in panels:
            fig = make_subplots(rows=2, cols=3, subplot_titles=names)
            for index, (structure, coords) in enumerate(zip(structures, coordinates)):
                if title == "Intra":
                    x = np.arange(1, structure.nbp + 1)
                elif title == "Inter":
                    x = np.arange(1, structure.nbp) + 0.5
                elif title == "Watson phosphate":
                    x = np.arange(2, structure.nbp + 1)
                else:
                    x = np.arange(1, structure.nbp)
                rotations = coords[rotation_index] * (36 / np.pi if RotDeg else 1)
                values = np.concatenate((rotations, coords[translation_index]), axis=0)
                for i, name in enumerate(names):
                    row, col = divmod(i, 3)
                    unit = rotation_unit if i < 3 else "angstrom"
                    fig.add_trace(go.Scatter(
                        x=x, y=values[i], mode="lines+markers",
                        name=f"Sequence {index + 1}", legendgroup=f"sequence-{index}",
                        showlegend=i == 0 and len(structures) > 1,
                        line=dict(width=LineWidth, color=qualitative.Plotly[index % len(qualitative.Plotly)]),
                        hovertemplate=f"{name}<br>Position: %{{x}}<br>Value: %{{y}} {unit}<extra>Sequence {index + 1}</extra>",
                    ), row=row + 1, col=col + 1)
                    fig.update_xaxes(title_text="Base-pair position", row=row + 1, col=col + 1)
                    if col == 0:
                        fig.update_yaxes(title_text=unit, row=row + 1, col=col + 1)
            fig.update_layout(title_text=title, height=650)
            figures.append(fig)

        if savename is not None:
            plots = [
                pio.to_html(fig, full_html=False, include_plotlyjs=True if i == 0 else False)
                for i, fig in enumerate(figures)
            ]
            savepath.write_text(
                "<!DOCTYPE html><html><head><meta charset=\"utf-8\"></head><body>"
                + "\n".join(plots) + "</body></html>",
                encoding="utf-8",
            )
        for fig in figures:
            fig.show()
        
###########################################################################
#                       3D PLOTS 
###########################################################################        
    def plot3D(self, savename=None, show_background=True, show_phosphate=True):
        tools._plot3D(self.seq, self.ground_state, savename=savename, show_background=show_background,
                      show_phosphate=show_phosphate)

    def plot3D_traj(self, custom_snapshots = None, savename=None, show_background=False, opacity = 1, opacity2 = 0.03, show_phosphate=True):
        if custom_snapshots is not None:
            df_tmp = pd.concat([pd.DataFrame(self.ground_state), custom_snapshots], axis=1, ignore_index=True)
        else:
            df_tmp = pd.concat([pd.DataFrame(self.ground_state), self.mc_samples], axis=1, ignore_index=True)
        tools._plot3D_multiple(self.seq, df_tmp, savename=savename, show_background=show_background, 
                               opacity = opacity, opacity2 = opacity2, show_phosphate=show_phosphate)


###########################################################################
#                       MONTE CARLO
###########################################################################
    def plot_mc_samples_3D(self, mc_samples, ground_state, savename=None, show_axes=False):
        """Display MC centerlines and the ground state, optionally saving the plot.
        
        Parameters
        ----------
        mc_samples : array-like
            Monte Carlo samples array
        ground_state : array-like
            Ground state configuration
        savename : str, optional
            Filename to save the plot
        show_axes : bool, default True
            Whether to show the 3D axes
        """
        mc_samples = np.asarray(mc_samples)
        x, y, z = [], [], []
        for sample_idx in range(mc_samples.shape[1]):
            _, r_sample, _, _, _, _, _, _, _, _ = tools.frames(
                mc_samples[:, sample_idx]
            )
            coords = np.array([r_sample[k] for k in sorted(r_sample)])
            x.extend([*coords[:, 0], None])
            y.extend([*coords[:, 1], None])
            z.extend([*coords[:, 2], None])

        _, r_ground, _, _, _, _, _, _, _, _ = tools.frames(ground_state)
        ground_coords = np.array([r_ground[k] for k in sorted(r_ground)])
        fig = go.Figure()
        if mc_samples.shape[1]:
            fig.add_trace(go.Scatter3d(
                x=x, y=y, z=z, mode="lines", name="MC samples",
                line=dict(color="blue", width=1), opacity=0.15,
            ))
        fig.add_trace(go.Scatter3d(
            x=ground_coords[:, 0], y=ground_coords[:, 1], z=ground_coords[:, 2],
            mode="lines", name="Ground state", line=dict(color="red", width=7),
        ))
        
        # Configure scene with axes visibility
        scene_config = dict(aspectmode="data")
        if not show_axes:
            scene_config.update(dict(
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
                zaxis=dict(visible=False),
            ))
        else:
            scene_config.update(dict(
                xaxis_title="x", yaxis_title="y", zaxis_title="z"
            ))
        
        fig.update_layout(
            title=f"All {mc_samples.shape[1]} MC samples and ground state",
            scene=scene_config,
            plot_bgcolor="white",
            paper_bgcolor="white",
        )
        if savename is not None:
            suffix = Path(savename).suffix.lower()
            if not suffix or suffix == ".html":
                fig.write_html(_html_savepath(savename))
            else:
                fig.write_image(savename)
        fig.show()

    def MonteCarlo(self,NbrSamples,Drop_base=0, plot=False, savename=None):
        mu = np.zeros(self.dofs)
        cov = np.identity(self.dofs)        
        conf = np.random.multivariate_normal(mu,cov,NbrSamples).T
        try:
            LT = sci.sparse.csc_matrix(np.linalg.cholesky(self.stiff.todense()).T)
        except:
            LT = sci.sparse.csc_matrix(np.linalg.cholesky(self.stiff).T)
        solved = np.asarray(sci.sparse.linalg.spsolve(LT,conf)).reshape(self.dofs, NbrSamples)
        samples = np.add(solved, mb.repmat(self.ground_state,1,1).T)
        self.mc_samples = pd.DataFrame(
            samples,
            index=pd.RangeIndex(self.dofs, name="coordinate"),
            columns=pd.RangeIndex(NbrSamples, name="sample"),
        )

        if plot:
            self.plot_mc_samples_3D(self.mc_samples, self.ground_state, savename=savename)
        return self

    def select_mc_samples(self, cutoff = 0.05, n_samples=None):
        """Select MC samples separated by a normalized endpoint distance.

        Samples are considered in their existing order. A sample is kept when
        its last base-pair position is at least ``cutoff`` times the ground
        state's end-to-end distance from every previously selected endpoint.
        Set ``n_samples`` to stop after that many selections; if too few are
        found, the available samples are returned with a warning. The greedy
        result depends on sample order and is not necessarily the largest
        possible subset.

        Prints selection counts and criteria, and returns a copy of the
        selected columns without changing ``mc_samples``.
        """
        if self.mc_samples is None:
            raise ValueError("Run MonteCarlo before selecting samples.")
        if not np.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("cutoff must be a positive finite number.")
        if n_samples is not None and (
            isinstance(n_samples, (bool, np.bool_))
            or not isinstance(n_samples, (int, np.integer))
            or n_samples <= 0
        ):
            raise ValueError("n_samples must be a positive integer or None.")

        samples = np.asarray(self.mc_samples, dtype=float)
        if samples.ndim != 2 or samples.shape[0] != self.dofs:
            raise ValueError("mc_samples must have shape (dofs, number of samples).")
        if not np.isfinite(samples).all():
            raise ValueError("mc_samples must contain only finite coordinates.")

        _, r_gs, _, _, _, _, _, _, _, _ = tools.frames(self.ground_state)
        length = np.linalg.norm(r_gs[self.nbp - 1] - r_gs[0])
        if not np.isfinite(length) or length <= 0:
            raise ValueError("Ground-state end-to-end distance must be finite and positive.")

        selected = []
        endpoints = []
        examined = 0
        for sample_idx in range(samples.shape[1]):
            examined += 1
            _, r_sample, _, _, _, _, _, _, _, _ = tools.frames(samples[:, sample_idx])
            endpoint = np.asarray(r_sample[self.nbp - 1], dtype=float)
            if not np.isfinite(endpoint).all():
                raise ValueError(f"Sample {sample_idx} has a non-finite endpoint.")
            if endpoints and np.any(np.linalg.norm(np.asarray(endpoints) - endpoint, axis=1) / length < cutoff):
                continue
            selected.append(sample_idx)
            endpoints.append(endpoint)
            if n_samples is not None and len(selected) == n_samples:
                break

        print(
            f"MC samples: {samples.shape[1]} available, {examined} examined, "
            f"{len(selected)} selected, {examined - len(selected)} rejected, "
            f"{samples.shape[1] - examined} not examined."
        )
        print(
            f"Criterion: endpoint distance / ground-state end-to-end distance >= {cutoff:g}; "
            f"ground-state distance = {length:g}, minimum endpoint distance = {cutoff * length:g} "
            "(coordinate units)."
        )
        if n_samples is not None:
            print(f"Requested number of samples: {n_samples}.")

        if n_samples is not None and len(selected) < n_samples:
            warnings.warn(
                f"Selected {len(selected)} of {n_samples} requested samples at cutoff {cutoff}; "
                "the greedy selection depends on sample order.",
                UserWarning,
                stacklevel=2,
            )
        if isinstance(self.mc_samples, pd.DataFrame):
            return self.mc_samples.iloc[:, selected].copy()
        return samples[:, selected].copy()

    def ttc_plot(self,NbrSamples,Drop_base=0, plot=False):
        self.MonteCarlo(NbrSamples,Drop_base=Drop_base, plot=plot)
        s = self.mc_samples
        ttc = np.zeros(self.nbp-1-2*Drop_base)
        mu0 = self.ground_state[Drop_base*24:(self.nbp-Drop_base)*24-18]

        R0 = np.identity(3)
        s = s.iloc[Drop_base*24:(self.nbp-Drop_base)*24-18]
        for k in range(NbrSamples):              
            ttc += tools.TanTan(s.iloc[:, k].to_numpy(),R0)

        tt0 = tools.TanTan(mu0,R0)
        ttc = np.divide(ttc,NbrSamples)
        
        plt.plot(np.log(ttc),label='ttc',color='g')
        plt.plot(np.log(tt0),label='tt0',color='b')
        plt.plot(np.log(ttc)-np.log(tt0),label='ttc-tt0',color='r')
        plt.legend()    
        plt.show()
        plt.close()
        return s,ttc,tt0

###########################################################################
#                       Groove Widths computation  
###########################################################################     
    def GrooveWidths(self, custom_sample = None, pos=None, plot=False, array = False):
        if custom_sample is None:
            custom_sample = self.ground_state
        minG, maxG = tools.GrooveWidths_CS(custom_sample, pos=pos, plot=plot, array=array)
        return minG, maxG

###########################################################################
#                       MAKE PDB  
###########################################################################     

    def makePDB(self, savename='../output_pdb/ground_state_output.pdb', sugar_models=None):
        if sugar_models is None:
            sugar_models = load_sugar_models()
            print("Sugar model loaded but for optimal performance, " \
            "consider providing pre-loaded sugar models.")
            print("Using the following commands to load sugar models:")
            print("from cgNA_plus.modules.cgnaplus_sugar import load_sugar_models")
            print("sugar_models = load_sugar_models()")
        dd = _prepare_for_pdb(ground_state=self.ground_state, wseq=self.wseq, cseq=self.cseq, nbp=self.nbp, NA=self.NA, sugar_models=sugar_models)
        save_pdb_df(dd, savename)
        return dd

    def make_traj(self, NbrSamples=100, custom_samples = None, include_ground_state=True, savename='../output_pdb/trajectory.pdb', sugar_models=None):
        """Create a trajectory PDB file from Monte Carlo samples separated by MODEL/ENDMDL records.
        
        Parameters
        ----------
        mc_samples : pd.DataFrame or np.ndarray, optional
            Monte Carlo samples with shape (dofs, NbrSamples). If None, uses self.mc_samples.
        include_ground_state : bool, default True
            If True, include ground state as the first frame in trajectory.
        savename : str, default 'trajectory.pdb'
            Output PDB filename. Will be saved to ../output_pdb/ directory.
        
        Returns
        -------
        None
            Saves trajectory PDB file with all frames separated by MODEL/ENDMDL records.
        """
        if sugar_models is None:
            sugar_models = load_sugar_models()
            print("Sugar model loaded but for optimal performance, " \
            "consider providing pre-loaded sugar models.")
            print("Using the following commands to load sugar models:")
            print("from cgNA_plus.modules.cgnaplus_sugar import load_sugar_models")
            print("sugar_models = load_sugar_models()")

        if self.mc_samples is None:
            self.MonteCarlo(NbrSamples=NbrSamples)
            print("No Monte Carlo run was performed. Running Monte Carlo now using default or user provided parameters." \
            "NbrSamples = " + str(NbrSamples))

        if custom_samples is not None:
            mc_samples = np.asarray(custom_samples)
        else: 
            mc_samples = np.asarray(self.mc_samples)
        
        pdb_lines = []
        pdb_lines.append("HEADER    TRAJECTORY FROM MONTE CARLO SAMPLES")
        pdb_lines.append("REMARK    Generated by cgDNA+ make_traj()")
        
        frame_num = 1
        # Add ground state if requested
        if include_ground_state:
            print("First frame: ground state ... ")
            dd = _prepare_for_pdb(ground_state=self.ground_state, wseq=self.wseq, cseq=self.cseq, nbp=self.nbp, NA=self.NA, sugar_models=sugar_models)            
            pdb_lines.append(f"MODEL        {frame_num}")
            lines = [format_pdb_line(row) for _, row in dd.iterrows()]
            pdb_lines.extend(lines)
            pdb_lines.append("ENDMDL")
            frame_num += 1
        
        # Add all MC samples
        num_samples = mc_samples.shape[1]
        for sample_idx in range(num_samples):
            dd = _prepare_for_pdb(ground_state=mc_samples[:, sample_idx], wseq=self.wseq, cseq=self.cseq, nbp=self.nbp, NA=self.NA, sugar_models=sugar_models)            
            pdb_lines.append(f"MODEL        {frame_num}")
            lines = [format_pdb_line(row) for _, row in dd.iterrows()]
            pdb_lines.extend(lines)
            pdb_lines.append("ENDMDL")
            frame_num += 1
        
        pdb_lines.append("END")
        
        # Write to file
        output_path = Path(savename)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text('\n'.join(pdb_lines) + '\n')
        print(f"Trajectory PDB saved to {output_path} with {frame_num - 1} frames")





###########################################################################
#                       ADDOTHERSHAPES  
###########################################################################        
    def addOtherShapes(self,s):
        
        if not self.shapes:
            self.shapes[0] = s
        else:
            n = len(self.shapes)
            self.shapes[n+1] = s

##########################################################################
#                      ENERGY  
########################################################################### 
    def Energy(self):
        E = {}
        n = len(self.shapes)
        for i in range(n):
            diff = np.subtract(self.shapes,self.ground_state)
            E[i] = 0.5*np.matmul(diff,np.matmul(self.stiff,diff)) 
        return E
