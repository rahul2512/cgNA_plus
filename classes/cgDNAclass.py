import sys
#sys.path.append('./modules')
#import cgDNAUtils as tools
#from dsDNAclass import dsDNA

from ..modules import cgDNAUtils as tools
from .dsDNAclass import dsDNA, _html_savepath

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from plotly.colors import qualitative
from plotly.subplots import make_subplots
import scipy as sci
import time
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
        if ps == 'ps2_cur':
            self.paramset = 'cgDNA+_Curves_BSTJ_10mus_FS.mat'
        if ps == 'ps2_cgf':
            self.paramset = 'Prmset_cgDNA+_CGF_10mus_int_12mus_ends.mat'
        if ps == 'ps_rna':
            self.paramset = 'Prmset_cgRNA+_OL3_CGF_10mus_int_12mus_ends.mat'
        if ps == 'ps_hyb':
            self.paramset = 'cgHYB+_CGF_OL3_BSC1_10mus_FS_GC_ends.mat'
        if ps == 'ps_mdna':
            self.paramset = 'Dimethylated-hemi.mat'
        if ps == 'ps_hdna':
            self.paramset = 'Dihmethylated-hemi.mat'
        if ps == 'dna_mle':
            self.paramset = 'cgDNA+_MLE_ends12mus_ends_CGF_BSC1.mat'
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
    def plot3D(self, savename=None):
        if self.Struct3D.empty :
            self.frames()
        self.Struct3D.plot3D(savename=savename)

###########################################################################
#                       MONTE CARLO
###########################################################################
    def plot_mc_samples_3D(self, mc_samples, ground_state, savename=None):
        """Display MC centerlines and the ground state, optionally saving the plot."""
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
                line=dict(color="blue", width=2), opacity=0.25,
            ))
        fig.add_trace(go.Scatter3d(
            x=ground_coords[:, 0], y=ground_coords[:, 1], z=ground_coords[:, 2],
            mode="lines", name="Ground state", line=dict(color="red", width=7),
        ))
        fig.update_layout(
            title=f"All {mc_samples.shape[1]} MC samples and ground state",
            scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="data"),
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
        self.mc_samples = np.add(sci.sparse.linalg.spsolve(LT,conf), mb.repmat(self.ground_state,1,1).T)

        if plot:
            self.plot_mc_samples_3D(self.mc_samples, self.ground_state, savename=savename)
        return self
    
    def ttc_plot(self,NbrSamples,Drop_base=0):
        self.MonteCarlo(NbrSamples,Drop_base=Drop_base)
        s = self.mc_samples
        ttc = np.zeros(self.nbp-1-2*Drop_base)
        mu0 = self.ground_state[Drop_base*24:(self.nbp-Drop_base)*24-18]

        R0 = np.identity(3)
        s = s[Drop_base*24:(self.nbp-Drop_base)*24-18]
        for k in range(NbrSamples):              
            ttc += tools.TanTan(s[:,k],R0)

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
#                       MAKE PDB  
###########################################################################                
    def makePDB(self):
        self.test = 4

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
