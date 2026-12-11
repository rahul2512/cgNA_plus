import sys
from pathlib import Path
#sys.path.append('./modules')
#import cgDNAUtils as tools
from ..modules import cgDNAUtils as tools
import numpy as np 
import plotly.graph_objects as go


def _html_savepath(savename):
    savepath = Path(savename)
    if not savepath.suffix:
        return savepath.with_suffix(".html")
    if savepath.suffix.lower() != ".html":
        raise ValueError("savename must have an .html extension.")
    return savepath


class dsDNA:
    
    def __init__(self):
        self.empty = True
        self.R,self.r = {},{}
        self.Rw,self.rw = {},{}
        self.Rc,self.rc = {},{}
        self.Rpw,self.rpw = {},{}
        self.Rpc,self.rpc = {},{}
        self.seq = {}
        self.shape={}
        self.nbp = {}
        
    def ConstructFromShape(self,s,sequence):
        self.empty = False
        self.seq = sequence
        self.shape = s 
        self.nbp = int(len(sequence))
        (R, r, Rc, rc, Rw, rw, Rpw , rpw , Rpc, rpc)=tools.frames(s)
        
        for i in range(len(sequence)):
            self.R[i],self.r[i] = R[i],r[i]
            self.Rw[i],self.rw[i] = Rw[i],rw[i]
            self.Rc[i],self.rc[i] = Rc[i],rc[i]
            self.Rpw[i],self.rpw[i] = Rpw[i],rpw[i]
            self.Rpc[i],self.rpc[i] = Rpc[i],rpc[i]
 
    def ConstructFromFrames(self,fraFile,pfraFile):
        return 0 



    def getBaseConfig(self,bp_nbr,CompStrand):

        if CompStrand:		
            dsign = -1
            R,r = self.Rc[bp_nbr],self.rc[bp_nbr]
            base = tools.comp(self.seq[bp_nbr])
        else:
            dsign = 1
            R,r = self.Rw[bp_nbr],self.rw[bp_nbr]
            base = self.seq[bp_nbr]            

        if base == 'A':
            color = "r"
            dy = dsign*6
        elif base == 'T':
            color = "b"
            dy = dsign*4.2
        elif base == 'C':
            color = "y"
            dy = dsign*4.2
        elif base == 'G':
            dy = dsign*6
            color = "g"
            
        dz, dx, Y = 0.36, 4.20, -1.2*dsign     


        verteces_RB =[ [-0.5*dx, -0.5*Y      , -0.5*dz],
                       [ 0.5*dx, -0.5*Y      , -0.5*dz],
                       [ 0.5*dx,  dy - 0.5*Y , -0.5*dz],
                       [-0.5*dx,  dy - 0.5*Y , -0.5*dz],
                       [-0.5*dx, -0.5*Y      ,  0.5*dz],
                       [ 0.5*dx, -0.5*Y      ,  0.5*dz],
                       [ 0.5*dx,  dy - 0.5*Y ,  0.5*dz],
                       [-0.5*dx,  dy - 0.5*Y ,  0.5*dz]]
     
        RB_conf = np.add(np.transpose(np.matmul(R, np.transpose(verteces_RB))), np.tile(np.transpose(r), [8, 1]))

        return color, RB_conf


    def getRigidBodies(self):   
        
        color, colorC, RB, RBC = {}, {}, {}, {} 

        for i in range(self.nbp):
            color[i], RB[i] = self.getBaseConfig(i, False) 
            colorC[i], RBC[i] = self.getBaseConfig(i, True)
        return RBC, colorC, RB, color

    def plot3D(self, savename=None, show_background=True):
        """Display an interactive Plotly figure and optionally save it as HTML."""
        if self.empty:
            raise ValueError("Cannot plot an empty dsDNA object.")
        if savename is not None:
            savepath = _html_savepath(savename)

        RBC, colorC, RB, color = self.getRigidBodies()
        colors = {"r": "red", "b": "blue", "y": "yellow", "g": "green"}
        triangles = np.array([
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
        ])
        groups = {}
        for i in range(self.nbp):
            for strand, base, vertices, base_color in (
                ("Watson", self.seq[i], RB[i], color[i]),
                ("Crick", tools.comp(self.seq[i]), RBC[i], colorC[i]),
            ):
                key = (base, base_color)
                if key not in groups:
                    groups[key] = {"vertices": [], "triangles": [], "hover": []}
                group = groups[key]
                offset = len(group["vertices"])
                group["vertices"].extend(vertices)
                group["triangles"].extend(triangles + offset)
                group["hover"].extend([f"{strand} strand<br>Base {base}<br>Base pair {i + 1}"] * 8)

        fig = go.Figure()
        for (base, base_color), group in groups.items():
            vertices = np.asarray(group["vertices"])
            faces = np.asarray(group["triangles"])
            fig.add_trace(go.Mesh3d(
                x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
                i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                color=colors[base_color], opacity=0.8,
                name=base, showlegend=True,
                text=group["hover"], hovertemplate="%{text}<extra></extra>",
            ))
        fig.update_layout(
            scene=dict(
                xaxis_title="x (angstrom)", yaxis_title="y (angstrom)",
                zaxis_title="z (angstrom)", aspectmode="data",
                xaxis=dict(showbackground=show_background, visible=show_background),
                yaxis=dict(showbackground=show_background, visible=show_background),
                zaxis=dict(showbackground=show_background, visible=show_background),
            ),
            legend_title_text="Base",
            margin=dict(l=0, r=0, b=0, t=30),
        )
        if not show_background:
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                scene_bgcolor="rgba(0,0,0,0)",
            )
        if savename is not None:
            fig.write_html(savepath)
        fig.show()
