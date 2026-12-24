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

