import nglview as nv
import MDAnalysis as mda

def view_pdb(path):
	view = nv.show_structure_file(path)
	view.clear_representations()
	view.add_representation("ball+stick")
	view.center()
	return view

def view_traj(path, frame=1):
	trajectory = mda.Universe(path)
	view = nv.show_mdanalysis(trajectory)
	view.clear_representations()
	view.add_representation("ball+stick")
	view.center()
	view.frame = frame
	display(view)

