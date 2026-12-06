"""Test make_traj function for creating trajectory PDB files."""

import sys
import tempfile
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from cgNA_plus.classes.cgDNAclass import cgDNA
import numpy as np


def test_make_traj_with_ground_state():
    """Test make_traj creates trajectory file with ground state included."""
    seq = 'CGCGCG'
    dna = cgDNA(seq)
    dna.MonteCarlo(NbrSamples=2, plot=False)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        old_cwd = Path.cwd()
        try:
            # Create a working directory where ../output_pdb will be accessible
            work_dir = Path(tmpdir) / "work"
            work_dir.mkdir(exist_ok=True)
            os.chdir(work_dir)
            
            dna.make_traj(savename='traj_with_gs.pdb')
            
            # Look for file at ../output_pdb/
            traj_file = Path(tmpdir) / "output_pdb" / 'traj_with_gs.pdb'
            assert traj_file.exists(), f"Trajectory file not created at {traj_file}"
            
            content = traj_file.read_text()
            assert 'MODEL' in content, "No MODEL records found"
            assert 'ENDMDL' in content, "No ENDMDL records found"
            assert content.count('MODEL') >= 3, f"Expected >=3 MODELs (ground + 2 samples), got {content.count('MODEL')}"
            
            print("✓ test_make_traj_with_ground_state passed")
        finally:
            os.chdir(old_cwd)


def test_make_traj_without_ground_state():
    """Test make_traj creates trajectory file without ground state."""
    seq = 'CGCGCG'
    dna = cgDNA(seq)
    dna.MonteCarlo(NbrSamples=2, plot=False)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        old_cwd = Path.cwd()
        try:
            work_dir = Path(tmpdir) / "work"
            work_dir.mkdir(exist_ok=True)
            os.chdir(work_dir)
            
            dna.make_traj(include_ground_state=False, savename='traj_no_gs.pdb')
            
            traj_file = Path(tmpdir) / "output_pdb" / 'traj_no_gs.pdb'
            assert traj_file.exists(), "Trajectory file not created"
            
            content = traj_file.read_text()
            assert content.count('MODEL') == 2, f"Expected 2 MODELs (samples only), got {content.count('MODEL')}"
            
            print("✓ test_make_traj_without_ground_state passed")
        finally:
            os.chdir(old_cwd)


def test_make_traj_with_numpy_array():
    """Test make_traj accepts numpy array as mc_samples."""
    seq = 'CGCGCG'
    dna = cgDNA(seq)
    dna.MonteCarlo(NbrSamples=2, plot=False)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        old_cwd = Path.cwd()
        try:
            work_dir = Path(tmpdir) / "work"
            work_dir.mkdir(exist_ok=True)
            os.chdir(work_dir)
            
            # Pass mc_samples as numpy array
            numpy_samples = dna.mc_samples.to_numpy()
            dna.make_traj(mc_samples=numpy_samples, savename='traj_numpy.pdb')
            
            traj_file = Path(tmpdir) / "output_pdb" / 'traj_numpy.pdb'
            assert traj_file.exists(), "Trajectory file not created"
            
            content = traj_file.read_text()
            assert content.count('MODEL') >= 3, "FILE should have multiple frames"
            
            print("✓ test_make_traj_with_numpy_array passed")
        finally:
            os.chdir(old_cwd)


def test_make_traj_no_samples_raises():
    """Test make_traj raises error when no mc_samples available."""
    seq = 'CGCGCG'
    dna = cgDNA(seq)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        old_cwd = Path.cwd()
        try:
            work_dir = Path(tmpdir) / "work"
            work_dir.mkdir(exist_ok=True)
            os.chdir(work_dir)
            
            try:
                dna.make_traj()
                assert False, "Should have raised ValueError"
            except ValueError as e:
                assert "No MC samples" in str(e)
                print("✓ test_make_traj_no_samples_raises passed")
        finally:
            os.chdir(old_cwd)


def test_make_traj_pdb_format():
    """Test that generated PDB file has correct format."""
    seq = 'CGCG'
    dna = cgDNA(seq)
    dna.MonteCarlo(NbrSamples=1, plot=False)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        old_cwd = Path.cwd()
        try:
            work_dir = Path(tmpdir) / "work"
            work_dir.mkdir(exist_ok=True)
            os.chdir(work_dir)
            
            dna.make_traj(savename='traj_format.pdb')
            
            traj_file = Path(tmpdir) / "output_pdb" / 'traj_format.pdb'
            content = traj_file.read_text()
            lines = content.strip().split('\n')
            
            # Check header
            assert lines[0].startswith('HEADER'), "First line should be HEADER"
            assert 'REMARK' in lines[1], "Second line should contain REMARK"
            
            # Check format: should have MODEL, ATOM, ENDMDL, END
            assert any('MODEL' in line for line in lines), "Should have MODEL records"
            assert any('ATOM' in line for line in lines), "Should have ATOM records"
            assert any('ENDMDL' in line for line in lines), "Should have ENDMDL records"
            assert lines[-1] == 'END', "Last line should be END"
            
            print("✓ test_make_traj_pdb_format passed")
        finally:
            os.chdir(old_cwd)


if __name__ == '__main__':
    test_make_traj_with_ground_state()
    test_make_traj_without_ground_state()
    test_make_traj_with_numpy_array()
    test_make_traj_no_samples_raises()
    test_make_traj_pdb_format()
    print("\n✓ All make_traj tests passed!")
