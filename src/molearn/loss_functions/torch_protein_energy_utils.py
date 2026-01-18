# Copyright (c) 2021 Venkata K. Ramaswamy, Samuel C. Musson, Chris G. Willcocks, Matteo T. Degiacomi
#
# Molearn is free software ;
# you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation ;
# either version 2 of the License, or (at your option) any later version.
# molearn is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY ;
# without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with molearn ;
# if not, write to the Free Software Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307 USA.

"""
AMBER Force Field Parameter Utilities for PyTorch-based Protein Energy Calculations

This module provides utilities for parsing AMBER force field parameter files and setting up
energy calculation components for protein structures. It enables physics-based energy
evaluation using PyTorch tensors for differentiable molecular dynamics simulations.

Overview
--------
The AMBER (Assisted Model Building with Energy Refinement) force field is widely used in
molecular dynamics simulations. This module parses AMBER parameter files (specifically
amino12.lib, parm10.dat, and frcmod.ff14SB) to extract:

- Atom types, masses, and charges
- Bond parameters (equilibrium lengths and force constants)
- Angle parameters (equilibrium angles and force constants)
- Torsion/dihedral parameters (barrier heights, phases, periodicities)
- Van der Waals parameters (radii and well depths)
- Electrostatic parameters (partial charges)

The parsed parameters are then used to construct convolution masks and index arrays that
enable efficient vectorized energy calculations on batches of protein conformations.

Key Functions
-------------
get_amber_parameters : Load and parse AMBER force field parameter files
    Returns all force field parameters needed for energy calculations.

get_convolutions : Setup convolution-based energy calculation components
    Creates masks, indices, and parameter arrays for bond, angle, and torsion energy
    terms using a convolution-based approach. Suitable for fixed-topology proteins.

get_conv_pad_res : Setup gather-based energy calculation components
    Creates index arrays and parameter tensors for energy calculations using PyTorch
    gather operations. Supports padded residue representations for batched calculations.

read_lib_file : Parse AMBER .lib files
    Extracts residue definitions, atom names, charges, and connectivity from AMBER
    library files.

amber_card_type_* : Parse specific AMBER parameter file sections
    A family of functions that parse different "card types" (sections) from AMBER
    parameter files (.dat and .frcmod files).

AMBER Parameter File Format
----------------------------
AMBER parameter files use a fixed-format structure with different "card types" (sections):
- Card Type 1: Title
- Card Type 2: Atom masses and polarizabilities
- Card Type 3: Hydrophilic atoms
- Card Type 4: Bond parameters
- Card Type 5: Angle parameters
- Card Type 6: Torsion/dihedral parameters
- Card Type 7: Improper dihedral parameters
- Card Type 8: H-bond 10-12 potential parameters
- Card Type 9: Equivalencing for non-bonded parameters
- Card Type 10: Van der Waals parameters

Usage Example
-------------
    import torch
    from molearn.loss_functions.torch_protein_energy_utils import get_amber_parameters, get_convolutions

    # Load AMBER parameters
    amber_params = get_amber_parameters()

    # Setup energy calculation components for a protein structure
    # dataset shape: [3, N] where N is number of atoms
    # pdb_atom_names shape: [N, 3] containing [atom_name, residue_name, residue_id]
    energy_components = get_convolutions(
        dataset=coords,
        pdb_atom_names=atom_info,
        v=5,  # Use connectivity from AMBER parameters
        NB='matrix'  # Include non-bonded interactions
    )

    bond_masks, bond_equil, bond_force, bond_weights, \
    angle_masks, angle_equil, angle_force, angle_weights, \
    torsion_masks, torsion_para, torsion_weights, \
    vdw_R, vdw_e, vdw_14R, vdw_14e, q1q2, q1q2_14 = energy_components

Notes
-----
- This module assumes AMBER ff14SB force field parameter files are available in the
  molearn/parameters directory
- Angle parameters are returned in radians by default
- CMAP corrections are not currently supported
- Terminal residues and non-standard protonation states (HIS variants) are handled
  through name mapping

See Also
--------
molearn.loss_functions.torch_protein_energy : Energy calculation using these parameters
molearn.loss_functions.openmm_thread : OpenMM-based energy calculations
"""

import numpy as np
import torch
from copy import deepcopy
import os
import pkg_resources


def read_lib_file(file_name, amber_atoms, atom_charge, connectivity):
    """
    Parse an AMBER library (.lib) file to extract residue definitions and atom properties.

    AMBER library files contain residue templates that define the atoms within each residue,
    their AMBER atom types, partial charges, and connectivity (bonds). This function reads
    such a file and populates dictionaries with this information for use in force field
    calculations.

    Parameters
    ----------
    file_name : str
        Name of the .lib file to read (e.g., 'amino12.lib'). The file is expected to be
        located in the molearn/parameters directory.
    amber_atoms : dict
        Dictionary to populate with PDB-to-AMBER atom name mappings.
        Structure: {residue_name: {pdb_atom_name: amber_atom_name}}
        Modified in-place.
    atom_charge : dict
        Dictionary to populate with partial charges for each atom.
        Structure: {residue_name: {amber_atom_name: charge}}
        Modified in-place.
    connectivity : dict
        Dictionary to populate with atom connectivity (bonding) information.
        Structure: {residue_name: {pdb_atom_name: [bonded_atom_names]}}
        Modified in-place.

    Raises
    ------
    Exception
        If the file cannot be found or if the file format is unexpected.

    Notes
    -----
    The function parses the AMBER .lib file format which contains several sections:
    - An index array section ('!!index array str') listing all residue names
    - Unit.atoms sections for each residue listing atom properties
    - Unit.connectivity sections listing bonds between atoms

    The file format uses fixed-width fields and quoted strings. This function expects
    the standard AMBER .lib format as used in AMBER force fields (e.g., ff14SB).

    Examples
    --------
    >>> amber_atoms = {}
    >>> atom_charge = {}
    >>> connectivity = {}
    >>> read_lib_file('amino12.lib', amber_atoms, atom_charge, connectivity)
    >>> # Access charge of CA atom in ALA residue
    >>> charge = atom_charge['ALA']['CA']
    >>> # Access connectivity of N atom in ALA residue
    >>> bonds = connectivity['ALA']['N']
    """
    try:
        f_location = pkg_resources.resource_filename('molearn', 'parameters')
        f_in = open(f'{f_location}/{file_name}')
        print(f'File {file_name} opened')
    except Exception:
        raise Exception(f'ERROR: file {file_name} not found!')

    lines = f_in.readlines()
    depth = 0
    indexs = {}
    for tline in lines:
        if tline.split() == ['!!index', 'array', 'str']:
            depth+=1
            for line in lines[depth:]:
                if line[0] != ' ':
                    break
                contents = line.split()
                if len(contents)!=1 and len(contents[0])!=5:
                    break
                res=contents[0]
                if res[0]=='"' and res[-1] =='"':
                    amber_atoms[res[1:-1]] = {}
                    atom_charge[res[1:-1]] = {}
                    indexs[res[1:-1]] = {}
                    connectivity[res[1:-1]] = {}
                else:
                    raise Exception(('I was expecting something of the form'
                                       +'"XXX" but got %s instead' % res))
                depth += 1
            break
        depth += 1
        
    for i, tline in enumerate(lines):
        entry, res, unit_atoms, unit_connectivity = tline[0:7], tline[7:10], tline[10:22], tline[10:29]
        if entry=='!entry.' and unit_atoms=='.unit.atoms ':
            depth=i+1
            for line in lines[depth:]:
                if line[ 0]!=' ':
                    break
                contents = line.split()
                if len(contents)<3 and len(contents[0])>4 and len(contents[1])>4:
                    break
                pdb_name, amber_name,_,_,_,index,element_number,charge = contents
                if (pdb_name[0] == '"' and pdb_name[-1] == '"'
                    and amber_name[0] == '"' and amber_name[-1] == '"'):
                    amber_atoms[res][contents[0][1:-1]] = contents[1][1:-1]
                    atom_charge[res][amber_name[1:-1]] = float(charge)
                    # indexs[res][amber_name[1:-1]] = int(index)
                    indexs[res][int(index)] = pdb_name[1:-1]
                    connectivity[res][pdb_name[1:-1]] = []
                else:
                    raise Exception(('I was expecting something of the form'
                                       +'"XXX" but got %s instead' % res))
        elif entry == '!entry.' and unit_connectivity == '.unit.connectivity ':
            depth = i+1
            for line in lines[depth:]:
                if line[0] != ' ':
                    break
                contents = line.split()
                if len(contents) != 3:
                    break
                a1, a2, flag = contents
                connectivity[res][indexs[res][int(a1)]].append(indexs[res][int(a2)])
                connectivity[res][indexs[res][int(a2)]].append(indexs[res][int(a1)])


def get_amber_parameters(order=False, radians=True):
    """
    Load and parse AMBER force field parameter files for protein energy calculations.

    This function reads three AMBER parameter files (amino12.lib, parm10.dat, and
    frcmod.ff14SB) and extracts all force field parameters needed for molecular mechanics
    energy calculations. The parameters include atom properties, bonded interaction terms,
    and non-bonded interaction parameters.

    Parameters
    ----------
    order : bool, optional
        If True, atom type tuples are sorted alphabetically to ensure consistent ordering.
        Default is False. Note: This parameter is currently deprecated and should remain False.
    radians : bool, optional
        If True, angle equilibrium values and torsion phase values are converted from
        degrees to radians. Default is True.

    Returns
    -------
    amber_atoms : dict
        Mapping from PDB atom names to AMBER atom types for each residue.
        Structure: {residue_name: {pdb_atom_name: amber_atom_type}}
    atom_mass : dict
        Atomic masses for each AMBER atom type.
        Structure: {amber_atom_type: mass_in_amu}
    atom_polarizability : dict
        Atomic polarizabilities for each AMBER atom type.
        Structure: {amber_atom_type: polarizability}
    bond_force : dict
        Bond force constants in kcal/(mol*Angstrom^2).
        Structure: {(atom_type1, atom_type2): force_constant}
    bond_equil : dict
        Bond equilibrium lengths in Angstroms.
        Structure: {(atom_type1, atom_type2): equilibrium_length}
    angle_force : dict
        Angle force constants in kcal/(mol*radian^2).
        Structure: {(atom_type1, atom_type2, atom_type3): force_constant}
    angle_equil : dict
        Angle equilibrium values in radians (if radians=True) or degrees (if radians=False).
        Structure: {(atom_type1, atom_type2, atom_type3): equilibrium_angle}
    torsion_factor : dict
        Torsion divider factors (typically 1, 2, 3, 4, or 6 for symmetry).
        Structure: {(at1, at2, at3, at4): [factor1, factor2, ...]}
    torsion_barrier : dict
        Torsion barrier heights in kcal/mol.
        Structure: {(at1, at2, at3, at4): [barrier1, barrier2, ...]}
    torsion_phase : dict
        Torsion phase angles in radians (if radians=True) or degrees (if radians=False).
        Structure: {(at1, at2, at3, at4): [phase1, phase2, ...]}
    torsion_period : dict
        Torsion periodicities (multiplicity).
        Structure: {(at1, at2, at3, at4): [period1, period2, ...]}
        Note: Negative values indicate this is not the last term for this torsion.
    improper_factor : dict
        Improper dihedral divider factors (usually empty in modern AMBER force fields).
        Structure: {(at1, at2, at3, at4): factor}
    improper_barrier : dict
        Improper dihedral barrier heights in kcal/mol.
        Structure: {(at1, at2, at3, at4): barrier}
    improper_phase : dict
        Improper dihedral phase angles in radians (if radians=True) or degrees.
        Structure: {(at1, at2, at3, at4): phase}
    improper_period : dict
        Improper dihedral periodicities.
        Structure: {(at1, at2, at3, at4): period}
    other_parameters : dict
        Additional parameters including:
        - 'vdw_potential_well_depth': {atom_type: [radius, well_depth]}
        - 'H_bond_10_12_parameters': {(atom_type1, atom_type2): [A, B]}
        - 'equivalences': {atom_type: [equivalent_types]}
        - 'charge': {residue: {atom_name: partial_charge}}
        - 'connectivity': {residue: {atom_name: [bonded_atoms]}}

    Notes
    -----
    The function reads parameters from three files in sequence:
    1. amino12.lib - Residue definitions, atom names, charges, and connectivity
    2. parm10.dat - Base AMBER parameter set
    3. frcmod.ff14SB - Modified parameters for ff14SB force field

    Later files override parameters from earlier files, allowing force field modifications
    to be applied on top of base parameters.

    The AMBER potential energy function includes:
    - Bonds: E = k_b * (r - r_eq)^2
    - Angles: E = k_a * (theta - theta_eq)^2
    - Torsions: E = sum_i (V_i / factor_i) * (1 + cos(n_i * phi - phase_i))
    - Van der Waals: E = epsilon * ((R/r)^12 - 2*(R/r)^6)
    - Electrostatics: E = 332.05 * q1 * q2 / (epsilon * r)

    Torsion parameters can have multiple terms (Fourier series) for the same atom quartet.
    When torsion_period has a negative value, it indicates more terms follow for that torsion.

    Raises
    ------
    Exception
        If required parameter files cannot be found in the molearn/parameters directory.

    Examples
    --------
    >>> params = get_amber_parameters(radians=True)
    >>> amber_atoms, atom_mass, atom_polarizability, bond_force, bond_equil, \
    ...     angle_force, angle_equil, torsion_factor, torsion_barrier, \
    ...     torsion_phase, torsion_period, improper_factor, improper_barrier, \
    ...     improper_phase, improper_period, other_parameters = params
    >>> # Get bond parameters for C-N bond
    >>> k_bond = bond_force[('C', 'N')]
    >>> r_eq = bond_equil[('C', 'N')]
    >>> # Get partial charge of CA atom in ALA residue
    >>> charge = other_parameters['charge']['ALA']['CA']

    See Also
    --------
    read_lib_file : Parse AMBER .lib files
    amber_card_type_* : Functions that parse individual sections of parameter files
    """

    file_names =('amino12.lib',
                 'parm10.dat',
                 'frcmod.ff14SB')

    # amber19 is dangerous because they've replaced parameters with cmap
    # pdb atom names to amber atom names using amino19.lib
    amber_atoms          = {}  # knowledge[res][pdb_atom] = amber_atom
    atom_mass            = {}
    atom_polarizability  = {}
    bond_force           = {}
    bond_equil           = {}
    angle_force          = {}
    angle_equil          = {}
    torsion_factor       = {}
    torsion_barrier      = {}
    torsion_phase        = {}
    torsion_period       = {}
    improper_factor      = {}
    improper_barrier     = {}
    improper_phase       = {}
    improper_period      = {}

    other_parameters     = {}
    other_parameters['vdw_potential_well_depth']={}
    other_parameters['H_bond_10_12_parameters']={}
    other_parameters['equivalences']={}
    other_parameters['charge']={}
    other_parameters['connectivity']={}
    read_lib_file(file_names[0],amber_atoms,other_parameters['charge'], other_parameters['connectivity'])

    try:
        f_location = pkg_resources.resource_filename('molearn', 'parameters')
        f_in = open(f'{f_location}/{file_names[1]}')
        print('File %s opened' % file_names[1])
    except Exception:
        raise Exception('ERROR: file %s not found!' % file_names[1])

    # section 1 title
    line = f_in.readline()
    print(line)

    amber_card_type_2(f_in, atom_mass, atom_polarizability)
    amber_card_type_3(f_in)
    amber_card_type_4(f_in, bond_force, bond_equil)
    amber_card_type_5(f_in, angle_force, angle_equil)
    amber_card_type_6(f_in, torsion_factor, torsion_barrier, torsion_phase, torsion_period)
    amber_card_type_7(f_in, improper_factor,
                      improper_barrier, improper_phase, improper_period)
    amber_card_type_8(f_in, other_parameters)
    amber_card_type_9(f_in, other_parameters)
    for line in f_in:
        if len(line.split()) > 1:
            if line.split()[1] == 'RE':
                amber_card_type_10B(f_in, other_parameters)
        elif line[0:3] == 'END':
            print('parameters loaded')
    f_in.close()

    # pen frcmod file, should be identifcal format but missing any or all cards
    try:
        f_location = pkg_resources.resource_filename('molearn', 'parameters')
        f_in = open(f'{f_location}/{file_names[2]}')
        print('File %s opened' % file_names[2])
    except Exception:
        raise Exception('ERROR: file %s not found!' % file_names[2])

    # section 1 title
    line = f_in.readline()
    print(line)

    for line in f_in:
        if line[:4] == 'MASS':
            amber_card_type_2(f_in, atom_mass, atom_polarizability)
        if line[:4] == 'BOND':
            amber_card_type_4(f_in, bond_force, bond_equil)
        if line[:4] == 'ANGL':
            amber_card_type_5(f_in, angle_force, angle_equil)
        if line[:4] == 'DIHE':
            amber_card_type_6(f_in, torsion_factor, torsion_barrier, torsion_phase, torsion_period)
        if line[:4] == 'IMPR':
            amber_card_type_7(f_in, improper_factor,
                              improper_barrier, improper_phase, improper_period)
        if line[:4] == 'HBON':
            amber_card_type_8(f_in, other_parameters)
        if line[:4] == 'NONB':
            amber_card_type_10B(f_in, other_parameters)
        if line[:4] == 'CMAP':
            print('Yeah, Im not bothering to implement cmap')
        elif line[0:3] == 'END':
            print('parameters loaded')
    f_in.close()

    if radians:
        for angle in angle_equil:
            angle_equil[angle] = np.deg2rad(angle_equil[angle])
        for torsion in torsion_phase:
            torsion_phase[torsion] = list(np.deg2rad(torsion_phase[torsion]))

    return (amber_atoms, atom_mass, atom_polarizability, bond_force, bond_equil,
            angle_force, angle_equil, torsion_factor, torsion_barrier, torsion_phase,
            torsion_period, improper_factor, improper_barrier, improper_phase,
            improper_period, other_parameters)


def amber_card_type_2(f_in, atom_mass, atom_polarizability):
    """
    Parse AMBER Card Type 2: Atom masses and polarizabilities.

    This function reads atom type definitions with their associated masses and
    polarizabilities from an AMBER parameter file. This section appears after
    the title line and defines properties for all atom types used in the force field.

    Parameters
    ----------
    f_in : file object
        Open file handle positioned at the start of the atom mass section.
        The file will be read until a blank line is encountered.
    atom_mass : dict
        Dictionary to populate with atomic masses.
        Structure: {atom_type: mass_in_amu}
        Modified in-place.
    atom_polarizability : dict
        Dictionary to populate with atomic polarizabilities.
        Structure: {atom_type: polarizability}
        Modified in-place.

    Notes
    -----
    Expected file format:
    - Column 1-2: Atom type symbol (e.g., 'C', 'N', 'CA')
    - Column 3-24: Mass (F10.2) and optionally polarizability (F10.2)
    - Blank line terminates the section

    Some atom types may not have polarizability values listed, in which case
    the last polarizability value read is reused.

    Raises
    ------
    Exception
        If the line format doesn't match the expected 2A, X, F10.2, F10.2 pattern.
    """

    # section 2 input for atom symbols and masses
    for line in f_in:
        if line == '\n' or line.strip() == '':
            break
        atom = line[0:2].strip()
        contents = line[2:24].split()
        if len(contents)==2:
            mass, polarizability = float(contents[0]),float(contents[1])
            atom_mass[atom] = mass
            atom_polarizability[atom] = polarizability
        elif len(contents) == 1:  # sometimes a polarizability is not listed
            mass = float(contents[0])
            atom_mass[atom] = mass
            atom_polarizability[atom] = polarizability
        else:
            raise Exception('Should be 2A, X, F10.2, F10.2, comments but got %s' % line)


def amber_card_type_3(f_in):
    """
    Parse AMBER Card Type 3: Hydrophilic atom types.

    This section lists atom types that are considered hydrophilic. In modern AMBER
    parameter files, this section is typically empty or minimal and is read but
    not actively used in energy calculations.

    Parameters
    ----------
    f_in : file object
        Open file handle positioned at the hydrophilic atoms section.
        Reads a single line and advances the file position.

    Notes
    -----
    This function simply reads past the hydrophilic atoms section without storing
    the information, as it's not used in current force field calculations.
    """
    # section 3  input for atom symbols that are hydrophilic
    line = f_in.readline()


def amber_card_type_4(f_in, bond_force, bond_equil, order=False):
    """
    Parse AMBER Card Type 4: Bond length parameters.

    Reads harmonic bond parameters (force constants and equilibrium lengths) for
    all atom type pairs that can form bonds in the force field.

    Parameters
    ----------
    f_in : file object
        Open file handle positioned at the bond parameters section.
        Reads until a blank line is encountered.
    bond_force : dict
        Dictionary to populate with bond force constants in kcal/(mol*Angstrom^2).
        Structure: {(atom_type1, atom_type2): force_constant}
        Modified in-place.
    bond_equil : dict
        Dictionary to populate with bond equilibrium lengths in Angstroms.
        Structure: {(atom_type1, atom_type2): equilibrium_length}
        Modified in-place.
    order : bool, optional
        If True, atom type pairs are sorted alphabetically. Default is False.

    Notes
    -----
    Expected file format per line:
    - Column 1-2: First atom type
    - Column 4-5: Second atom type
    - Column 6-25: Force constant (F10.2) and equilibrium length (F10.2)
    - Blank line terminates the section

    Bond energy is calculated as: E = k * (r - r_eq)^2
    where k is the force constant and r_eq is the equilibrium length.

    Raises
    ------
    Exception
        If the line format doesn't contain exactly 2 float values.
    """
    # section 4  bond length paramters
    for line in f_in:
        if line == '\n' or line.strip() == '':
            break
        atom1 = line[0:2]. strip()
        atom2 = line[3:5].strip()
        if order:
            bond = tuple(sorted((atom1, atom2)))  # put in alphabetical order
        else:
            bond = (atom1, atom2)
        contents = line[5:25].split()
        if len(contents) != 2:
            raise Exception('Expected 2 floats but got %s' % line[6:26])
        force_constant, equil_length = float(contents[0]), float(contents[1])
        bond_force[bond] = force_constant
        bond_equil[bond] = equil_length
        # this should throw an error if there are not 


def amber_card_type_5(f_in, angle_force, angle_equil, order=False):
    """
    Parse AMBER Card Type 5: Angle parameters.

    Reads harmonic angle parameters (force constants and equilibrium angles) for
    all atom type triplets that can form angles in the force field.

    Parameters
    ----------
    f_in : file object
        Open file handle positioned at the angle parameters section.
        Reads until a blank line is encountered.
    angle_force : dict
        Dictionary to populate with angle force constants in kcal/(mol*radian^2).
        Structure: {(atom_type1, atom_type2, atom_type3): force_constant}
        Modified in-place.
    angle_equil : dict
        Dictionary to populate with angle equilibrium values in degrees.
        Structure: {(atom_type1, atom_type2, atom_type3): equilibrium_angle}
        Modified in-place. Note: get_amber_parameters() converts to radians if requested.
    order : bool, optional
        If True, the 1-3 atom types are sorted alphabetically. Default is False.

    Notes
    -----
    Expected file format per line:
    - Column 1-2: First atom type
    - Column 4-5: Central atom type
    - Column 7-8: Third atom type
    - Column 9-28: Force constant (F10.2) and equilibrium angle in degrees (F10.2)
    - Blank line terminates the section

    Angle energy is calculated as: E = k * (theta - theta_eq)^2
    where k is the force constant and theta_eq is the equilibrium angle.

    The central atom (atom2) is the vertex of the angle.

    Raises
    ------
    Exception
        If the line format doesn't contain exactly 2 float values.
    """
    # section 5
    for line in f_in:
        if line=='\n' or line.strip()=='':
            break
        atom1 = line[0:2].strip()
        atom2 = line[3:5].strip()
        atom3 = line[6:8].strip()
        if order:
            sorted13 = sorted((atom1, atom3))
            angle = (sorted13[0], atom2, sorted13[1])
            # I want it sorted alphabetically by 1-3 atoms
        else:
            angle=(atom1, atom2, atom3)
        contents = line[8:28].split()
        if len(contents)!=2:
            raise Exception('Expected 2 floats but got %s' % line[6:26])
        force_constant, equil_angle = float(contents[0]), float(contents[1])
        angle_force[angle]=force_constant
        angle_equil[angle]=equil_angle


def amber_card_type_6(f_in, torsion_factor, torsion_barrier, torsion_phase,
                      torsion_period, order=False):
    """
    Parse AMBER Card Type 6: Torsion (proper dihedral) parameters.

    Reads torsion parameters for proper dihedrals. Multiple torsion terms can be
    defined for the same atom quartet to create a Fourier series representation
    of the torsional potential.

    Parameters
    ----------
    f_in : file object
        Open file handle positioned at the torsion parameters section.
        Reads until a blank line is encountered.
    torsion_factor : dict
        Dictionary to populate with torsion divider factors (for symmetry).
        Structure: {(at1, at2, at3, at4): [factor1, factor2, ...]}
        Modified in-place.
    torsion_barrier : dict
        Dictionary to populate with torsion barrier heights in kcal/mol.
        Structure: {(at1, at2, at3, at4): [barrier1, barrier2, ...]}
        Modified in-place.
    torsion_phase : dict
        Dictionary to populate with torsion phase angles in degrees.
        Structure: {(at1, at2, at3, at4): [phase1, phase2, ...]}
        Modified in-place. Note: get_amber_parameters() converts to radians if requested.
    torsion_period : dict
        Dictionary to populate with torsion periodicities (multiplicities).
        Structure: {(at1, at2, at3, at4): [period1, period2, ...]}
        Modified in-place. Negative values indicate more terms follow.
    order : bool, optional
        If True, the 2-3 atom pairs are sorted. Default is False.

    Notes
    -----
    Expected file format per line:
    - Column 1-2: First atom type
    - Column 4-5: Second atom type
    - Column 7-8: Third atom type
    - Column 10-11: Fourth atom type
    - Column 12-55: Divider (I4), barrier (F15.2), phase (F15.2), periodicity (F15.2)
    - Blank line terminates the section

    Torsion energy is calculated as:
    E = sum_i (V_i / factor_i) * (1 + cos(n_i * phi - phase_i))
    where V is the barrier, n is the periodicity, and phi is the dihedral angle.

    Multiple terms for the same torsion are indicated by a negative periodicity
    on all but the last term. When a negative periodicity is encountered, subsequent
    lines with the same atom quartet are added to the list of terms.

    Wildcard atom types ('X') can be used for the first and fourth atoms to define
    generic torsions based only on the central bond (atoms 2-3).

    Raises
    ------
    Exception
        If the line format doesn't contain exactly 4 values.
    """
    # section 6 torsion / proper dihedral
    for line in f_in:
        if line == '\n' or line.strip() == '':
            break
        atom1 = line[0:2].strip()
        atom2 = line[3:5].strip()
        atom3 = line[6:8].strip()
        atom4 = line[9:11].strip()
        if order:
            sort23 = sorted([(atom2, atom1), (atom3, atom4)], key=lambda x: x[0])
            torsion = tuple((sort23[0][1], sort23[0][0], sort23[1][0], sort23[1][1]))
        else:
            torsion = (atom1, atom2, atom3, atom4)
        contents = line[11:55].split()
        if len(contents) != 4:
            raise Exception('I wanted four values here?')
        # the actual torsion potential is (barrier/factor)*(1+cos(period*phi-phase))
        if torsion in torsion_period:
            if torsion_period[torsion][-1]>0:
                torsion_factor[torsion]  = [int(contents[0])  ]
                torsion_barrier[torsion] = [float(contents[1])]
                torsion_phase[torsion]   = [float(contents[2])]
                torsion_period[torsion]  = [float(contents[3])]
            elif torsion_period[torsion][-1]<0:
                torsion_factor[torsion].append(   int(contents[0]))
                torsion_barrier[torsion].append(float(contents[1]))
                torsion_phase[torsion].append(  float(contents[2]))
                torsion_period[torsion].append( float(contents[3]))
        else:
            torsion_factor[torsion]  = [int(contents[0])  ]
            torsion_barrier[torsion] = [float(contents[1])]
            torsion_phase[torsion]   = [float(contents[2])]
            torsion_period[torsion]  = [float(contents[3])]


def amber_card_type_7(f_in, improper_factor, improper_barrier,
                      improper_phase, improper_period, order=False):
    """
    Parse AMBER Card Type 7: Improper dihedral parameters.

    Reads improper dihedral parameters used to maintain planarity or chirality
    of certain molecular groups (e.g., aromatic rings, peptide bonds, chiral centers).

    Parameters
    ----------
    f_in : file object
        Open file handle positioned at the improper dihedral parameters section.
        Reads until a blank line is encountered.
    improper_factor : dict
        Dictionary to populate with improper divider factors.
        Structure: {(at1, at2, at3, at4): factor}
        Modified in-place. Note: Usually not used in modern AMBER files.
    improper_barrier : dict
        Dictionary to populate with improper barrier heights in kcal/mol.
        Structure: {(at1, at2, at3, at4): barrier}
        Modified in-place.
    improper_phase : dict
        Dictionary to populate with improper phase angles in degrees.
        Structure: {(at1, at2, at3, at4): phase}
        Modified in-place. Note: get_amber_parameters() converts to radians if requested.
    improper_period : dict
        Dictionary to populate with improper periodicities.
        Structure: {(at1, at2, at3, at4): period}
        Modified in-place.
    order : bool, optional
        If True, the 2-3 atom pairs are sorted. Default is False.

    Notes
    -----
    Expected file format per line:
    - Column 1-2: First atom type
    - Column 4-5: Second atom type (central atom)
    - Column 7-8: Third atom type
    - Column 10-11: Fourth atom type
    - Column 12-55: Barrier (F15.2), phase (F15.2), periodicity (F15.2)
      or optionally: Divider (I4), barrier (F15.2), phase (F15.2), periodicity (F15.2)
    - Blank line terminates the section

    Improper energy is calculated as:
    E = V * (1 + cos(n * phi - phase))
    where V is the barrier, n is the periodicity, and phi is the improper dihedral angle.

    Note: Unlike proper torsions, impropers typically don't divide by a factor
    in modern AMBER force fields.

    Raises
    ------
    Exception
        If the line format contains 4 values (which is documented but not used in practice).
    """
    # section 7 improper dihedrals 
    for line in f_in:
        if line=='\n' or line.strip()=='':
            break
        atom1 = line[0:2].strip()
        atom2 = line[3:5].strip()
        atom3 = line[6:8].strip()
        atom4 = line[9:11].strip()
        if order:
            sort23 = sorted([(atom2, atom1), (atom3, atom4)], key=lambda x: x[0])
            torsion = tuple((sort23[0][1], sort23[0][0], sort23[1][0], sort23[1][1]))
        else:
            torsion = (atom1, atom2, atom3, atom4)
        contents = line[11:55].split()
        if len(contents) == 3:
            improper_barrier[torsion] = float(contents[0])
            improper_phase[torsion]   = float(contents[1])
            improper_period[torsion]  = float(contents[2])
        elif len(contents) == 4:
            raise Exception('This seems allowed in the doc but doesnt appear in reality')
            improper_factor[torsion]  = int(contents[0])
            improper_barrier[torsion] = float(contents[1])
            improper_phase[torsion]   = float(contents[2])
            improper_period[torsion]  = float(contents[3])
        # the actual torsion potential is (barrier/factor)*(1+cos(period*phi-phase))
        # it seems improper potential don't divide by the factor


def amber_card_type_8(f_in, other_parameters, order=False):
    """
    Parse AMBER Card Type 8: H-bond 10-12 potential parameters.

    Reads parameters for the 10-12 hydrogen bond potential. This is a legacy
    feature rarely used in modern AMBER force fields, which typically handle
    hydrogen bonds through electrostatic and van der Waals interactions.

    Parameters
    ----------
    f_in : file object
        Open file handle positioned at the H-bond parameters section.
        Reads until a blank line is encountered.
    other_parameters : dict
        Dictionary containing various parameter types. This function populates
        other_parameters['H_bond_10_12_parameters'] with the H-bond parameters.
        Structure: {(atom_type1, atom_type2): [A, B, ...]}
        Modified in-place.
    order : bool, optional
        If True, atom type pairs are sorted alphabetically. Default is False.

    Notes
    -----
    Expected file format per line:
    - Column 3-4: First atom type
    - Column 7-8: Second atom type
    - Column 9+: Parameter values
    - Blank line terminates the section

    The 10-12 potential has the form: E = A/r^12 - B/r^10
    However, this is largely obsolete in modern AMBER force fields.
    """
    # section 8  H-bond 10-12 potential parameters
    for line in f_in:
        if line=='\n' or line.strip()=='':
            break
        atom1 = line[2:4].strip()
        atom2 = line[6:8].strip()
        if order:
            pair = tuple(sorted((atom1, atom2)))
        else:
            pair = (atom1, atom2)
        contents = line[8:].split()
        other_parameters['H_bond_10_12_parameters'][pair]=contents


def amber_card_type_9(f_in, other_parameters):
    """
    Parse AMBER Card Type 9: Atom type equivalencing for non-bonded parameters.

    Reads equivalencing information that maps similar atom types to the same
    van der Waals parameters. This reduces the number of unique vdW parameter
    sets needed in the force field.

    Parameters
    ----------
    f_in : file object
        Open file handle positioned at the equivalencing section.
        Reads until a blank line is encountered.
    other_parameters : dict
        Dictionary containing various parameter types. This function populates
        other_parameters['equivalences'] with the equivalencing information.
        Structure: {atom_type: [equivalent_atom_types]}
        Modified in-place.

    Notes
    -----
    Expected file format per line:
    - First element: Representative atom type
    - Remaining elements: Atom types equivalent to the first
    - Blank line terminates the section

    For example, if CT is equivalent to C, then the vdW parameters for C
    will be used for CT atoms. This is particularly useful for reducing
    the parameter space while maintaining chemical accuracy.
    """
    # section 9 equivalencing atom symbols for non-bonded 6-12 potential parameters
    for line in f_in:
        if line=='\n' or line.strip()=='':
            break
        contents = line.split()
        other_parameters['equivalences'][contents[0]] = contents


def amber_card_type_10B(f_in, other_parameters):
    """
    Parse AMBER Card Type 10: Van der Waals 6-12 (Lennard-Jones) potential parameters.

    Reads van der Waals parameters (radius and well depth) for each atom type.
    These parameters define the non-bonded repulsion and dispersion interactions.

    Parameters
    ----------
    f_in : file object
        Open file handle positioned at the vdW parameters section.
        Reads until a blank line is encountered.
    other_parameters : dict
        Dictionary containing various parameter types. This function populates
        other_parameters['vdw_potential_well_depth'] with the vdW parameters.
        Structure: {atom_type: [radius, well_depth]}
        Modified in-place.

    Notes
    -----
    Expected file format per line:
    - First element: Atom type
    - Second element: Van der Waals radius (R) in Angstroms
    - Third element: Well depth (epsilon) in kcal/mol
    - Blank line terminates the section

    The Lennard-Jones 6-12 potential is:
    E = epsilon * ((R/r)^12 - 2*(R/r)^6)

    For atom pairs, combining rules are used:
    - R_ij = (R_i + R_j) / 2  (arithmetic mean)
    - epsilon_ij = sqrt(epsilon_i * epsilon_j)  (geometric mean)

    Note: AMBER uses the minimum of the potential (R) and well depth (epsilon)
    representation, which differs from the sigma/epsilon representation used
    in some other force fields.
    """
    # section 10 6-12  potential parameters
    for line in f_in:
        if line== '\n' or line.strip()=='':
            break
        contents = line.split()
        other_parameters['vdw_potential_well_depth'][contents[0]] = [float(i) for i in contents[1:3]]


def get_convolutions(dataset, pdb_atom_names,
                              atom_label=('set','string')[0],
                              perform_checks=True,
                              v=5,
                              order=False,
                              return_type=['mask','idxs'][1],
                              absolute_torsion_period=True,
                              NB=('matrix',)[0],
                              fix_terminal=True,
                              fix_charmm_residues=True,
                              fix_slice_method=False,
                              fix_h=False,
                              alt_vdw=[],
                              permitivity=1.0
                             ):
    """
    Setup convolution-based energy calculation components from protein structure.

    This function analyzes a protein structure and creates convolution masks, parameter
    arrays, and index arrays needed for efficient vectorized energy calculations using
    PyTorch convolutions. It determines molecular topology (bonds, angles, torsions),
    assigns force field parameters, and organizes them for batched computation.

    The convolution approach is optimized for fixed-topology proteins where the bonding
    pattern doesn't change, allowing energy calculations on multiple conformations
    simultaneously with minimal memory overhead.

    Parameters
    ----------
    dataset : numpy.ndarray or torch.Tensor
        Atomic coordinates for one frame, shape [3, N] where N is the number of atoms.
        The first dimension contains x, y, z coordinates.
    pdb_atom_names : numpy.ndarray
        Atom and residue information, shape [N, 3].
        - Column 0: PDB atom names (e.g., 'CA', 'N', 'C')
        - Column 1: Residue names (e.g., 'ALA', 'GLY')
        - Column 2: Residue IDs (integers or strings)
    atom_label : str, optional
        Deprecated parameter, must be 'set'. Default is 'set'.
    perform_checks : bool, optional
        Deprecated parameter, no longer functional.
    v : int, optional
        Bond determination method version. Options:
        - v=1: Distance-based with automatic threshold (legacy, not recommended)
        - v=2: Fixed distance threshold of 1.89 Angstroms
        - v=3: Distance threshold based on vdW radii (experimental)
        - v=4: Connectivity from AMBER parameters (deprecated)
        - v=5: Connectivity from AMBER parameters (recommended, default)
        Default is 5.
    order : bool, optional
        If True, atom type tuples are sorted for consistent ordering.
        Default is False. Should remain False for best compatibility.
    return_type : str, optional
        Deprecated parameter, no longer used.
    absolute_torsion_period : bool, optional
        If True, torsion periodicities are made absolute (negative signs removed).
        Default is True.
    NB : str, optional
        Non-bonded interaction mode. Options:
        - 'matrix': Include van der Waals and electrostatic interactions
        Default is 'matrix'.
    fix_terminal : bool, optional
        If True, renames terminal 'OXT' atoms to 'O' for AMBER compatibility.
        Default is True.
    fix_charmm_residues : bool, optional
        If True, converts CHARMM histidine names to AMBER equivalents
        (HSD->HID, HSE->HIE, HIS->HIE/HID/HIP based on protonation).
        Default is True.
    fix_slice_method : bool, optional
        If True, ensures minimum convolution sizes for slicing operations.
        Default is False.
    fix_h : bool, optional
        If True, applies extensive hydrogen atom name corrections for
        compatibility with AMBER naming conventions.
        Default is False.
    alt_vdw : list, optional
        Alternative van der Waals radii to use instead of AMBER defaults.
        Only used when v=3. Default is empty list.
    permitivity : float, optional
        Dielectric constant (relative permittivity) for electrostatic calculations.
        Default is 1.0 (vacuum).

    Returns
    -------
    bond_masks : numpy.ndarray
        Boolean masks indicating which bonds use which convolution pattern.
        Shape: [n_bond_convolutions, N_padded] where N_padded = N - (conv_size - 1) + 2*(conv_size - 2)
    b_equil : numpy.ndarray
        Bond equilibrium lengths in Angstroms.
        Shape: [n_bond_convolutions, N_padded]
    b_force : numpy.ndarray
        Bond force constants in kcal/(mol*Angstrom^2).
        Shape: [n_bond_convolutions, N_padded]
    bond_weights : list of lists
        Convolution weights for bond vector calculation.
        Length: n_bond_convolutions, each element is a list of length conv_size
    angle_masks : numpy.ndarray
        Boolean masks for angle convolutions.
        Shape: [n_angle_convolutions, N_padded]
    a_equil : numpy.ndarray
        Angle equilibrium values in radians.
        Shape: [n_angle_convolutions, N_padded]
    a_force : numpy.ndarray
        Angle force constants in kcal/(mol*radian^2).
        Shape: [n_angle_convolutions, N_padded]
    angle_weights : list of lists
        Convolution weights for angle vector calculations.
        Length: n_angle_convolutions, each element has shape [2, conv_size]
    torsion_masks : numpy.ndarray
        Boolean masks for torsion convolutions.
        Shape: [n_torsion_convolutions, N_padded]
    t_para : numpy.ndarray
        Torsion parameters (factor, barrier, phase, period).
        Shape: [n_torsion_convolutions, N_padded, 4, max_terms]
        where max_terms is the maximum number of Fourier terms for any torsion
    torsion_weights : list of lists
        Convolution weights for torsion vector calculations.
        Length: n_torsion_convolutions, each element has shape [3, conv_size]
    vdw_R : torch.Tensor (only if NB='matrix')
        Van der Waals radii for all atom pairs (upper triangular).
        Shape: [N, N]
    vdw_e : torch.Tensor (only if NB='matrix')
        Van der Waals well depths for all atom pairs (upper triangular).
        Shape: [N, N]
    vdw_14R : torch.Tensor (only if NB='matrix')
        Van der Waals radii for 1-4 interactions (scaled).
        Shape: [n_1-4_pairs]
    vdw_14e : torch.Tensor (only if NB='matrix')
        Van der Waals well depths for 1-4 interactions (scaled).
        Shape: [n_1-4_pairs]
    q1q2 : torch.Tensor (only if NB='matrix')
        Products of partial charges for all atom pairs (upper triangular).
        Includes 332.05 conversion factor for kcal/mol units.
        Shape: [N, N]
    q1q2_14 : torch.Tensor (only if NB='matrix')
        Products of partial charges for 1-4 interactions (scaled by 1/1.2).
        Shape: [n_1-4_pairs]

    Notes
    -----
    The convolution approach organizes bonded terms by their span (distance between
    min and max atom indices). This allows efficient parallel computation using
    1D convolutions on coordinate arrays.

    For non-bonded interactions (when NB='matrix'):
    - 1-2 (bonded) interactions are excluded (set to 0)
    - 1-3 (angle) interactions are excluded (set to 0)
    - 1-4 (torsion) interactions are scaled: vdW by 1/2, electrostatics by 1/1.2
    - All other pairs use full non-bonded interactions

    The function automatically handles:
    - Terminal residue corrections (OXT -> O)
    - CHARMM to AMBER residue name conversions
    - Hydrogen atom naming variations
    - Multiple torsion terms (Fourier series)
    - Wildcard torsion parameters (X-A-B-X)

    Raises
    ------
    AssertionError
        If atoms are not found in AMBER connectivity data (when v=5).
    Exception
        If bond distance selection fails (when v=1).
        If required force field parameters are missing.

    Examples
    --------
    >>> import torch
    >>> from molearn.loss_functions.torch_protein_energy_utils import get_convolutions
    >>> # coords shape: [3, N], atom_info shape: [N, 3]
    >>> results = get_convolutions(coords, atom_info, v=5, NB='matrix')
    >>> bond_masks, b_equil, b_force, bond_weights, \
    ...     angle_masks, a_equil, a_force, angle_weights, \
    ...     torsion_masks, t_para, torsion_weights, \
    ...     vdw_R, vdw_e, vdw_14R, vdw_14e, q1q2, q1q2_14 = results

    See Also
    --------
    get_conv_pad_res : Alternative setup using gather operations and padded residues
    get_amber_parameters : Load AMBER force field parameters
    molearn.loss_functions.torch_protein_energy : Energy calculation using these components
    """

    # get amber parameters
    (amber_atoms, atom_mass, atom_polarizability, bond_force, bond_equil,
    angle_force, angle_equil, torsion_factor, torsion_barrier, torsion_phase,
    torsion_period, improper_factor, improper_barrier, improper_phase,
    improper_period, other_parameters) = get_amber_parameters()
    if fix_terminal:
        pdb_atom_names[pdb_atom_names[:, 0] == 'OXT', 0] = 'O'
    if fix_charmm_residues:
        pdb_atom_names[pdb_atom_names[:, 1] == 'HSD', 1] = 'HID'
        pdb_atom_names[pdb_atom_names[:, 1] == 'HSE', 1] = 'HIE'
        for i in np.unique(pdb_atom_names[:, 2]):
            res_mask = pdb_atom_names[:, 2] == i
            if (pdb_atom_names[res_mask, 1]=='HIS').all():  # if a HIS residue
                if (pdb_atom_names[res_mask, 0] == 'HD1').any() and (pdb_atom_names[res_mask, 0] == 'HE2').any():
                    pdb_atom_names[res_mask, 1] = 'HIP'
                elif (pdb_atom_names[res_mask, 0] == 'HD1').any():
                    pdb_atom_names[res_mask, 1] ='HID'
                elif (pdb_atom_names[res_mask, 0] == 'HE2').any():
                    pdb_atom_names[res_mask, 1] = 'HIE'
        # if any HIS are remaining it does not matter which because the H is dealt with above
        pdb_atom_names[pdb_atom_names[:, 1]=='HIS', 1]='HIE'
    if fix_h:
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0]=='HB1', pdb_atom_names[:, 1]=='MET'), 0] = 'HB3'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0]=='HG1', pdb_atom_names[:, 1]=='MET'), 0] = 'HG3'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0]=='HB1', pdb_atom_names[:, 1]=='ASN'), 0] = 'HB3'
        pdb_atom_names[pdb_atom_names[:, 0] == 'HN', 0] = 'H'
        pdb_atom_names[pdb_atom_names[:, 0] == '1HD2', 0] = 'HD21'
        pdb_atom_names[pdb_atom_names[:, 0] == '2HD2', 0] = 'HD22'
        pdb_atom_names[pdb_atom_names[:, 0] == '1HG2', 0] = 'HG21'
        pdb_atom_names[pdb_atom_names[:, 0] == '2HG2', 0] = 'HG22'
        pdb_atom_names[pdb_atom_names[:, 0] == '3HG2', 0] = 'HG23'
        pdb_atom_names[pdb_atom_names[:, 0] == '3HG1', 0] = 'HG13'
        pdb_atom_names[pdb_atom_names[:, 0] == '1HG1', 0] = 'HG11'
        pdb_atom_names[pdb_atom_names[:, 0] == '2HG1', 0] = 'HG12'
        pdb_atom_names[pdb_atom_names[:, 0] == '1HD1', 0] = 'HD11'
        pdb_atom_names[pdb_atom_names[:, 0] == '2HD1', 0] = 'HD12'
        pdb_atom_names[pdb_atom_names[:, 0] == '3HD1', 0] = 'HD13'
        pdb_atom_names[pdb_atom_names[:, 0] == '3HD2', 0] = 'HD23'
        pdb_atom_names[pdb_atom_names[:, 0] == '1HH1', 0] = 'HH11'
        pdb_atom_names[pdb_atom_names[:, 0] == '2HH1', 0] = 'HH12'
        pdb_atom_names[pdb_atom_names[:, 0] == '1HH2', 0] = 'HH21'
        pdb_atom_names[pdb_atom_names[:, 0] == '2HH2', 0] = 'HH22'
        pdb_atom_names[pdb_atom_names[:, 0] == '1HE2', 0] = 'HE21'
        pdb_atom_names[pdb_atom_names[:, 0] == '2HE2', 0] = 'HE22'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HG11', pdb_atom_names[:,1] == 'ILE'), 0] = 'HG13'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'CD', pdb_atom_names[:, 1] == 'ILE'), 0] = 'CD1'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HD1', pdb_atom_names[:, 1]=='ILE'), 0] = 'HD11'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HD2', pdb_atom_names[:, 1]=='ILE'), 0] = 'HD12'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HD3', pdb_atom_names[:, 1]=='ILE'), 0] = 'HD13'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HB1', pdb_atom_names[:, 1]=='PHE'), 0] = 'HB3'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HB1', pdb_atom_names[:, 1]=='GLU'), 0] = 'HB3'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HG1', pdb_atom_names[:, 1]=='GLU'), 0] = 'HG3'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HB1', pdb_atom_names[:, 1]=='LEU'), 0] = 'HB3'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HB1', pdb_atom_names[:, 1]=='ARG'), 0] = 'HB3'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HG1', pdb_atom_names[:, 1]=='ARG'), 0] = 'HG3'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HD1', pdb_atom_names[:, 1]=='ARG'), 0] = 'HD3'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HB1', pdb_atom_names[:, 1]=='ASP'), 0] = 'HB3'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HA1', pdb_atom_names[:, 1]=='GLY'), 0] = 'HA3'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HB1', pdb_atom_names[:, 1]=='LYS'), 0] = 'HB3'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HG1', pdb_atom_names[:, 1]=='LYS'), 0] = 'HG3'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HD1', pdb_atom_names[:, 1]=='LYS'), 0] = 'HD3'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HE1', pdb_atom_names[:, 1]=='LYS'), 0] = 'HE3'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HB1', pdb_atom_names[:, 1]=='TYR'), 0] = 'HB3'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HB1', pdb_atom_names[:, 1]=='HIP'), 0] = 'HB3'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HB1', pdb_atom_names[:, 1]=='SER'), 0] = 'HB3'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HG1', pdb_atom_names[:, 1]=='SER'), 0] = 'HG'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HB1', pdb_atom_names[:, 1]=='PRO'), 0] = 'HB3'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HG1', pdb_atom_names[:, 1]=='PRO'), 0] = 'HG3'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HD1', pdb_atom_names[:, 1]=='PRO'), 0] = 'HD3'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HB1', pdb_atom_names[:, 1]=='LEU'), 0] = 'HB3'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HB1', pdb_atom_names[:, 1]=='GLN'), 0] = 'HB3'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HG1', pdb_atom_names[:, 1]=='GLN'), 0] = 'HG3'
        pdb_atom_names[np.logical_and(pdb_atom_names[:, 0] == 'HB1', pdb_atom_names[:, 1]=='TRP'), 0] = 'HB3'
    # writes termini as H because we haven't loaded in termini parameters
    atom_names = [[amber_atoms[res][atom], res, resid] if atom not in ['H2', 'H3'] else [amber_atoms[res]['H'], res, resid] for atom, res, resid in pdb_atom_names]
    p_atom_names = [[atom,res, resid] if atom not in ['H2', 'H3'] else ['H', res, resid] for atom, res, resid in pdb_atom_names]
    
    # atom_names = [[amber_atoms[res][atom],res] for atom, res, resid in pdb_atom_names ]
    atom_charges=[other_parameters['charge'][res][atom] for atom, res, resid in atom_names]
    if NB == 'matrix':
        equiv_t = other_parameters['equivalences']
        vdw_para = other_parameters['vdw_potential_well_depth']
        # switch these around so that values point to key
        equiv = {}
        for i in equiv_t.keys():
            j = equiv_t[i]
            for k in j:
                equiv[k] = i
        atom_R = torch.tensor([vdw_para[equiv.get(atom,atom)][0] for atom, res, resid in atom_names])  # radius
        atom_e = torch.tensor([vdw_para[equiv.get(atom,atom)][1] for atom, res, resid in atom_names])  # welldepth

    print('Determining bonds')
    version = v  # method of selecting bonded atoms
    N = dataset.shape[1]  # 145
    
    cmat=(torch.nn.functional.pdist((dataset).permute(1,0))).cpu().numpy()
    if version == 1:
        bond_idxs = np.argpartition(cmat, (N-1,N))
        # this will work for any non cyclic monomeric protein
        # that in mind will break if enough proline atoms to make a cycle are selected
        bond_idxs, u = bond_idxs[:N-1], bond_idxs[N-1]
        if cmat[u]-cmat[bond_idxs[-1]]<0.25:
            raise Exception("WARNING: May not have correctly selected the bonded distances: value "
                            +(cmat[u]-cmat[bond_idxs[-1]])+
                            "should be roughly between 0.42 and 0.57 (>0.25)")  # should be 0.42-0.57
            version+=1  # try version 2 instead
        mid = cmat[bond_idxs[-1]]+((cmat[u]-cmat[bond_idxs[-1]])/2)  # mid point
        full_mask = (cmat<mid).astype('int8')
    if version == 2:
        full_mask = (cmat<(1.643+2.129)/2).astype('int8')
        bond_idxs = np.where(full_mask)[0]  # for some reason returns tuple with one array
    if version == 3:
        if alt_vdw:
            vdw = torch.tensor(alt_vdw)
            max_bond_dist = (0.6*(vdw.view(1, -1)+vdw.view(-1, 1)))
            cdist = torch.cdist(dataset.T,dataset.T)
            i,j = np.where((max_bond_dist>cdist).triu(diagonal=1).numpy())
            remove = np.where(np.abs(j-i)>30)
            max_bond_dist[i[remove], j[remove]]=0.0
            max_bond_dist = max_bond_dist.numpy()
        else:
            max_bond_dist = (0.6*(atom_R.view(1, -1)+atom_R.view(-1, 1))).cpu().numpy()
        max_bond_dist = max_bond_dist[np.where(np.triu(np.ones((N,N)),k=1))]
        full_mask = np.greater(max_bond_dist,cmat)
        bond_idxs = np.where(full_mask)[0]  # for some reason returns tuple with one array
    if version == 4:
        # fix_hydrogens = [[atom, res, resid] for atom, res, resid in pdb_atom_names if atom in ['H2', 'H3']]
        connectivity = other_parameters['connectivity']
        bond_types = []
        bond_idxs = []
        # tracker = [[]]*N doesn't work because of mutability
        tracker = [[] for i in range(N)]
        current_resid = -9999
        current_atoms = []
        for i1, (atom1, res, resid) in enumerate(p_atom_names):
            assert atom1 in connectivity[res]
            for atom2, i2 in current_atoms:
                if resid !=current_resid:# and atom2 == 'C':
                    if atom2 != 'C':
                        continue
                elif not (atom2 in connectivity[res][atom1] and atom1 in connectivity[res][atom2]):
                    continue
                #   if not (atom2 in connectivity[res][atom1] and atom1 in connectivity[res][atom2]):
                #       if resid != current_resid and atom2 == 'C':
                #           current_resid = resid
                #           current_atoms = []
                #       else:
                #           continue
                if atom1=='N' and atom2=='CA':
                    continue
                tracker[i1].append(i2)
                tracker[i2].append(i1)
                if atom_label == 'set':
                    if order:
                        names = tuple(sorted((atom_names[i2][0], atom_names[i1][0])))
                    else:
                        names = tuple((atom_names[i2][0], atom_names[i1][0]))
                    bond_types.append(names)
                    bond_idxs.append([i2,i1])
            if resid !=current_resid:  # and atom2 == 'C':
                current_resid = resid
                current_atoms = []
            current_atoms.append([atom1,i1])
    if version ==5:
        connectivity = other_parameters['connectivity']
        bond_types = []
        bond_idxs = []
        tracker = [[] for i in range(N)]
        current_resid = -9999
        current_atoms = []
        previous_atoms = []
        for i1, (atom1, res, resid) in enumerate(p_atom_names):
            assert atom1 in connectivity[res]
            if resid!=current_resid:
                previous_atoms = deepcopy(current_atoms)
                current_atoms = []
                current_resid=resid
            if atom1=='N':
                for atom2, i2 in previous_atoms:
                    if atom2=='C':
                        tracker[i1].append(i2)
                        tracker[i2].append(i1)
                        bond_types.append(tuple((atom_names[i2][0], atom_names[i1][0])))
                        bond_idxs.append([i2,i1])

            for atom2, i2 in current_atoms:
                if atom2 in connectivity[res][atom1] and atom1 in connectivity[res][atom2]:
                    tracker[i1].append(i2)
                    tracker[i2].append(i1)
                    names = tuple((atom_names[i2][0], atom_names[i1][0]))
                    bond_types.append(names)
                    bond_idxs.append([i2,i1])
            current_atoms.append([atom1,i1])
    if version <4:
        all_bond_idxs = np.sort(bond_idxs)

        bond_types = []
        bond_idxs = []
        tracker = [[]]  # this will keep track of some of the bonds to help work out the angles
        atom1 = 0
        atom2 = 1
        counter = 0  # index of the distance N,N+1
        for bond in all_bond_idxs:
            if bond < counter+(N-atom1-1):
                atom2 = atom1+bond-counter+1 # 0-0+1
                tracker[-1].append(atom2) #
            while bond > counter+(N-atom1-2):
                counter += (N-atom1-1)
                atom1 += 1
                tracker.append([])
                if bond < counter+(N-atom1-1):
                    atom2 = atom1+bond-counter+1
                    tracker[-1].append(atom2)
            if atom_label=='string':  # string of atom labels, doesn't handle Proline alternate ordering
                bond_types.append(atom_names[atom1][0]+'_'+atom_names[atom2][0])
                bond_idxs.append([atom1, atom2])
            elif atom_label=='set':  # set of atom labels
                if order:
                    names = tuple(sorted((atom_names[atom1][0], atom_names[atom2][0])))
                else:
                    names = (atom_names[atom1][0], atom_names[atom2][0])
                bond_types.append(names)
                bond_idxs.append([atom1, atom2])

    while len(tracker)<N:
        tracker.append([])  # ensure so the next bit doesn't break by indexing N-1

    ##################### Angles/1-3 #####################
    print('Determining angles')
    angle_types = []
    angle_idxs = []

    torsion_types = []
    torsion_idxs = []

    bond_14_idxs = []

    counter = 0
    # add missing bonds (each bond counted twice after but atom3>atom1 prevents duplicates later )
    if version < 4:
        for atom1, atom1_bonds in enumerate(deepcopy(tracker)):  # for _, [] in enum [[]]
            for atom2 in atom1_bonds:                            # for _ in []
                tracker[atom2].append(atom1)
    # find every angle and add it
    for atom1, atom1_bonds in enumerate(tracker):
        for atom2 in atom1_bonds:
            for atom3 in tracker[atom2]:
                if atom3>atom1: # each angle will only be counter once
                    if order:
                        sort13 = sorted([(atom_names[atom1][0], atom1), (atom_names[atom3][0], atom3)], key=lambda x: x[0])
                        names = tuple((sort13[0][0], atom_names[atom2][0], sort13[1][0]))

                        angle_types.append(names)
                        angle_idxs.append([sort13[0][1], atom2, sort13[1][1]])
                    else:
                        angle_types.append((atom_names[atom1][0], atom_names[atom2][0],
                                            atom_names[atom3][0]))
                        angle_idxs.append([atom1, atom2, atom3])
                if atom3 != atom1:
                    for atom4 in tracker[atom3]:
                        if atom4>atom1 and atom2!=atom4:  # each torsion will be counter once
                            # torsions are done based on the 2 3 atoms, so sort 23
                            if order:
                                sort23 = sorted([(atom_names[atom2][0], atom2, atom_names[atom1][0], atom1),
                                                 (atom_names[atom3][0], atom3, atom_names[atom4][0], atom4)], key=lambda x: x[0])
                                names = tuple((sort23[0][2], sort23[0][0], sort23[1][0], sort23[1][2]))
                                torsion_types.append(names)
                                torsion_idxs.append([sort23[0][3], sort23[0][1], sort23[1][1], sort23[1][3]])
                            else:
                                torsion_types.append((atom_names[atom1][0], atom_names[atom2][0],
                                                      atom_names[atom3][0], atom_names[atom4][0]))
                                torsion_idxs.append([atom1, atom2, atom3, atom4])
                            bond_14_idxs.append([atom1,atom4])
    # currently have bond_types, angle_types, and torsion_typs + idxs
    bond_idxs = np.array(bond_idxs)
    angle_idxs = np.array(angle_idxs)
    torsion_idxs = np.array(torsion_idxs)
    bond_max_conv = (bond_idxs.max(axis=1)-bond_idxs.min(axis=1)).max()+1
    if bond_max_conv<3 and fix_slice_method:
        bond_max_conv = 3
    angle_max_conv = (angle_idxs.max(axis=1)-angle_idxs.min(axis=1)).max()+1
    if angle_max_conv<5 and fix_slice_method:
        angle_max_conv = 5
    torsion_max_conv = (torsion_idxs.max(axis=1)-torsion_idxs.min(axis=1)).max()+1
    if torsion_max_conv<7 and fix_slice_method:
        torsion_max_conv=7
        # there is a problem where i accidentally index [padding-3] so if (len -4) < 3 we index -1 which breaks things
        # it shouldn't affect anything to say the max conv is greater than 6
    # this little bit just turns the 'types' list into equivalent parameters
    # key error if you don't have the parameter
    bond_para = np.array([[bond_equil[bond], bond_force[bond]] if bond in bond_equil
              else [bond_equil[(bond[1],bond[0])], bond_force[(bond[1], bond[0])]]
              for bond in bond_types])
    angle_para=np.array([[angle_equil[angle], angle_force[angle]] if angle in angle_equil
              else [angle_equil[(angle[2],angle[1],angle[0])], angle_force[(angle[2], angle[1], angle[0])]]
              for angle in angle_types])
    torsion_para = []
    t_unique = list(set(torsion_types))
    t_unique_para = {}
    max_para = 0
    for torsion in t_unique:
        torsion_b = (torsion[3], torsion[2], torsion[1], torsion[0])
        torsion_xx = ('X', torsion[2], torsion[1], 'X')
        torsion_xb = ('X', torsion[1], torsion[2], 'X')
        if torsion in torsion_barrier:
            max_para = max(max_para, len(torsion_barrier[torsion]))
            t_unique_para[torsion] = [torsion_factor[torsion], torsion_barrier[torsion],
                                     torsion_phase[torsion],  torsion_period[torsion]]
        elif torsion_b in torsion_barrier:
            max_para = max(max_para, len(torsion_barrier[torsion_b]))
            t_unique_para[torsion] = [torsion_factor[torsion_b], torsion_barrier[torsion_b],
                                     torsion_phase[torsion_b], torsion_period[torsion_b]]
        elif torsion_xx in torsion_barrier:
            max_para = max(max_para, len(torsion_barrier[torsion_xx]))
            t_unique_para[torsion]= [torsion_factor[torsion_xx], torsion_barrier[torsion_xx],
                                     torsion_phase[torsion_xx],  torsion_period[torsion_xx]]
        elif torsion_xb in torsion_barrier:
            max_para = max(max_para, len(torsion_barrier[torsion_xb]))
            t_unique_para[torsion]= [torsion_factor[torsion_xb], torsion_barrier[torsion_xb],
                                     torsion_phase[torsion_xb],  torsion_period[torsion_xb]]
        else:
            print('ERROR: Torsion %s cannot be found in torsion_barrier and will not be included'% torsion)
    torsion_para = np.zeros((len(torsion_types),4,max_para))
    # we do not want barrier/factor to return nan so set factor to 1 by default
    torsion_para[:,0,:]=1.0
    for i,torsion in enumerate(torsion_types):
        para = t_unique_para[torsion]
        torsion_para[i,:,:len(para[0])] = para
    # make phase positive
    if absolute_torsion_period:
        torsion_para[:,3,:] = np.abs(torsion_para[:,3,:])

    ###############################  bonds  #################################

    bond_masks = np.zeros((bond_max_conv-1, N-(bond_max_conv-1) + 2*(bond_max_conv-2)),dtype=np.bool)
    bond_conv = (bond_idxs.max(axis=1)-bond_idxs.min(axis=1))-1

    bond_weights = []
    b_equil = np.zeros(bond_masks.shape)
    b_force = np.zeros(bond_masks.shape)
    for i in range(bond_max_conv-1):
        weight = [0.0]*bond_max_conv
        weight[0] = 1.0
        weight[i+1] = -1.0
        bond_weights.append(weight)
        mask_index = bond_idxs.min(axis=1)[bond_conv==i]+bond_max_conv-2
        bond_masks[i, mask_index] = True
        b_equil[i, mask_index] = bond_para[bond_conv==i, 0]
        b_force[i, mask_index] = bond_para[bond_conv==i, 1]

    ###############################  angles  #################################

    angle_conv = (angle_idxs-angle_idxs.min(axis=1).reshape(-1, 1))  # relative positions of atoms
    angle_conv = np.where((angle_conv[:, 0]<angle_conv[:, 2]).reshape(-1, 1), angle_conv,angle_conv[:, [2, 1, 0]])  # remove mirrors
    angle_unique = np.unique(angle_conv, axis=0)  # unique

    angle_masks = np.zeros((len(angle_unique), N-(angle_max_conv-1)+2*(angle_max_conv-3)),dtype=np.bool)
    angle_weights=[]
    a_equil = np.zeros(angle_masks.shape)
    a_force = np.zeros(angle_masks.shape)
    for i, angle in enumerate(angle_unique):
        weight = [[0.0]*angle_max_conv,[0.0]*angle_max_conv]  # 2xsize
        weight[0][angle[0]] = 1.0
        weight[0][angle[1]] = -1.0
        weight[1][angle[1]] = -1.0
        weight[1][angle[2]] = 1.0
        angle_weights.append(weight)
        mask_index = angle_idxs.min(axis=1)[(angle_conv==angle).all(axis=1)]+angle_max_conv-3
        a_equil[i, mask_index] = angle_para[(angle_conv==angle).all(axis=1), 0]
        a_force[i, mask_index] = angle_para[(angle_conv==angle).all(axis=1), 1]
        angle_masks[i, mask_index]=True

    ###############################  torsion  #################################

    torsion_conv = (torsion_idxs-torsion_idxs.min(axis=1).reshape(-1,1))  # relative positions of atoms
    torsion_conv = np.where((torsion_conv[:,0]<torsion_conv[:,3]).reshape(-1,1),torsion_conv,torsion_conv[:,[3,2,1,0]])  # remove mirrors
    torsion_unique = np.unique(torsion_conv, axis=0)  # unique

    torsion_masks = np.zeros((len(torsion_unique), N-(torsion_max_conv-1)+2*(torsion_max_conv-4)),dtype=np.bool)
    torsion_weights = []
    # ts = torsion_masks.shape
    t_para   = np.zeros((torsion_masks.shape[0],torsion_masks.shape[1],
                        torsion_para.shape[1], torsion_para.shape[2]))
    # we do not want barrier/factor to return nan so set factor to 1 by default
    t_para[:,:,0,:]=1.0
    for i, torsion in enumerate(torsion_unique):
        weight = [[0.0]*torsion_max_conv, [0.0]*torsion_max_conv, [0.0]*torsion_max_conv]
        weight[0][torsion[0]] =  1.0  # b1 = ri-rj
        weight[0][torsion[1]] = -1.0
        weight[1][torsion[1]] =  1.0  # b2 = rj-rk
        weight[1][torsion[2]] = -1.0
        weight[2][torsion[2]] = -1.0  # b3 = rl-rk
        weight[2][torsion[3]] =  1.0
        torsion_weights.append(weight)
        mask_index = torsion_idxs.min(axis=1)[(torsion_conv==torsion).all(axis=1)]+torsion_max_conv-4
        torsion_masks[i,mask_index] = True
        t_para[i,mask_index] = torsion_para[(torsion_conv==torsion).all(axis=1)]

    if NB == 'matrix':
        # cdist is easier to work with than pdist, batch pdist was removed from torch and has not been readded as of writting this
        vdw_R = 0.5*torch.cdist(atom_R.view(-1, 1), -atom_R.view(-1, 1)).triu(diagonal=1)
        vdw_e = (atom_e.view(1,-1)*atom_e.view(-1, 1)).triu(diagonal=1).sqrt()
        # set 1-2, and 1-3 distances to 0.0
        vdw_R[bond_idxs.T] = 0.0
        vdw_e[bond_idxs.T] = 0.0
        vdw_R[angle_idxs[:, (0, 2)].T] = 0.0
        vdw_e[angle_idxs[:, (0, 2)].T] = 0.0
        vdw_R[torsion_idxs[:, (0, 3)].T] = 0.0
        vdw_e[torsion_idxs[:, (0, 3)].T] = 0.0

        e_ = permitivity  # permitivity
        atom_charges=torch.tensor(atom_charges)
        q1q2 = (atom_charges.view(1, -1)*atom_charges.view(-1, 1)/e_).triu(diagonal=1)  # Aij=bi*bj
        q1q2[bond_idxs.T] = 0.0
        q1q2[angle_idxs[:,(0, 2)].T] = 0.0
        q1q2[torsion_idxs[:,(0, 3)].T] = 0.0

        # 1-4 are should be included but scaled
        bond_14_idxs = np.array(bond_14_idxs)
        vdw_14R = 0.5*(atom_R[bond_14_idxs[:, 0]]+atom_R[bond_14_idxs[:, 1]])
        vdw_14e = (atom_e[bond_14_idxs[:, 0]]+atom_e[bond_14_idxs[:, 1]]).sqrt()
        q1q2_14 = (atom_charges[bond_14_idxs[:, 0]]*atom_charges[bond_14_idxs[:,1]])/e_

        return (bond_masks, b_equil, b_force, bond_weights,
                angle_masks, a_equil, a_force, angle_weights,
                torsion_masks, t_para, torsion_weights,
                vdw_R, vdw_e, vdw_14R, vdw_14e,
                q1q2, q1q2_14)

    return (bond_masks,  b_equil, b_force, bond_weights,
            angle_masks, a_equil, a_force, angle_weights,
            torsion_masks, t_para, torsion_weights)


def get_conv_pad_res(dataset, pdb_atom_names,
                              absolute_torsion_period=True,
                              NB=('matrix',)[0],
                              fix_terminal=True,
                              fix_charmm_residues=True,
                              correct_1_4=True,
                              permitivity=1.0):
    """
    Setup gather-based energy calculation components for padded residue representations.

    This function creates index arrays and parameter tensors for energy calculations using
    PyTorch gather operations. Unlike get_convolutions, this approach uses a padded residue
    representation where each residue is allocated a fixed number of atom slots, enabling
    efficient batched processing of multiple protein structures with the same residue
    sequence but potentially different conformations.

    The gather-based approach is particularly useful for:
    - Batched energy calculations on multiple conformations
    - Protein structures with consistent residue composition
    - Differentiable molecular dynamics simulations
    - Training neural network models with physics-based losses

    Parameters
    ----------
    dataset : numpy.ndarray or torch.Tensor
        Atomic coordinates in padded residue format.
        Shape: [R, M, 3] where R is number of residues, M is max atoms per residue,
        and 3 represents x, y, z coordinates.
        Padding positions should contain None or placeholder values.
    pdb_atom_names : numpy.ndarray
        Atom and residue information in padded format.
        Shape: [R, M, 3] matching dataset shape.
        - Dimension 2, Column 0: PDB atom names (or None for padding)
        - Dimension 2, Column 1: Residue names
        - Dimension 2, Column 2: Residue IDs
    absolute_torsion_period : bool, optional
        If True, torsion periodicities are made absolute (negative signs removed).
        Default is True.
    NB : str, optional
        Non-bonded interaction mode. Options:
        - 'matrix': Include van der Waals and electrostatic interactions
        Default is 'matrix'.
    fix_terminal : bool, optional
        If True, renames terminal 'OXT' atoms to 'O' for AMBER compatibility.
        Default is True.
    fix_charmm_residues : bool, optional
        If True, converts CHARMM histidine names to AMBER equivalents
        (HSD->HID, HSE->HIE).
        Default is True.
    correct_1_4 : bool, optional
        If True, applies standard AMBER 1-4 scaling (vdW/2, elec/1.2).
        If False, 1-4 interactions are excluded entirely.
        Default is True.
    permitivity : float, optional
        Dielectric constant (relative permittivity) for electrostatic calculations.
        Default is 1.0 (vacuum).

    Returns
    -------
    bond_idxs : torch.Tensor
        Atom indices for all bonds, shape [n_bonds, 2].
        Each row contains [atom_i, atom_j] indices into flattened atom array.
    bond_para : torch.Tensor
        Bond parameters, shape [n_bonds, 2].
        Each row contains [equilibrium_length, force_constant].
    angle_idxs : torch.Tensor
        Atom indices for all angles, shape [n_angles, 3].
        Each row contains [atom_i, atom_j, atom_k] indices.
    angle_para : torch.Tensor
        Angle parameters, shape [n_angles, 2].
        Each row contains [equilibrium_angle_radians, force_constant].
    angle_mask : torch.Tensor
        Sign masks for angle vector calculations, shape [2, n_angles].
        Used to determine vector directions from bond indices.
    ij_jk : torch.Tensor
        Bond indices forming each angle, shape [2, n_angles].
        Maps angles to their constituent bonds.
    torsion_idxs : torch.Tensor
        Atom indices for all torsions, shape [n_torsions, 4].
        Each row contains [atom_i, atom_j, atom_k, atom_l] indices.
    torsion_para : torch.Tensor
        Torsion parameters, shape [n_torsions, 4, max_terms].
        Dimension 1 contains [factor, barrier, phase, period] for each term.
        Multiple Fourier terms supported.
    torsion_mask : torch.Tensor
        Sign masks for torsion vector calculations, shape [3, n_torsions].
        Used to determine vector directions from bond indices.
    ij_jk_kl : torch.Tensor
        Bond indices forming each torsion, shape [3, n_torsions].
        Maps torsions to their constituent bonds.
    vdw_R : torch.Tensor (only if NB='matrix')
        Van der Waals radii for all atom pairs (upper triangular).
        Shape: [N, N] where N = R*M (flattened atoms).
        1-2, 1-3 interactions set to 0; 1-4 optionally scaled.
    vdw_e : torch.Tensor (only if NB='matrix')
        Van der Waals well depths for all atom pairs (upper triangular).
        Shape: [N, N]. 1-2, 1-3 set to 0; 1-4 optionally scaled by 1/2.
    q1q2 : torch.Tensor (only if NB='matrix')
        Products of partial charges for all atom pairs (upper triangular).
        Shape: [N, N]. 1-2, 1-3 set to 0; 1-4 optionally scaled by 1/1.2.
        Includes conversion factors for kcal/mol units.

    Notes
    -----
    This function uses a different data organization than get_convolutions:
    - Atoms are organized by residue in padded arrays
    - Index arrays directly reference atom positions
    - PyTorch gather operations are used instead of convolutions
    - Better suited for variable residue sizes and batched processing

    Topology determination is based on AMBER connectivity parameters, ensuring
    chemically correct bonding patterns for all standard amino acids.

    For non-bonded interactions (when NB='matrix'):
    - Atom pairs separated by 1 bond (1-2) are excluded
    - Atom pairs separated by 2 bonds (1-3) are excluded
    - Atom pairs separated by 3 bonds (1-4) are scaled or excluded based on correct_1_4
    - All other pairs use full non-bonded interactions

    The function handles padded positions (where atom is None) by setting their
    vdW and charge parameters to 0 or NaN, which are then cleaned up.

    Raises
    ------
    Exception
        If dataset shape doesn't match expected [R, M, 3] format.
        If pdb_atom_names shape doesn't match dataset shape.
        If required force field parameters are missing for any atom type.

    Examples
    --------
    >>> import torch
    >>> import numpy as np
    >>> # Padded residue representation: 10 residues, max 20 atoms each
    >>> coords = np.zeros((10, 20, 3))  # Fill with actual coordinates
    >>> atom_info = np.zeros((10, 20, 3), dtype=object)  # Fill with atom/residue names
    >>> results = get_conv_pad_res(coords, atom_info, NB='matrix', correct_1_4=True)
    >>> bond_idxs, bond_para, angle_idxs, angle_para, angle_mask, ij_jk, \
    ...     torsion_idxs, torsion_para, torsion_mask, ij_jk_kl, \
    ...     vdw_R, vdw_e, q1q2 = results

    See Also
    --------
    get_convolutions : Alternative setup using convolution-based approach
    get_amber_parameters : Load AMBER force field parameters
    molearn.loss_functions.torch_protein_energy : Energy calculation using these components
    """

    if len(dataset.shape) != 3:
        raise Exception(f'967 dataset frame here should be of shape [R, M, 3] not {str(dataset.shape)}')
    if dataset.shape != pdb_atom_names.shape:
        raise Exception('969 dataset.shape != pdb_atom_names.shape')

    # get amber parameters
    (amber_atoms, atom_mass, atom_polarizability, bond_force, bond_equil,
    angle_force, angle_equil, torsion_factor, torsion_barrier, torsion_phase,
    torsion_period, improper_factor, improper_barrier, improper_phase,
    improper_period, other_parameters) = get_amber_parameters()

    R, M, D = dataset.shape  # N residues, Max atom per res, dimension D
    N = R*M
    # [R*M, 3], 3 = atom, res, resid
    pdb_atom_names = pdb_atom_names.reshape(-1,3)
    # [R*M, 3], 3 = x, y, z
    dataset = dataset.reshape(-1,3)

    if fix_terminal:  # fix atoms and residues not in amber parameters
        pdb_atom_names[pdb_atom_names[:, 0]=='OXT', 0] = 'O'
    if fix_charmm_residues:
        pdb_atom_names[pdb_atom_names[:, 1]=='HSD', 0] = 'HID'
        pdb_atom_names[pdb_atom_names[:, 1]=='HSE', 0] = 'HIE'

    # pdb atoms -> amber atom names and residues
    padded_atom_names = np.array([[amber_atoms[res][atom],res, resid] if atom is not None else [atom, res, resid] for atom, res, resid in pdb_atom_names])
    # unpadded_atom_names = [[amber_atoms[res][atom],res, resid] for atom, res, resid in pdb_atom_names if atom is not None]
    padded_atom_charges = np.array([other_parameters['charge'][res][atom] if atom is not None else np.nan for atom, res, _ in padded_atom_names])
    if padded_atom_names.shape != dataset.shape:  # just a little check
        raise Exception('996 padded_atom_names!=dataset.shape')
    atom_names = padded_atom_names
    atom_charges = padded_atom_charges
    print('Determining bonds')

    connect = other_parameters['connectivity']
    # connectivity = [[]]*N # careful with mutability
    connectivity = [[] for i in range(N)]
    current_resid = -9999
    current_atoms = []
    for i1, (atom1, res, resid) in enumerate(padded_atom_names):
        if atom1 is None:
            continue
        if resid!= current_resid:
            current_resid = resid
            current_atoms = []
        assert atom1 in connect[res]
        for atom2, i2 in current_atoms:
            if atom2 in connect[res][atom1] and atom1 in connect[res][atom2]:
                connectivity[i1].append(i2)
                connectivity[i2].append(i1)
#   cmat = torch.cdist(dataset, dataset) #[R*M,3 ]-> [R*M, R*M]
#   #1.643 was max bond distance in MurD test, 2.129 was the smallest nonbonded distance
#   #can't say what the best solution is but somewhere in the middle will probably be okay
#   all_bond_mask = (cmat<(1.643+2.1269)/2).triu(diagonal=1) # [R*M,R*M]
#   bond_idxs = all_bond_mask.nonzero() # [B x 2]
#   #name_set = set(atom_names[:,0])
#
#    connectivity = [[] for i in range(N)] # this will keep track of some of the bonds to help work out the angles
#    for i,j in bond_idxs:
#        connectivity[i].append(j)
#        connectivity[j].append(i)
#    ##################### Angles/1-3 #####################
    print('Determining angles')

    bond_idxs_ = []
    angle_idxs = []
    torsion_idxs = []
    bond_14_idxs = []

    bond_para = []
    angle_para = []
    torsion_para_ = []

    for atom1, atom2_list in enumerate(connectivity):
        for atom2 in atom2_list:
            a1, a2 = atom_names[atom1][0], atom_names[atom2][0]
            if atom1 < atom2:  # stops any pair of atoms being selected twice
                bond_idxs_.append([atom1, atom2])
                for b in [(a1, a2), (a2, a1)]:
                    if b in bond_equil:
                        bond_para.append([bond_equil[b], bond_force[b]])
                        break  # break prevents any bond from beind added twice
                else:
                    raise Exception('No associated bond parameter')

            for atom3 in connectivity[atom2]:
                a3 = atom_names[atom3][0]
                if atom3 > atom1:  # each angle will only be counter once
                    angle_idxs.append([atom1, atom2, atom3])
                    for a in [(a1, a2, a3), (a3, a2, a1)]:
                        if a in angle_equil:
                            angle_para.append([angle_equil[a], angle_force[a]])
                            break
                    else:
                        raise Exception('No associated angle parameter')
                if atom3 != atom1:  # don't go back to same atom
                    for atom4 in connectivity[atom3]:
                        if atom4 > atom1 and atom2 != atom4:
                            torsion_idxs.append([atom1, atom2, atom3, atom4])
                            bond_14_idxs.append([atom1, atom4])
                            a4 = atom_names[atom4][0]
                            for t in [(a1, a2, a3, a4),(a4, a3, a2, a1),('X', a2, a3, 'X'), ('X', a3, a2, 'X')]:
                                if t in torsion_barrier:
                                    torsion_para_.append(torch.tensor([
                                            torsion_factor[t],
                                            torsion_barrier[t],
                                            torsion_phase[t],
                                            torsion_period[t]]))
                                    break  # each torsion only counter once
                            else:
                                raise Exception('No associated torsion parameter')

    bond_idxs = torch.as_tensor(bond_idxs_)
    angle_idxs = torch.tensor(angle_idxs)
    torsion_idxs = torch.tensor(torsion_idxs)
    bond_14_idxs = torch.tensor(bond_14_idxs)
    bond_para = torch.tensor(bond_para)
    angle_para = torch.tensor(angle_para)
    max_number_torsion_para = max([tf.shape[1] for tf in torsion_para_])
    torsion_para = torch.zeros(torsion_idxs.shape[0],4,max_number_torsion_para)
    torsion_para[:,0,:] = 1.0
    for i,tf in enumerate(torsion_para_):
        torsion_para[i, :, 0:tf.shape[1]] = tf
    if absolute_torsion_period:
        torsion_para[:, 3, :] = np.abs(torsion_para[:, 3, :])
    
    ###### Gather based potential ######
    # currently for data [B, R*M, 3] or [B, 3, N]
    aij0 = bond_idxs.reshape(-1, 2, 1).eq(angle_idxs[:, (0, 1)].view(-1, 2, 1).permute(2, 1, 0)).all(dim=1)
    aij1 = bond_idxs.reshape(-1, 2, 1).eq(angle_idxs[:, (1, 0)].view(-1, 2, 1).permute(2, 1, 0)).all(dim=1)
    ajk0 = bond_idxs.reshape(-1, 2, 1).eq(angle_idxs[:, (1, 2)].view(-1, 2, 1).permute(2, 1, 0)).all(dim=1)
    ajk1 = bond_idxs.reshape(-1, 2, 1).eq(angle_idxs[:, (2, 1)].view(-1, 2, 1).permute(2, 1, 0)).all(dim=1)
    ij_jk = torch.stack([torch.where((aij0+aij1).T)[1], torch.where((ajk0+ajk1).T)[1]])
    aij_ = aij1.float()-aij0.float()  # sign change needed for loss_function equation
    ajk_ = ajk0.float()-ajk1.float()
    angle_mask = torch.stack([aij_.sum(dim=0), ajk_.sum(dim=0)])

    # following are [N_bonds, N_torsions] arrays comparing if the ij or jk are the same
    ij0 = bond_idxs.reshape(-1, 2, 1).eq(torsion_idxs[:, (0, 1)].view(-1, 2, 1).permute(2, 1, 0)).all(dim=1)
    ij1 = bond_idxs.reshape(-1, 2, 1).eq(torsion_idxs[:, (1, 0)].view(-1, 2, 1).permute(2, 1, 0)).all(dim=1)
    jk0 = bond_idxs.reshape(-1, 2, 1).eq(torsion_idxs[:, (1, 2)].view(-1, 2, 1).permute(2, 1, 0)).all(dim=1)
    jk1 = bond_idxs.reshape(-1, 2, 1).eq(torsion_idxs[:, (2, 1)].view(-1, 2, 1).permute(2, 1, 0)).all(dim=1)
    kl0 = bond_idxs.reshape(-1, 2, 1).eq(torsion_idxs[:, (2, 3)].view(-1, 2, 1).permute(2, 1, 0)).all(dim=1)
    kl1 = bond_idxs.reshape(-1, 2, 1).eq(torsion_idxs[:, (3, 2)].view(-1, 2, 1).permute(2, 1, 0)).all(dim=1)
    ij_jk_kl = torch.stack([torch.where((ij0+ij1).T)[1],
                            torch.where((jk0+jk1).T)[1],
                            torch.where((kl0+kl1).T)[1]])
    ij_ = ij0.float()-ij1.float()
    jk_ = jk0.float()-jk1.float()
    kl_ = kl0.float()-kl1.float()
    torsion_mask = torch.stack([ij_.sum(dim=0), jk_.sum(dim=0), kl_.sum(dim=0)])

    # j-i i->j
    # i-j j->i reverse
    # k-j j->k
    # j-k k->j reverse
    # l-k k->l
    # k-l l->k reverse

    if NB == 'matrix':
        equiv_t = other_parameters['equivalences']
        vdw_para = other_parameters['vdw_potential_well_depth']
        # switch these around so that values point to key
        equiv = {}
        for i in equiv_t.keys():
            j = equiv_t[i]
            for k in j:
                equiv[k] = i
        atom_R = torch.tensor([vdw_para[equiv.get(i,i)][0] if i is not None else np.nan for i, j, k in atom_names])  # radius
        atom_e = torch.tensor([vdw_para[equiv.get(i,i)][1] if i is not None else np.nan for i, j, k in atom_names])  # welldepth
        # cdist is easier to work with than pdist, batch pdist doesn't seem to exist too
        vdw_R = 0.5*torch.cdist(atom_R.view(-1,1), -atom_R.view(-1, 1)).triu(diagonal=1)
        vdw_e = (atom_e.view(1,-1)*atom_e.view(-1, 1)).triu(diagonal=1).sqrt()
        # set 1-2, and 1-3 distances to 0.0
        vdw_R[list(bond_idxs.T)] = 0.0
        vdw_e[list(bond_idxs.T)] = 0.0
        vdw_R[list(angle_idxs[:,(0, 2)].T)] = 0.0
        vdw_e[list(angle_idxs[:,(0, 2)].T)] = 0.0
        if correct_1_4:
            # sum A/R**12 - B/R**6; A = e* (R**12); B = 2*e *(R**6)
            # therefore scale vdw by setting e /= 2.0
            # vdw_R[list(torsion_idxs[:,(0,3)].T)]/=2.0
            vdw_e[list(torsion_idxs[:,(0, 3)].T)] /= 2.0
        else:
            vdw_R[list(torsion_idxs[:,(0, 3)].T)] = 0.0
            vdw_e[list(torsion_idxs[:,(0, 3)].T)] = 0.0
        vdw_R[torch.isnan(vdw_R)] = 0.0
        vdw_e[torch.isnan(vdw_e)] = 0.0

        # partial charges are given as fragments of electron charge.
        # Can convert coulomb energy into kcal/mol by multiplying with 332.05.
        # therofore multiply q by sqrt(332.05)=18.22
        e_ = permitivity  # permittivity
        atom_charges=torch.tensor(atom_charges)
        q1q2 = (atom_charges.view(1,-1)*atom_charges.view(-1, 1)/e_).triu(diagonal=1)  # Aij=bi*bj
        q1q2[list(bond_idxs.T)] = 0.0
        q1q2[list(angle_idxs[:,(0, 2)].T)]=0.0
        if correct_1_4:
            q1q2[list(torsion_idxs[:,(0, 3)].T)]/=1.2
        else:
            q1q2[list(torsion_idxs[:,(0, 3)].T)]=0.0
        # 1-4 are should be included but scaled
        return (bond_idxs, bond_para,
                angle_idxs, angle_para, angle_mask, ij_jk,
                torsion_idxs, torsion_para, torsion_mask, ij_jk_kl,
                vdw_R, vdw_e,
                q1q2)
    return (bond_idxs, bond_para,
            angle_idxs, angle_para, angle_mask, ij_jk,
            torsion_idxs, torsion_para, torsion_mask, ij_jk_kl)


if __name__ == '__main__':

    import sys
    sys.path.insert(0, os.path.abspath('../'))
