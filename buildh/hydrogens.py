#! /usr/bin/env python
# -*- coding: utf-8 -*-

"""
Module to reconstruct hydogens from a group of atoms
"""

import numpy as np

from . import geometry as geo

# Constants.
# From https://en.wikipedia.org/wiki/Carbon%E2%80%93hydrogen_bond
LENGTH_CH_BOND = 1.09  # in Angst
# From https://en.wikipedia.org/wiki/Tetrahedron, tetrahedral angle equals
# arccos(-1/3) ~ 1.9106 rad ~ 109.47 deg.
TETRAHEDRAL_ANGLE = np.arccos(-1/3)


def get_CH(atom, helper1, helper2, helper3):
    """Reconstructs the unique hydrogen of a sp3 carbon.

    Parameters
    ----------
    atom : numpy 1D-array
        Central atom on which we want to reconstruct the hydrogen.
    helper1 : numpy 1D-array
        First neighbor of central atom.
    helper2 : numpy 1D-array
        Second neighbor of central atom.
    helper3 : numpy 1D-array
        Third neighbor of central atom.

    Returns
    -------
    numpy 1D-array
        Coordinates of the rebuilt hydrogen: ([x_H, y_H, z_H]).
    """
    helpers = np.array((helper1, helper2, helper3))
    v2 = np.zeros(3)
    for i in range(len(helpers)):
        v2 = v2 + geo.normalize(helpers[i] - atom)
    v2 = v2 / (len(helpers)) + atom
    unit_vect_H = geo.normalize(atom - v2)
    coor_H = LENGTH_CH_BOND * unit_vect_H + atom
    return coor_H

def get_CH2(atom, helper1, helper2):
    """Reconstructs the 2 hydrogens of a sp3 carbon (methylene group).

    Parameters
    ----------
    atom : numpy 1D-array
        Central atom on which we want to reconstruct hydrogens.
    helper1 : numpy 1D-array
        Heavy atom before central atom.
    helper2 : numpy 1D-array
        Heavy atom after central atom.

    Returns
    -------
    tuple of numpy 1D-arrays
        Coordinates of the two hydrogens:
        ([x_H1, y_H1, z_H1], [x_H2, y_H2, z_H2]).
    """
    # Calculate vectors from atom to helpers
    v1 = geo.normalize(helper1 - atom)
    v2 = geo.normalize(helper2 - atom)
    
    # Find the bisector direction (opposite to the average of the two bonds)
    bisector = geo.normalize(v1 + v2)
    bisector_direction = -bisector  # Point away from helpers
    
    # Find a vector perpendicular to the bisector in the plane of the three atoms
    # This will be our rotation axis
    cross_v = geo.cross_product(v1, v2)
    if np.linalg.norm(cross_v) < 1e-10:
        # Helpers are collinear, need to find an arbitrary perpendicular
        if abs(bisector_direction[0]) < 0.9:
            perp = np.array([1.0, 0.0, 0.0])
        else:
            perp = np.array([0.0, 1.0, 0.0])
        rotation_axis = geo.normalize(geo.cross_product(bisector_direction, perp))
    else:
        # Use the cross product of the two helper vectors as rotation axis
        rotation_axis = geo.normalize(cross_v)
    
    # Calculate the angle to rotate from the bisector to get tetrahedral geometry
    # For tetrahedral geometry, the angle between the bisector and each H should be
    # such that the H-C-helper angle is tetrahedral
    theta = np.arccos(np.cos(TETRAHEDRAL_ANGLE) / np.sqrt(1 + 2*np.dot(v1, v2) + 2*np.cos(TETRAHEDRAL_ANGLE)*np.sqrt((1 + np.dot(v1, v2))/2)))
    
    # For CH2, we need a simpler approach
    # The angle between the bisector and each hydrogen should be such that
    # the H-C-helper angles are tetrahedral
    
    # Calculate the angle between helpers
    helper_angle = geo.calc_angle(helper1, atom, helper2)
    
    # For tetrahedral geometry, if we have angle α between helpers,
    # the angle from bisector to each H is calculated to make H-C-helper = tetrahedral
    theta = np.arccos((np.cos(TETRAHEDRAL_ANGLE) + np.cos(helper_angle/2)) / np.sin(helper_angle/2))
    
    # Create the two hydrogens by rotating the bisector direction
    unit_vect_H1 = geo.apply_rotation(bisector_direction, rotation_axis, theta)
    unit_vect_H2 = geo.apply_rotation(bisector_direction, rotation_axis, -theta)
    
    # Calculate final coordinates
    coor_H1 = LENGTH_CH_BOND * unit_vect_H1 + atom
    coor_H2 = LENGTH_CH_BOND * unit_vect_H2 + atom
    
    return coor_H1, coor_H2


def get_CH3(atom, helper1, helper2):
    """Reconstructs the 3 hydrogens of a sp3 carbon (methyl group).

    Parameters
    ----------
    atom : numpy 1D-array
        Central atom on which we want to reconstruct hydrogens.
    helper1 : numpy 1D-array
        Heavy atom before central atom.
    helper2 : numpy 1D-array
        Heavy atom before helper1 (two atoms away from central atom).

    Returns
    -------
    tuple of numpy 1D-arrays
        Coordinates of the 3 hydrogens:
        ([x_H1, y_H1, z_H1], [x_H2, y_H2, z_H2], [x_H3, y_H3, z_H3]).
    """
    ### Build CH3e.
    theta = TETRAHEDRAL_ANGLE
    # atom->helper1 vector.
    v2 = helper1 - atom
    # atom->helper2 vector.
    v3 = helper2 - atom
    # Rotation axis is perpendicular to the atom/helpers plane.
    #rotation_axis = normalize(np.cross(v3, v2))
    rotation_axis = geo.normalize(geo.cross_product(v3, v2))
    # Rotate v2 by tetrahedral angle. New He will be in the same plane
    # as atom and helpers.
    unit_vect_He = geo.apply_rotation(v2, rotation_axis, theta)
    coor_He = LENGTH_CH_BOND * unit_vect_He + atom
    ### Build CH3r.
    theta = (2/3) * np.pi
    rotation_axis = geo.normalize(helper1 - atom)
    v4 = geo.normalize(coor_He - atom)
    # Now we rotate atom->He bond around atom->helper1 bond by 2pi/3.
    unit_vect_Hr = geo.apply_rotation(v4, rotation_axis, theta)
    coor_Hr = LENGTH_CH_BOND * unit_vect_Hr + atom
    ### Build CH3s.
    theta = -(2/3) * np.pi
    rotation_axis = geo.normalize(helper1 - atom)
    v5 = geo.normalize(coor_He - atom)
    # Last we rotate atom->He bond around atom->helper1 bond by -2pi/3.
    unit_vect_Hs = geo.apply_rotation(v5, rotation_axis, theta)
    coor_Hs = LENGTH_CH_BOND * unit_vect_Hs + atom
    return coor_He, coor_Hr, coor_Hs


def get_CH_double_bond(atom, helper1, helper2):
    """Reconstructs the hydrogen of a sp2 carbon.

    Parameters
    ----------
    atom : numpy 1D-array
        Central atom on which we want to reconstruct the hydrogen.
    helper1 : numpy 1D-array
        Heavy atom before central atom.
    helper2 : numpy 1D-array
        Heavy atom after central atom.

    Returns
    -------
    tuple of numpy 1D-arrays
        Coordinates of the rebuilt hydrogen: ([x_H, y_H, z_H]).
    """
    # calc CCC_angle helper1-atom-helper2 (in rad).
    CCC_angle = geo.calc_angle(helper1, atom, helper2)
    # We want to bisect the C-C-C angle ==> we take half of (2pi-CCC_angle).
    # Factorizing yields: pi - CCC_angle/2.
    theta = np.pi - (CCC_angle / 2)
    # atom->helper1 vector.
    v2 = helper1 - atom
    # atom->helper2 vector.
    v3 = helper2 - atom
    # The rotation axis is orthogonal to the atom/helpers plane.
    #rotation_axis = normalize(np.cross(v2, v3))
    rotation_axis = geo.normalize(geo.cross_product(v2, v3))
    # Reconstruct H by rotating v3 by theta.
    unit_vect_H = geo.apply_rotation(v3, rotation_axis, theta)
    coor_H = LENGTH_CH_BOND * unit_vect_H + atom
    return coor_H
