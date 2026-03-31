import numpy as np
from flwr.common import NDArray, NDArrays
from typing import Tuple

def get_plane_rotation(b1: NDArray, b2: NDArray) -> Tuple[NDArray, NDArray, NDArray]:
    """Find an orthonormal basis for the plane spanned by two vectors, and a rotation
       matrix w.r.t. this basis that aligns the first vector with the second

        Parameters
        ----------
        b1 : NDArray
            Vector to be aligned
        b2 : NDArray
            Reference vector for alignment

        Returns
        -------
        R : NDArray
            Rotation matrix performing alignment w.r.t. the orthonormal basis
        ob1,ob2 : Tuple[NDArray, NDArray]
            Orthonormal basis vectors for Span{b1,b2}
        """
    
    # Perform Gram-Schmidt to get an orthonormal basis for the plane spanned
    # by (b1,b2). We do this via numpy's QR decomposition which has complexity 
    # linear in the vector dimension

    ob1,ob2 = np.linalg.qr(np.array([b1,b2]).T).Q.T
    # Find the coordinates of the spanning set wrt the orthonormal bais
    b1_ob = np.array([(b1 @ ob1), (b1 @ ob2)], dtype=np.float64)
    b2_ob = np.array([(b2 @ ob1), (b2 @ ob2)], dtype=np.float64)

    # Find the angle between the vectors and hence the rotation matrix that aligns
    # b1 to b2 in the plane (wrt the orthonormal basis above)

    #print ("DENOMS", np.sqrt(b1_ob @ b1_ob), np.sqrt(b2_ob @ b2_ob))
    #print ("COORDS", b1_ob, b2_ob)
    cos_angle = (b1_ob @ b2_ob) / (np.sqrt(b1_ob @ b1_ob) * np.sqrt(b2_ob @ b2_ob))
    #print ("COS ANGLE", cos_angle)
    if cos_angle >= 1.0: cos_angle = 1.0
    elif cos_angle <= -1.0: cos_angle = -1.0
    angle: NDArray  = np.arccos(cos_angle)
    #print ("ANGLE", angle)
    Rmat = np.array([
        [cos_angle, -np.sin(angle)],
        [np.sin(angle), cos_angle]
    ], dtype=np.float64) 
    
    # np.arccos gives us the correct angle of rotation, but not necessarily
    # in the right direction since it only returns values in [0,pi]
    # (i.e. R might align b2 to b1 when we need b1 aligned to b2).
    # If the vectors are not aligned, we reverse the direction

    rot_mults = (Rmat @ b1_ob) / b2_ob
    #print ("THRESHOLDING", np.abs(rot_mults[0] - rot_mults[1]))
    if np.abs(rot_mults[0] - rot_mults[1]) > 1e-6:
        angle = -angle
        Rmat = np.array([
            [cos_angle, -np.sin(angle)],
            [np.sin(angle), cos_angle]
        ], dtype=np.float64) 
    
    return Rmat,ob1,ob2
    
def rotate_displacement(b1: NDArray, b2: NDArray, disp: NDArray) -> NDArray:
    """Rotate a displacement vector relative to b1 such that it points in the same
       direction relative to b2. This procedure requires time and space *linear*
       in the vector dimension.

        Parameters
        ----------
        b1 : NDArray
            Initial reference vector for the displacement
        b2 : NDArray
            Reference vector to which b1 will be aligned
        disp : NDArray
            Displacement relative to b1

        Returns
        -------
        rotated_disp : NDArray
            Rotated displacement relative to b2
        """
    cos_angle = (b1 @ b2) / (np.sqrt(b1 @ b1) * np.sqrt(b2 @ b2))
    #print ("COS ANGLE", cos_angle)
    if cos_angle >= 1.0: cos_angle = 1.0
    elif cos_angle <= -1.0: cos_angle = -1.0
    angle: NDArray  = np.arccos(cos_angle)
    #print ("PRIOR ANGLE", angle)
    if angle < 0.15: 
        #print ("skipping near-parallel vectors...")
        return disp

    # Get an orthonormal basis for the (b1,b2) plane and find the aligning rotation 
    # in this plane
    R,ob1,ob2 = get_plane_rotation(b1,b2)

    # Decompose mp_disp into its component in the plane and its orthogonal complement
    plane_ob1: NDArray = (disp @ ob1) * ob1
    plane_ob2: NDArray = (disp @ ob2) * ob2
    plane_component: NDArray = plane_ob1 + plane_ob2
    orthogonal_disp_component =  disp - plane_component
    # Find the coordinates of the plane component wrt the orthonormal bais
    disp_coords = np.array([plane_component @ ob1, plane_component @ ob2])

    # Rotate the plane component
    rot_disp_coords = R @ disp_coords
    # Inject the rotated coordinates back up to the N-dimensional standard basis
    # and add the orthogonal component back in
    full_rotated_disp = orthogonal_disp_component + rot_disp_coords[0] * ob1 + rot_disp_coords[1] * ob2

    # Verify that the rotation preserved the angles correctly.
    cos_angle = (disp @ b1) / (np.sqrt(disp @ disp) * np.sqrt(b1 @ b1))
    #print ("CA DECOMP", (disp @ b1) , np.sqrt(disp @ disp), np.sqrt(b1 @ b1))
    angle_db1  = np.arccos(min(0.999, max(-0.999, cos_angle)))
    #print ("CA", cos_angle,np.arccos(cos_angle))
    cos_angle = (full_rotated_disp @ b2) / (np.sqrt(full_rotated_disp @ full_rotated_disp) * np.sqrt(b2 @ b2))
    #print ("FRD DECOMP", (full_rotated_disp @ b2), np.sqrt(full_rotated_disp @ full_rotated_disp), np.sqrt(b2 @ b2))
    angle_rdb2  = np.arccos(min(0.999, max(-0.999, cos_angle)))
    #print ("CA", cos_angle,np.arccos(cos_angle))
    #print ("FINAL ANGLE", abs(angle_db1 - angle_rdb2))
    assert abs(angle_db1 - angle_rdb2) < 1e-4, "Rotation failed"

    return full_rotated_disp

def ndarrays_rotate_displacement(B1: NDArrays, B2: NDArrays, Disp: NDArrays) -> NDArrays:
    re: NDArrays = []
    for b1,b2,disp in zip(B1,B2,Disp):
        os = b1.shape
        assert b1.shape == os and b2.shape == os and disp.shape == os
        r = rotate_displacement(b1.flatten(), b2.flatten(), disp.flatten())
        re.append(r.reshape(os))
    return re