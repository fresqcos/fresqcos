"""Module to calculate AO phase variance (to complete)
"""

from fresqcos.channels.atmosphere import Atmosphere
from fresqcos.telescopes import Transmitter, Receiver
from fresqcos.channels.stations import TransmitterStation, ReceiverStation

import math
import numpy as np 
from aotools import * 
from scipy.special import jv
from numpy.typing import NDArray

IntArray = NDArray[np.int_]
FloatArray = NDArray[np.float64]


#AO error budget (functions for now - put in class later)

def turbulent_phase_variance(rx_station,atmosphere,sum=False,zenith_angle=0,j_min=2,nb_rep=300):  
    fac_elevation = np.round(1/np.cos(np.deg2rad(zenith_angle)),3)
    
    dh = atmosphere.cn2_altitudes[1:] -  atmosphere.cn2_altitudes[:-1]
    cn2dh = atmosphere.cn2_profile(atmosphere.cn2_altitudes)[:-1] * dh * fac_elevation
    profil_h = atmosphere.cn2_altitudes[:-1] * fac_elevation
    
    z1,z2 = np.inf,np.inf
    dr,dtheta = relative_position(np.array([0,0]),np.array([0,0]),profil_h,0, np.copy(cn2dh)*0, np.copy(cn2dh)*0)

  #  var_ai = (Matrices_spatio_temporal_covar_fast_exact(rx_station.receiver._telescope_diam, 2*np.pi/rx_station.receiver._wavelength, atmosphere._outer_scale, profil_h, cn2dh, nb_rep, dr, dtheta, z1, z2,cov=True, diag=True,Phase=True, nech=3_000))[1:]
    
    var_ai = phase_variance_diag_fast(
    rx_station.receiver._telescope_diam, 2*np.pi/rx_station.receiver._wavelength, atmosphere._outer_scale, profil_h, cn2dh,
    nb_rep, z1,
    j_min=j_min,
    nech=5000,
    per_layer=False)
    
    if sum:
        return np.sum(var_ai)
    
    return var_ai

def fitting_error(rx_station,atmosphere,jmax_OA,sum=False,zenith_angle=0,nb_rep=300):  
    j_min = jmax_OA + 1
    fac_elevation = np.round(1/np.cos(np.deg2rad(zenith_angle)),3)  
    dh = atmosphere.cn2_altitudes[1:] -  atmosphere.cn2_altitudes[:-1]
    cn2dh = atmosphere.cn2_profile(atmosphere.cn2_altitudes)[:-1] * dh * fac_elevation
    profil_h = atmosphere.cn2_altitudes[:-1] * fac_elevation
    
    z1,z2 = np.inf,np.inf
    dr,dtheta = relative_position(np.array([0,0]),np.array([0,0]),profil_h,0, np.copy(cn2dh)*0, np.copy(cn2dh)*0)

  #  var_ai = (Matrices_spatio_temporal_covar_fast_exact(rx_station.receiver._telescope_diam, 2*np.pi/rx_station.receiver._wavelength, atmosphere._outer_scale, profil_h, cn2dh, nb_rep, dr, dtheta, z1, z2,cov=True, diag=True,Phase=True, nech=3_000))[1:]
    
    var_ai = phase_variance_diag_fast(
    rx_station.receiver._telescope_diam, 2*np.pi/rx_station.receiver._wavelength, atmosphere._outer_scale, profil_h, cn2dh,
    nb_rep, z1,
    j_min=j_min,
    nech=5000,
    per_layer=False)
    
    if sum:
        return np.sum(var_ai)
    
    return var_ai

def temporal_error(NOA_corr,DOGS,wind,delay):
    pass

def anisoplanatic_error(NOA_corr,DOGS,angle):
    pass

def measurement_error(NOA_corr,DOGS,angle):
    pass


#Utils 
def cartesian_to_cylindrical(pos1,pos2):
    r = np.sqrt((pos2[:,0]-pos1[:,0])**2+(pos2[:,1]-pos1[:,1])**2)
    return r,np.arctan2(pos2[:,1]-pos1[:,1],pos2[:,0]-pos1[:,0])
            
def relative_position(pos1_angular,pos2_angular,profil_h,Delta_t,wind_dir,wind_vector):
    coords_1 = profil_h.reshape((len(profil_h),1))*np.multiply(np.ones((len(profil_h),2)),pos1_angular) 
    coords_2 = profil_h.reshape((len(profil_h),1))*np.multiply(np.ones((len(profil_h),2)),pos2_angular) 
    
    wind_x = wind_vector * np.cos(wind_dir*np.pi/180)
    wind_y = wind_vector * np.sin(wind_dir*np.pi/180)
    coords_2[:,0] -= wind_x *Delta_t
    coords_2[:,1] -= wind_y *Delta_t
    
    Coords_cyl = cartesian_to_cylindrical(coords_1,coords_2)
    dz = Coords_cyl[0]
    theta= Coords_cyl[1]
    
    return dz,theta

def S1_orientation(j1,j2,m1,m2,theta):
    if m2==0 :
        if m1==0:
            return np.ones(len(theta))
        elif (j1%2)==0:
            return np.sqrt(2)*np.cos(m1*theta)
        elif (j1%2)==1:
            return np.sqrt(2)*np.sin(m1*theta)
    else :
        if (j2%2)==0:
            if m1==0:
                A = np.sqrt(2)*(-1)**float(m2) * np.cos(m2*theta)
                return A
            elif (j1%2)==0:
                A = (-1)**float(m2) * np.cos((m2+m1)*theta)
                return A
            elif (j1%2)==1:
                A = (-1)**float(m2) * np.sin((m2+m1)*theta)
                return A
        elif (j2%2)==1:
            if m1==0:
                A =np.sqrt(2)*(-1)**float(m2) * np.sin(m2*theta)
                return A
            elif (j1%2)==0:
                A = (-1)**float(m2) * np.sin((m2+m1)*theta)
                return A
            elif (j1%2)==1:
                A = (-1)**float(m2+1.) * np.cos((m2+m1)*theta)
                return A

def S2_orientation(j1,j2,m1,m2,theta):
    if (m1-m2)%2==1:
        s=np.sign(m1-m2)*np.ones(len(theta))
    else :
        s=1 *np.ones(len(theta))   
    if m2==0 :
        return 0*np.ones(len(theta))
    else :
        if (j2%2)==0:
            if m1==0:
                return 0*np.ones(len(theta))
            elif (j1%2)==0:
                A = s * np.cos((m1-m2)*theta)
                return A
            elif (j1%2)==1:
                A = s * np.sin((m1-m2)*theta)
                return A
        elif (j2%2)==1:
            if m1==0:
                return 0*np.ones(len(theta))
            elif (j1%2)==0:
                A = -s * np.sin((m1-m2)*theta)
                return  A
            elif (j1%2)==1:
                A = s * np.cos((m1-m2)*theta)
                return A
            
def fresnel2(z,k,rayon,k0):
    A =np.cos(z*(k/rayon)**2/(2*k0))**2
   # A = np.ones((len(k),len(z))) 
    B = np.sin(z*(k/rayon)**2/(2*k0))**2
    C = np.sin(z*(k/rayon)**2/(2*k0))*np.cos(z*(k/rayon)**2/(2*k0))
    return A,B,C

def zernIndex_array(j):
    """
    Find the [n,m] list giving the radial order n and azimuthal order
    of the Zernike polynomial of Noll index j.

    Parameters:
        j (int): The Noll index for Zernike polynomials

    Returns:
        list: n, m values
    """
    n=((-1.+np.sqrt(8*(j-1)+1))/2.).astype(int)
    p = (j-(n*(n+1))/2.)
    k = n%2
    m_temp = ((p+k)/2.).astype(int)*2 - k

    s = np.where(m_temp!=0,1,0)
    ss= np.where(j%2!=0,-1,1)

    m = np.where(m_temp!=0,m_temp*ss*s,m_temp)
    return [n, m]

# ----------------------------
# Caching of Zernike maps & Jn(k)
# ----------------------------
class _CovarCache:
    """
    Cache for Zernike-related index maps and J_n(k) table.
    Reused across calls when nb and k-grid are unchanged.
    """
    def __init__(self):
        self._nb_key = None
        self._k_key = None
        self._n = None
        self._m = None
        self._n_orders = None
        self._n1_rows = None
        self._n2_rows = None
        self._mplus_rows = None
        self._mdiff_rows = None
        self._mplus_orders = None
        self._mminus_orders = None
        self._Jn_k = None

    @staticmethod
    def _k_fingerprint(k: np.ndarray):
        # Simple fingerprint; adjust if you vary endpoint spacing with same len
        return (float(k[0]), float(k[-1]), int(k.size))

    def prepare(self, n: np.ndarray, m: np.ndarray, k: np.ndarray):
        nb = int(n.size)
        k_key = self._k_fingerprint(k)

        if self._nb_key == nb and self._k_key == k_key:
            return  # cache valid

        # Build Zernike maps
        n1 = n[:, None]
        n2 = n[None, :]
        m1 = m[:, None]
        m2 = m[None, :]

        n_orders = np.unique(n + 1)
        n_to_row = {v: i for i, v in enumerate(n_orders)}
        n1_rows = np.vectorize(n_to_row.__getitem__)(n1 + 1)
        n2_rows = np.vectorize(n_to_row.__getitem__)(n2 + 1)

        mplus_orders  = np.unique(m1 + m2)                  # signed
        mminus_orders = np.unique(np.abs(m1 - m2))          # nonnegative
        mp_to_row = {v: i for i, v in enumerate(mplus_orders)}
        mm_to_row = {v: i for i, v in enumerate(mminus_orders)}
        mplus_rows = np.vectorize(mp_to_row.__getitem__)(m1 + m2)
        mdiff_rows = np.vectorize(mm_to_row.__getitem__)(np.abs(m1 - m2))

        # J_n(k) table (independent of z)
        Jn_k = jv(n_orders[:, None], k[None, :])

        # Commit
        self._nb_key = nb
        self._k_key  = k_key
        self._n = n
        self._m = m
        self._n_orders = n_orders
        self._n1_rows = n1_rows
        self._n2_rows = n2_rows
        self._mplus_rows = mplus_rows
        self._mdiff_rows = mdiff_rows
        self._mplus_orders = mplus_orders
        self._mminus_orders = mminus_orders
        self._Jn_k = Jn_k

    # Accessors
    @property
    def n_orders(self): return self._n_orders
    @property
    def n1_rows(self): return self._n1_rows
    @property
    def n2_rows(self): return self._n2_rows
    @property
    def mplus_rows(self): return self._mplus_rows
    @property
    def mdiff_rows(self): return self._mdiff_rows
    @property
    def mplus_orders(self): return self._mplus_orders
    @property
    def mminus_orders(self): return self._mminus_orders
    @property
    def Jn_k(self): return self._Jn_k

# Global cache instance (you can also pass your own)
_COVAR_CACHE = _CovarCache()

def _Matrices_spatio_temporal_covar_diag(
    dpup, k0, L0, profil_h, cn2dh, nb, dr, dtheta, z1, z2,
    cov=False, Phase=False,nech=10_000, chunk_size=None,
    cache=None
):
    """
    Compute only the diagonal Zernike covariance terms.

    Returns
    -------
    cov=False:
        F_h_1, F_h_2, F_h_3 : (nb, Z)

    cov=True:
        AIAJ, BIBJ, AIBJ : (nb,)
    """

    # ---- Zernike indices ----
    j_idx = np.arange(1, nb + 1)
    n, m = zernIndex_array(j_idx)

    # ---- Frequency grid ----
    fy = np.logspace(-4, 3, num=nech)
    k_full = 2.0 * np.pi * fy

    dk_full = np.roll(k_full, -1) - k_full

    k = k_full[:-1]
    dk = dk_full[:-1]

    K = k.size

    # ---- Atmospheric layers ----
    zmax = min(z1, z2)
    zmask = np.asarray(profil_h) < zmax

    zz = np.asarray(profil_h)[zmask]
    cn2 = np.asarray(cn2dh)[zmask]

    Z = zz.size

    if Z == 0:
        shape = (nb,) if cov else (nb, 0)
        return tuple(np.zeros(shape) for _ in range(3))

    # ---- Geometry ----
    dr = np.asarray(dr).reshape(-1)
    dtheta = np.asarray(dtheta).reshape(-1)

    if dr.size != Z or dtheta.size != Z:
        raise ValueError(
            "dr and dtheta must have length Z."
        )

    r = dpup / 2.0

    # ---- Cache ----
    cache = _COVAR_CACHE if cache is None else cache
    cache.prepare(n, m, k)

    n_orders = cache.n_orders
    Jn_k = cache.Jn_k

    n_to_row = {
        int(order): i
        for i, order in enumerate(n_orders)
    }

    n_rows = np.array([
        n_to_row[int(ni + 1)]
        for ni in n
    ])

    # ---- Diagonal pair coefficients ----
    # n1 = n2 = n, m1 = m2 = m

    exp_half = n - m

    sign = (-1.0) ** exp_half

    pair_i = (
        5.20
        * (n + 1)
        * sign
        * k0**2
    )

    # ---- Orientation factors ----
    S1 = np.empty((nb, Z))
    S2 = np.empty((nb, Z))

    for i in range(nb):

        try:
            s1 = S1_orientation(
                i + 1, i + 1,
                m[i], m[i],
                dtheta, dr
            )
        except TypeError:
            s1 = S1_orientation(
                i + 1, i + 1,
                m[i], m[i],
                dtheta
            )

        try:
            s2 = S2_orientation(
                i + 1, i + 1,
                m[i], m[i],
                dtheta, dr
            )
        except TypeError:
            s2 = S2_orientation(
                i + 1, i + 1,
                m[i], m[i],
                dtheta
            )

        S1[i] = np.asarray(s1).reshape(-1)
        S2[i] = np.asarray(s2).reshape(-1)

    # ---- Outputs ----
    F_h_1 = np.zeros((nb, Z))
    F_h_2 = np.zeros((nb, Z))
    F_h_3 = np.zeros((nb, Z))

    # ---- Chunking ----
    if chunk_size is None or chunk_size <= 0 or chunk_size >= K:
        chunk_size = K

    denom_K = k * (L0 / (2.0 * np.pi))
    k_pow_K = k ** (-14.0 / 3.0)

    # ---- Main calculation ----
    with np.errstate(
        over='ignore',
        under='ignore',
        divide='ignore',
        invalid='ignore'
    ):

        for iz in range(Z):

            r1 = r * (1.0 - zz[iz] / z1)
            r2 = r * (1.0 - zz[iz] / z2)

            om = r2 / r1

            kolmo_K = (
                1.0 + (r1 / denom_K)**2
            ) ** (-11.0 / 6.0)

            wk_K = k_pow_K * kolmo_K * dk

            pair_r15 = pair_i * r1**(5.0 / 3.0)

            acc1 = np.zeros(nb)
            acc2 = np.zeros(nb)
            acc3 = np.zeros(nb)

            for start in range(0, K, chunk_size):

                stop = min(start + chunk_size, K)
                sl = slice(start, stop)

                k_c = k[sl]
                wk_c = wk_K[sl]

                # Radial Bessel functions
                Jn1 = Jn_k[n_rows, sl]

                Jn2 = jv(
                    (n + 1)[:, None],
                    (om * k_c)[None, :]
                )

                # Angular Bessel functions
                # m1 + m2 = 2m
                # |m1 - m2| = 0

                arg_m = k_c * dr[iz] / r1

                Jmp = jv(
                    (2 * m)[:, None],
                    arg_m[None, :]
                )

                Jmm = jv(0, arg_m)

                # Angular factor
                ang = (
                    S1[:, iz, None] * Jmp
                    + S2[:, iz, None] * Jmm[None, :]
                ) / om

                # Core integrand (nb, Kc)
                core = (
                    pair_r15[:, None]
                    * ang
                    * Jn1
                    * Jn2
                    * wk_c[None, :]
                )

                # Fresnel terms
                f1, f2, f3 = fresnel2(
                    zz[iz],
                    k_c,
                    r1,
                    k0
                )

                # Integrate over frequency
                acc1 += np.sum(
                    core * f1[None, :],
                    axis=1
                )

                acc2 += np.sum(
                    core * f2[None, :],
                    axis=1
                )

                acc3 += np.sum(
                    core * f3[None, :],
                    axis=1
                )

            F_h_1[:, iz] = acc1
            F_h_2[:, iz] = acc2
            F_h_3[:, iz] = acc3

    # ---- Return ----
    if cov:

        AIAJ = F_h_1 @ cn2
        BIBJ = F_h_2 @ cn2
        AIBJ = F_h_3 @ cn2
        
        if Phase:
            return AIAJ

        return AIAJ, BIBJ, AIBJ

    return F_h_1, F_h_2, F_h_3


def Matrices_spatio_temporal_covar_fast_exact(
    dpup, k0, L0, profil_h, cn2dh, nb, dr, dtheta, z1, z2,
    cov=False, diag=False, Phase=False, nech=10_000,
    chunk_size=None,           # e.g., 4096 or 8192 to limit memory; None = all K
    symmetrize=False,          # enforce (i,j) symmetry after integration
    cache: _CovarCache = None  # pass a cache to reuse across calls; defaults to global
):
    """
    Fast, vectorized computation matching the original algebra and (K,Z) orientation.

    - Computes the full matrix (diag=False). No Python loops over (i,j).
    - dr and dtheta are per-layer vectors (length Z), used in S1/S2 and in the angular Bessel argument.
    - Fresnel arrays are kept in (K,Z) (like your baseline).
    - Identical dk handling to legacy (roll then trim).
    - Optional chunking over K to control memory footprint.
    - Optional symmetrization to remove tiny antisymmetric numerical noise.

    Parameters
    ----------
    dpup : float           Pupil diameter.
    k0   : float           Optical wavenumber (2*pi/lambda).
    L0   : float           Outer scale.
    profil_h : array (H,) Altitude grid.
    cn2dh    : array (H,) Cn^2 profile times layer thickness (dh).
    nb   : int             Number of Zernike modes (j=1..nb).
    dr   : array-like (Z,) Per-layer separation magnitude.
    dtheta : array-like (Z,) Per-layer orientation angle.
    z1, z2 : float         Path distances (e.g., uplink/downlink).
    cov : bool             If True, returns cn2-weighted covariances (nb,nb). Else kernels per layer.
    diag : bool            Kept for API compatibility (this computes full matrix).
    nech : int             Number of log-spaced frequency samples.
    chunk_size : int|None  If set, integrates in chunks over K to reduce peak memory.
    symmetrize : bool      If True, symmetrizes outputs (and covariances).
    cache : _CovarCache    Optional cache object for reuse of Jn(k) and index maps.

    Returns
    -------
    If cov == False:
        F_h_1, F_h_2, F_h_3 : arrays (nb+1, nb+1, Z)
    If cov == True:
        AIAJ, BIBJ, AIBJ    : arrays (nb, nb)
    """
    if diag:
        return _Matrices_spatio_temporal_covar_diag(dpup=dpup, k0=k0, L0=L0,profil_h=profil_h, cn2dh=cn2dh, nb=nb, dr=dr, dtheta=dtheta,
        z1=z1,
        z2=z2,
        cov=cov,Phase=Phase,
        nech=nech,
        chunk_size=chunk_size,
        cache=cache)

    # ---- Zernike indices (j=1..nb) ----
    j_idx = np.arange(1, nb + 1)
    n, m = zernIndex_array(j_idx)   # (nb,), ints
    n1 = n[:, None]                 # (nb,1)
    n2 = n[None, :]                 # (1,nb)
    m1 = m[:, None]                 # (nb,1)
    m2 = m[None, :]                 # (1,nb)

    # ---- Frequency grid and spacing (bit-for-bit like baseline) ----
    fy = np.logspace(-4, 3, num=nech)
    k_full = 2.0 * np.pi * fy
    dk_full = np.roll(k_full, -1) - k_full
    k = k_full[:-1]    # (K,)
    dk = dk_full[:-1]  # (K,)
    K = k.size

    # ---- Layers up to min(z1,z2) ----
    zmax = min(z1, z2)
    zmask = profil_h < zmax
    zz = profil_h[zmask]          # (Z,)
    cn2 = cn2dh[zmask]            # (Z,)
    Z = zz.size
    if Z == 0:
        if cov:
            return (np.zeros((nb, nb)),) * 3
        shape0 = (nb + 1, nb + 1, 0)
        return np.zeros(shape0), np.zeros(shape0), np.zeros(shape0)

    # ---- Validate dr, dtheta per layer ----
    dr = np.asarray(dr).reshape(-1)
    dtheta = np.asarray(dtheta).reshape(-1)
    if dr.size != Z or dtheta.size != Z:
        raise ValueError("dr and dtheta must be vectors of length equal to the number of selected layers Z.")

    # ---- Caching prep ----
    cache = _COVAR_CACHE if cache is None else cache
    cache.prepare(n, m, k)
    n_orders = cache.n_orders
    n1_rows  = cache.n1_rows
    n2_rows  = cache.n2_rows
    mplus_rows  = cache.mplus_rows
    mdiff_rows  = cache.mdiff_rows
    m_plus_orders  = cache.mplus_orders
    m_minus_orders = cache.mminus_orders
    Jn_k = cache.Jn_k   # (Nn, K)

    # ---- Geometry in (K,Z) like your original ----
    KZ_shape = (K, Z)
    k_KZ  = np.broadcast_to(k[:, None], KZ_shape)      # (K,Z)
    zz_KZ = np.broadcast_to(zz[None, :], KZ_shape)     # (K,Z)

    r = dpup / 2.0
    r1_KZ = r * (1.0 - zz_KZ / z1)                     # (K,Z)
    r2_KZ = r * (1.0 - zz_KZ / z2)                     # (K,Z)
    omega_KZ = r2_KZ / r1_KZ                           # (K,Z)

    # ---- Fresnel planes in (K,Z) (your fresnel2 returns Nk,Nz) ----
    # Guard warnings from extreme values
    with np.errstate(over='ignore', under='ignore', divide='ignore', invalid='ignore'):
        f1_KZ, f2_KZ, f3_KZ = fresnel2(zz_KZ, k_KZ, r1_KZ, k0)  # each (K,Z)

    # ---- Precompute constant pair coefficient (i,j only) ----
    # coef = 5.20*sqrt((n1+1)(n2+1)) * (-1)^((n1+n2-m1-m2)/2) * (k0**2), and multiply r1^(5/3) later
    exp_half = (n1 + n2 - m1 - m2) // 2       # integer
    sign = (-1.0) ** exp_half                 # (nb,nb), ±1
    pair_ij = 5.20 * np.sqrt((n1 + 1) * (n2 + 1)) * sign * (k0 ** 2)   # (nb,nb)

    # ---- Orientation S1,S2 per layer (nb,nb,Z) ----
    # Your functions may accept (.., dtheta_z, dr_z) or only (.., dtheta_z)
    S1 = np.empty((nb, nb, Z), dtype=float)
    S2 = np.empty((nb, nb, Z), dtype=float)
    for i in range(nb):
      #  if i%20==0 : print(i)
        mi = m[i]
        for j2 in range(nb):
            mj = m[j2]
            # Try (.., dtheta, dr) then fallback to (.., dtheta)
            try:
                s1_vec = S1_orientation(i + 1, j2 + 1, mi, mj, dtheta, dr)
            except TypeError:
                s1_vec = S1_orientation(i + 1, j2 + 1, mi, mj, dtheta)
            try:
                s2_vec = S2_orientation(i + 1, j2 + 1, mi, mj, dtheta, dr)
            except TypeError:
                s2_vec = S2_orientation(i + 1, j2 + 1, mi, mj, dtheta)
            s1_vec = np.asarray(s1_vec).reshape(-1)
            s2_vec = np.asarray(s2_vec).reshape(-1)
            if s1_vec.size != Z or s2_vec.size != Z:
                raise ValueError("S1_orientation/S2_orientation must return vectors of length Z.")
            S1[i, j2, :] = s1_vec
            S2[i, j2, :] = s2_vec

    # ---- Outputs ----
    F_h_1 = np.zeros((nb + 1, nb + 1, Z), dtype=float)
    F_h_2 = np.zeros((nb + 1, nb + 1, Z), dtype=float)
    F_h_3 = np.zeros((nb + 1, nb + 1, Z), dtype=float)

    # ---- Chunking setup ----
    if chunk_size is None or chunk_size <= 0 or chunk_size >= K:
        chunk_size = K

    # ---- Main loop over layers; inner over K-chunks ----
    with np.errstate(over='ignore', under='ignore', divide='ignore', invalid='ignore'):
        denom_K = k * (L0 / (2.0 * np.pi))  # (K,)
        k_pow_K = k ** (-14.0 / 3.0)        # (K,)

        for iz in range(Z):
            r1 = r * (1.0 - zz[iz] / z1)            # scalar
            r2 = r * (1.0 - zz[iz] / z2)            # scalar
            om = r2 / r1                             # scalar

            # Per-k weight for this layer (same as your algebra)
            kolmo_K = (1.0 + (r1 / denom_K) ** 2.0) ** (-11.0 / 6.0)  # (K,)
            wk_K = k_pow_K * kolmo_K * dk                             # (K,)

            # Prefactors independent of k
            pair_r15 = pair_ij * (r1 ** (5.0 / 3.0))                  # (nb,nb)

            # Per-layer orientation matrices (nb,nb) -> expand per-chunk
            S1_ij = S1[:, :, iz]
            S2_ij = S2[:, :, iz]

            acc1 = np.zeros((nb, nb), dtype=float)
            acc2 = np.zeros((nb, nb), dtype=float)
            acc3 = np.zeros((nb, nb), dtype=float)

            for start in range(0, K, chunk_size):
                stop = min(start + chunk_size, K)
                sl = slice(start, stop)

                k_c = k[sl]                  # (Kc,)
                wk_c = wk_K[sl]              # (Kc,)

                # J_{n1+1}(k): gather from cache (nb,nb,Kc)
                Jn1_ijK = Jn_k[n1_rows, sl]

                # J_{n2+1}(omega*k): build per chunk, gather by n2_rows
                arg_n2_K = om * k_c                       # (Kc,)
                Jn2_K = jv(n_orders[:, None], arg_n2_K[None, :])  # (Nn, Kc)
                Jn2_ijK = Jn2_K[n2_rows, :]               # (nb,nb,Kc)

                # Angular Bessel: m1+m2 and |m1-m2| with per-layer dr[iz]
                arg_m_K = (k_c * dr[iz]) / r1             # (Kc,)
                Jmplus_K  = jv(m_plus_orders[:, None],  arg_m_K[None, :])   # (Nm+, Kc)
                Jmminus_K = jv(m_minus_orders[:, None], arg_m_K[None, :])   # (Nm-, Kc)
                Jmp_ijK = Jmplus_K[mplus_rows, :]         # (nb,nb,Kc)
                Jmm_ijK = Jmminus_K[mdiff_rows, :]        # (nb,nb,Kc)

                # Orientation-weighted angular factor (nb,nb,Kc)
                ang_ijK = (S1_ij[:, :, None] * Jmp_ijK + S2_ij[:, :, None] * Jmm_ijK) / om

                # Core (nb,nb,Kc)
                core_ijK = (pair_r15[:, :, None]
                            * ang_ijK
                            * Jn1_ijK
                            * Jn2_ijK
                            * wk_c[None, None, :])

                # Fresnel planes for this (chunk, layer)
                # fresnel2 returns (Kc, Nz) with Nz=1 when we pass (Kc,1). To avoid an extra call,
                # we use the precomputed full f?_KZ and slice the column iz:
                f1_c = f1_KZ[sl, iz]  # (Kc,)
                f2_c = f2_KZ[sl, iz]
                f3_c = f3_KZ[sl, iz]

                # Integrate over k (axis=2)
                acc1 += np.sum(core_ijK * f1_c[None, None, :], axis=2)
                acc2 += np.sum(core_ijK * f2_c[None, None, :], axis=2)
                acc3 += np.sum(core_ijK * f3_c[None, None, :], axis=2)

            # Store layer result
            F_h_1[:nb, :nb, iz] = acc1
            F_h_2[:nb, :nb, iz] = acc2
            F_h_3[:nb, :nb, iz] = acc3

    # ---- Optional symmetrization ----
    if symmetrize:
        # Symmetrize per layer
        for iz in range(Z):
            A = F_h_1[:nb, :nb, iz]
            B = F_h_2[:nb, :nb, iz]
            C = F_h_3[:nb, :nb, iz]
            F_h_1[:nb, :nb, iz] = 0.5 * (A + A.T)
            F_h_2[:nb, :nb, iz] = 0.5 * (B + B.T)
            F_h_3[:nb, :nb, iz] = 0.5 * (C + C.T)

    # ---- Return covariances or kernels ----
    if cov:
        AIAJ = np.tensordot(F_h_1[:nb, :nb, :], cn2, axes=([2], [0]))
        BIBJ = np.tensordot(F_h_2[:nb, :nb, :], cn2, axes=([2], [0]))
        AIBJ = np.tensordot(F_h_3[:nb, :nb, :], cn2, axes=([2], [0]))
        if symmetrize:
            AIAJ = 0.5 * (AIAJ + AIAJ.T)
            BIBJ = 0.5 * (BIBJ + BIBJ.T)
            AIBJ = 0.5 * (AIBJ + AIBJ.T)
        if Phase:
            return AIAJ
        else:
            return AIAJ, BIBJ, AIBJ
    else:
        if Phase:
            return F_h_1 
        else:
            return F_h_1, F_h_2, F_h_3
    

def Full_calculation_aniso(pos1_angular,pos2_angular,z1,z2,profil_h,nb,dpup,k0,L0,Delta_t=0,nech=3000):
    dr,dtheta = relative_position(pos1_angular,pos1_angular,profil_h,Delta_t,profil_h*0,profil_h*0)
    
    #Autocovariances
    AIAJ0, BIBJ0, AIBJ0 = Matrices_spatio_temporal_covar_fast_exact(
    dpup, k0, L0, profil_h, profil_h*0, nb,
    dr=dr, dtheta=dtheta,
    z1=z1, z2=z1,
    cov=False,
    nech=nech,
    chunk_size=2048,   # good default for large K
    symmetrize=False    # optional
    )
    
    #Angular Covariances
    dr,dtheta = relative_position(pos1_angular,pos2_angular,profil_h,Delta_t,profil_h*0,profil_h*0)
    AIAJA, BIBJA, AIBJA = Matrices_spatio_temporal_covar_fast_exact(
    dpup, k0, L0, profil_h, profil_h*0, nb,
    dr=dr, dtheta=dtheta,
    z1=z1, z2=z2,
    cov=False,
    nech=nech,
    chunk_size=2048,   # good default for large K
    symmetrize=False    # optional
    )   
    
    return np.array([AIAJ0[:-1,:-1,:], BIBJ0[:-1,:-1,:], AIBJ0[:-1,:-1,:],AIAJA[:-1,:-1,:], BIBJA[:-1,:-1,:], AIBJA[:-1,:-1,:]])



def phase_variance_diag_fast(
    dpup, k0, L0, profil_h, cn2dh,
    nb, z1,
    j_min=2, j_max=None,
    nech=3000,
    per_layer=False
):
    """
    Fast calculation of diagonal Zernike phase variances.

    Assumptions
    -----------
    - Zero angular separation (dr = 0)
    - Autocovariance (z1 = z2)
    - Isotropic von Karman turbulence
    - Same Fresnel filtering as the original covariance code

    Parameters
    ----------
    dpup : float
        Pupil diameter [m].
    k0 : float
        Optical wavenumber [rad/m].
    L0 : float
        Turbulence outer scale [m].
    profil_h : array
        Atmospheric layer altitudes [m].
    cn2dh : array
        Integrated Cn2 per layer.
    nb : int
        Maximum Noll index.
    z1 : float
        Propagation distance [m].
    j_min : int
        First Noll index (inclusive).
    j_max : int or None
        Last Noll index (inclusive).
        Defaults to nb.
    nech : int
        Number of frequency samples.
    per_layer : bool
        If True, return the contribution of each atmospheric layer.

    Returns
    -------
    per_layer=False:
        modal_variances : (N,)

    per_layer=True:
        modal_variances : (N, Z)

    where N = j_max - j_min + 1.

    Variances are in rad^2.
    """

    # --------------------------------------------------
    # 1. Select Zernike modes
    # --------------------------------------------------

    if j_max is None:
        j_max = nb

    if not (1 <= j_min <= j_max <= nb):
        raise ValueError(
            "Require 1 <= j_min <= j_max <= nb."
        )

    j_idx = np.arange(j_min, j_max + 1)

    n, m = zernIndex_array(j_idx)

    # Unique radial orders
    n_unique, inverse = np.unique(
        n, return_inverse=True
    )

    # --------------------------------------------------
    # 2. Atmospheric layers
    # --------------------------------------------------

    profil_h = np.asarray(profil_h)
    cn2dh = np.asarray(cn2dh)

    mask = profil_h < z1

    zz = profil_h[mask]
    cn2 = cn2dh[mask]

    Z = len(zz)

    if Z == 0:
        if per_layer:
            return np.zeros((len(j_idx), 0))
        return np.zeros(len(j_idx))

    # --------------------------------------------------
    # 3. Frequency grid
    # --------------------------------------------------

    fy = np.logspace(-4, 3, num=nech)

    k_full = 2.0 * np.pi * fy

    k = k_full[:-1]
    dk = np.diff(k_full)

    # --------------------------------------------------
    # 4. Precompute radial Bessel functions
    # --------------------------------------------------

    # Only one calculation per radial order

    Jn2 = jv(
        (n_unique + 1)[:, None],
        k[None, :]
    )**2

    # Shape: (N_unique, K)

    # --------------------------------------------------
    # 5. Frequency-dependent factors
    # --------------------------------------------------

    k_pow = k**(-14.0 / 3.0)

    denom = k * L0 / (2.0 * np.pi)

    r = dpup / 2.0

    # --------------------------------------------------
    # 6. Integrate over atmospheric layers
    # --------------------------------------------------

    if per_layer:
        var_n = np.zeros((len(n_unique), Z))
    else:
        var_n = np.zeros(len(n_unique))

    for iz, h in enumerate(zz):

        # Pupil radius at layer altitude
        r1 = r * (1.0 - h / z1)

        # von Karman spectrum
        kolmo = (
            1.0 + (r1 / denom)**2
        )**(-11.0 / 6.0)

        # Fresnel phase filter
        fresnel = np.cos(
            h * (k / r1)**2 / (2.0 * k0)
        )**2

        # Integration weights
        weights = (
            k_pow
            * kolmo
            * fresnel
            * dk
        )

        # Integrate all radial orders simultaneously
        integral = Jn2 @ weights

        # Modal variance per radial order
        variance = (
            5.20
            * (n_unique + 1)
            * k0**2
            * r1**(5.0 / 3.0)
            * integral
        )

        if per_layer:
            var_n[:, iz] = variance * cn2[iz]
        else:
            var_n += variance * cn2[iz]

    # --------------------------------------------------
    # 7. Map radial orders back to Noll indices
    # --------------------------------------------------

    return var_n[inverse]