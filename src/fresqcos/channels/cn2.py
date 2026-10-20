"""Module for computing Cn2 profile."""

import numpy as np
from numpy.typing import NDArray
from scipy.special import j1
from scipy.integrate import simpson

FloatArray = NDArray[np.float64]


def hufnagel_valley(
    altitude: FloatArray, wind_speed_rms: FloatArray, reference_ground: float
):
    """Computes the refractive index structure constant (Cn2) profile based on the
    Hufnagel-Valley model.

    Parameters
    ----------
    altitude : FloatArray
        Altitude from ground level in m.
    wind_speed_rms : FloatArray
        RMS of transverse wind speed.
    reference_ground : float
        Reference Cn2 at ground level.

    Returns
    -------
    FloatArray
        An array of Cn2 values corresponding to the input altitudes.
    """
    cn2 = (
        0.00594
        * ((wind_speed_rms / 27) ** 2)
        * ((altitude * 10 ** (-5)) ** 10)
        * np.exp(-altitude / 1000)
        + (2.7 * 10 ** (-16)) * np.exp(-altitude / 1500)
        + reference_ground * np.exp(-altitude / 100)
    )
    return cn2

def Fried_parameter(cn2:FloatArray, LOS_distance: FloatArray, lbda: float
):
    """Computes the Fried parameter on the LOS.

    Parameters
    ----------
    cn2 : FloatArray
        Array of Cn2 profile values (m^(-2/3))
    LOS_distance : FloatArray
        Distance from OGS on the line of sight (in m)
    lbda : Float
        Operating wavelength
    
    Returns
    -------
    Float
        Return Fried parameter in m
    """
    k0 = 2*np.pi/lbda
    dz = LOS_distance[1:]-LOS_distance[:-1]
    r0 = (0.423*(k0**2)*np.sum(cn2[:-1]*dz))**(-3.0/5.0)
    
    return r0

def isoplanatic_angle(cn2:FloatArray, LOS_distance: FloatArray, lbda: float
):
    
    """Computes the isoplanatic angle parameter on the LOS.

    Parameters
    ----------
    cn2 : FloatArray
        Array of Cn2 profile values (m^(-2/3))
    LOS_distance : FloatArray
        Distance from OGS on the line of sight (in m)
    lbda : Float
        Operating wavelength
    
    Returns
    -------
    Float
        Return the isoplanatic angle theta0 parameter in radian
    """
    k0 = 2*np.pi/lbda
    dz = LOS_distance[1:]-LOS_distance[:-1]
    cn2_dh = cn2[:-1]*dz
    theta0 = (2.905*(k0**2)*np.sum(cn2_dh*LOS_distance[:-1]**(5/3)))**(-3/5)
    return theta0

def Rytov_variance(cn2:FloatArray, LOS_distance: FloatArray, lbda: float
):
    
    """Computes the Rytov variance parameter on the LOS.

    Parameters
    ----------
    cn2 : FloatArray
        Array of Cn2 profile values (m^(-2/3))
    LOS_distance : FloatArray
        Distance from OGS on the line of sight (in m)
    lbda : Float
        Operating wavelength
    
    Returns
    -------
    Float
        Return the Rytov variance (Unitless)
    """
    k0 = 2*np.pi/lbda
    dz = LOS_distance[1:]-LOS_distance[:-1]
    cn2_dh = cn2[:-1]*dz
    sig2I = 4*0.5631*(k0**(7/6))*(np.sum(cn2_dh*LOS_distance[:-1]**(5/6)))
    return sig2I

def log_amplitude_variance_aperture(
    cn2_dh,
    height,
    diameter,
    wavelength,
    L0=np.inf,
    n_k=10000,
):
    """
    Aperture-averaged log-amplitude variance.

    Implements:

        sigma_chi^2 =
        5.20 * R^(5/3) * k0^2 *
        int Cn2(z)
            { int k^(-14/3)
                  J1(k)^2
                  sin²(z k² / (2 k0 R²))
              dk
            } dz

    Parameters
    ----------
    cn2_dh : ndarray
        Integrated turbulence profile [m^(1/3)]
        (Cn2 * dh for each layer).

    height : ndarray
        Layer altitudes [m].

    diameter : float
        Aperture diameter [m].

    wavelength : float
        Optical wavelength [m].

    L0 : float, optional
        Von-Karman outer scale [m].
        Use np.inf for pure Kolmogorov turbulence.

    n_k : int, optional
        Number of integration samples.

    Returns
    -------
    sigma2_chi_ap : float
        Aperture-averaged log-amplitude variance.
    """

    R = diameter / 2
    k0 = 2 * np.pi / wavelength

    # Dimensionless integration variable
    k = np.logspace(-6, 4, n_k)

    Z, K = np.meshgrid(height, k, indexing="ij")

    integrand = (
        K ** (-14.0 / 3.0)
        * j1(K) ** 2
        * np.sin(
            Z * K**2 / (2 * k0 * R**2)
        ) ** 2
    )

    # Optional Von-Karman correction
    if np.isfinite(L0):
        integrand *= (
            1
            + (R / (K * L0 / (2 * np.pi))) ** 2
        ) ** (-11.0 / 6.0)

    # Inner integral over k
    inner_integral = simpson(
        integrand,
        x=k,
        axis=1,
    )

    # Outer integral over turbulence profile
    sigma2_chi_ap = (
        5.20
        * R ** (5.0 / 3.0)
        * k0**2
        * np.sum(cn2_dh * inner_integral)
    )

    return sigma2_chi_ap


def scintillation_index_aperture(
    cn2_dh,
    height,
    diameter,
    wavelength,
    L0=np.inf,
    n_k=10000,
):
    """
    Weak-fluctuation aperture-averaged scintillation index.

    sigma_I^2 ≈ 4 sigma_chi^2
    """

    sigma2_chi = log_amplitude_variance_aperture(
        cn2_dh=cn2_dh,
        height=height,
        diameter=diameter,
        wavelength=wavelength,
        L0=L0,
        n_k=n_k,
    )

    return 4.0 * sigma2_chi

def lognormal_pdf(I, sigma2chi):

    sigma2_logI = 4 * sigma2chi