"Module for defining different types of free-space channels."

import numpy as np
from scipy.special import gamma, kv
from scipy.stats import lognorm

class ChannelObservable:
    """
    Abstract base class for optical channel observables.
    """
    def sample(self, N: int):
        raise NotImplementedError

class IrradianceChannel(ChannelObservable):
    """
    Base class for irradiance-based channel models.
    """

    def sample(self, N: int) -> np.ndarray:
        raise NotImplementedError

    def pdf(self, I: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def mean(self) -> float:
        return 1.0

    def scintillation(self) -> float:
        raise NotImplementedError
    
class LognormalChannel(IrradianceChannel):
    """
    Lognormal irradiance channel (unit mean).
    """

    def __init__(self, sigma_I2: float):
        """
        Parameters
        ----------
        sigma_I2 : float
            Scintillation index sigma_I^2
        """
        self.sigma_I2 = sigma_I2
        self.sigma_ln2 = np.log(1.0 + sigma_I2)
        self.mu_ln = -0.5 * self.sigma_ln2

    def sample(self, N: int) -> np.ndarray:
        return np.random.lognormal(
            mean=self.mu_ln,
            sigma=np.sqrt(self.sigma_ln2),
            size=N
        )

    def pdf(self, I: np.ndarray) -> np.ndarray:
        return lognorm.pdf(
            I,
            s=np.sqrt(self.sigma_ln2),
            scale=np.exp(self.mu_ln)
        )

    def scintillation(self) -> float:
        return self.sigma_I2

class GammaGammaChannel(IrradianceChannel):
    """
    Gamma-Gamma irradiance channel (unit mean).
    """

    def __init__(self, alpha: float, beta: float):
        if alpha <= 0 or beta <= 0:
            raise ValueError("alpha and beta must be > 0")
        self.alpha = alpha
        self.beta = beta

    def sample(self, N: int) -> np.ndarray:
        I_L = np.random.gamma(
            shape=self.alpha,
            scale=1.0 / self.alpha,
            size=N
        )
        I_S = np.random.gamma(
            shape=self.beta,
            scale=1.0 / self.beta,
            size=N
        )
        return I_L * I_S

    def pdf(self, I: np.ndarray) -> np.ndarray:
        prefactor = (
            2
            * (self.alpha * self.beta) ** ((self.alpha + self.beta) / 2)
            / (gamma(self.alpha) * gamma(self.beta))
        )
        exponent = (self.alpha + self.beta) / 2 - 1
        argument = 2 * np.sqrt(self.alpha * self.beta * I)

        return prefactor * I ** exponent * kv(self.alpha - self.beta, argument)

    def scintillation(self) -> float:
        return (
            1.0 / self.alpha
            + 1.0 / self.beta
            + 1.0 / (self.alpha * self.beta)
        )
        
class CouplingEfficiency(ChannelObservable):
    """
    Coherent channel with complex field coupling.
    Observable: a ∈ ℂ
    """
    def sample_field(self, N: int):
        raise NotImplementedError

    def sample(self, N: int):
        a = self.sample_field(N)
        return np.abs(a)**2
    
class SMFCouplingChannel(CoherentChannel):
    
class FactorisedChannel(ChannelObservable):
    """
    Channel written as f = rho_chi * rho_phi
    """
    def sample_rho_chi(self, N: int):
        raise NotImplementedError

    def sample_rho_phi(self, N: int):
        return np.ones(N)  # default: incoherent

    def sample(self, N: int):
        return self.sample_rho_chi(N) * self.sample_rho_phi(N)